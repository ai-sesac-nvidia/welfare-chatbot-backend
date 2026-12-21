"""선응답(공감·양해·사과·인사) 에이전트.

발화 분석·RAG 검색·본응답이 준비되는 동안 고객에게 1~2초 안에 먼저 건넬 짧은 한마디를 만든다.
- LLM이 고객 발화와 직전 대화를 보고 응답 유형(kind)과 한두 문장(text)을 JSON으로 판단한다.
- 제한 시간(`ACK_TIMEOUT_SECONDS`)을 넘기거나 형식이 어긋나면 규칙 기반 문구로 즉시 대체한다.
- 제도명·금액·자격 같은 정보는 말하지 않는다. 실제 안내는 본응답이 이어서 한다.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Literal

from langchain.messages import AnyMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from app.core.models import make_model
from app.guardrails.input_guard import mask_pii
from app.guardrails.output_guard import HAN_CHARACTER, INTERNAL_LEAK
from app.policies.prompts import ACK_SYSTEM_PROMPT

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama

    from app.core.settings import Settings

logger = logging.getLogger("uvicorn.error")

AckKind = Literal["greeting", "thanks", "closing", "empathy", "apology", "wait"]

# 새 용건 없이 인사·감사·작별만 한 유형. 발화 분석도 chitchat이면 선응답만으로 턴을 마친다.
CLOSING_KINDS = frozenset({"greeting", "thanks", "closing"})

CALL_WAIT_TEXT = "네, 선생님. 잠시 기다려 주시겠어요?"
FALLBACK_ACKS: dict[str, str] = {
    "greeting": "네, 안녕하세요, 고객님. 무엇을 도와드릴까요?",
    "thanks": "별말씀을요. 도움이 되셨다니 다행이에요.",
    "closing": "네, 고객님. 오늘도 좋은 하루 보내세요.",
    "empathy": "아이고, 많이 힘드셨겠어요. 제가 바로 알아봐 드릴게요.",
    "apology": "불편을 드려서 정말 죄송해요. 바로 다시 확인해 볼게요.",
    "wait": "네, 고객님. 잠시만요, 바로 확인해 드릴게요.",
}

# (유형, 패턴, 최대 글자 수): 인사·감사·작별은 짧은 발화일 때만 그 유형으로 본다 (뒤에 용건이 붙으면 wait).
RULE_KINDS: tuple[tuple[str, re.Pattern[str], int], ...] = (
    ("closing", re.compile(r"수고(?:하세요|하셨|많으)|안녕히\s*(?:계세요|가세요)|끊(?:을게|겠|어요)|이만\s*(?:할게|됐|하겠)"), 25),
    ("thanks", re.compile(r"감사|고마워|고맙|덕분에"), 25),
    ("greeting", re.compile(r"^(?:네\s*)?(?:안녕|반갑|여보세요|처음\s*뵙)"), 15),
    ("apology", re.compile(r"답답|짜증|화가|화나|열받|불편|어이없|황당|불친절|엉터리|최악|도대체|몇\s*번|왜\s*(?:이렇게|자꾸|아직)"), 1000),
    ("empathy", re.compile(r"힘들|힘드|막막|걱정|불안|아프|아파|돌아가|사별|실직|잃었|외롭|우울|빚|형편|어려워|어렵"), 1000),
)

SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
MAX_ACK_CHARS = 70


class AckDecision(BaseModel):
    kind: AckKind
    text: str


@dataclass(frozen=True)
class Ack:
    kind: AckKind
    text: str
    source: Literal["llm", "rule"]
    latency_ms: float


def rule_kind(text: str) -> AckKind:
    text = text.strip()
    for kind, pattern, max_chars in RULE_KINDS:
        if len(text) <= max_chars and pattern.search(text):
            return kind
    return "wait"


# 한두 문장·70자 이내만 쓰고, 정보성 숫자·한자·내부 태그·개인정보가 섞이면 버린다.
def clean_ack(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip().strip("\"'“”‘’")
    sentences = SENTENCE_BREAK.split(text)
    kept = sentences[0]
    if len(sentences) > 1 and len(kept) + len(sentences[1]) < MAX_ACK_CHARS:
        kept = f"{kept} {sentences[1]}"
    if (len(kept) > MAX_ACK_CHARS or not re.search(r"[가-힣]", kept) or re.search(r"\d", kept)
            or HAN_CHARACTER.search(kept) or INTERNAL_LEAK.search(kept) or mask_pii(kept) != kept):
        return ""
    return kept


def _shorten(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


# 본응답보다 먼저 공감·양해·사과·인사 한마디를 판단해 만드는 에이전트
class AckAgent:
    def __init__(self, settings: Settings, model: ChatOllama | None = None) -> None:
        self.settings = settings
        self.timeout = settings.voice.ack_timeout_seconds
        if model is not None:
            self.model = model

    # 첫 사용 때 만든다 (LLM 설정이 비어 있어도 서비스 구성 자체는 실패하지 않게).
    @cached_property
    def model(self) -> ChatOllama:
        return make_model(
            self.settings,
            model=self.settings.voice.ack_model or self.settings.llm_model,
            temperature=0.4,
            num_predict=96,
            format=AckDecision.model_json_schema(),
            client_kwargs={"timeout": self.timeout + 5},
        )

    # 직전 한 턴만 붙여 프롬프트를 짧게 유지한다 (프롬프트 평가 시간이 곧 첫마디 지연).
    def _messages(self, user_text: str, history: Sequence[AnyMessage]) -> list[AnyMessage]:
        turns = [message for message in history if message.type in ("human", "ai")][-2:]
        context = "\n".join(
            f"{'고객' if message.type == 'human' else '상담원'}: {_shorten(str(message.text), 80)}" for message in turns
        )
        return [
            SystemMessage(ACK_SYSTEM_PROMPT),
            HumanMessage(f"[직전 대화]\n{context or '(통화 시작, 첫 발화)'}\n\n[고객 발화]\n{user_text}"),
        ]

    async def respond(
        self,
        user_text: str,
        history: Sequence[AnyMessage] = (),
        *,
        on_start: Callable[[], None] | None = None,
    ) -> Ack:
        """`on_start`는 첫 토큰이 도착하거나(=Ollama가 이 요청을 처리 중) 실패했을 때 한 번 호출된다."""
        started = time.perf_counter()
        notify = on_start
        decision: AckDecision | None = None
        try:
            parts: list[str] = []
            async with asyncio.timeout(self.timeout):
                async for chunk in self.model.astream(self._messages(user_text, history)):
                    if notify is not None:
                        notify()
                        notify = None
                    parts.append(str(chunk.text))
            decision = AckDecision.model_validate_json("".join(parts))
            if text := clean_ack(decision.text):
                return Ack(decision.kind, text, "llm", _elapsed_ms(started))
            logger.info("선응답 문장 형식 불일치 → 규칙 문구 사용 kind=%s", decision.kind)
        except TimeoutError:
            logger.info("선응답 시간 초과(%.1f초) → 규칙 문구 사용", self.timeout)
        except Exception as exc:
            logger.warning("선응답 생성 실패 type=%s → 규칙 문구 사용", type(exc).__name__)
        finally:
            if notify is not None:
                notify()
        kind = decision.kind if decision is not None else rule_kind(user_text)
        return Ack(kind, FALLBACK_ACKS[kind], "rule", _elapsed_ms(started))


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
