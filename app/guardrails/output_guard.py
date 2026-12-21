"""출력 검사 및 정제 가드레일 모듈 (`@after_agent` + 독립 정제 함수).

LLM이 생성한 답변이 사용자에게 전달되기 전에 아래 항목을 검사·정제한다.
1. 내부 추론 태그(`<think>...</think>`) 및 제어문자 제거
2. 내부 시스템 프롬프트·스택트레이스·오류 원문 유출 차단
3. 한자(漢字) 혼입 차단 및 개인정보(PII)·비밀키 재노출 마스킹
4. 원칙 4: 개인 수급 확정·탈락·의료 진단·대리 처리 완료 단정 표현 차단/완화
5. 원칙 6: 음성·챗봇 통합 구어체 정리 (마크다운·표·URL·근거 태그 제거, 2~3문장·약 220자 이내)
6. (확장 훅) RAG 출처 ID 검증 — 근거 태그는 출력에서 제거하되 검증된 ID는 결과 메타에 보존
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain.agents.middleware import AgentState, after_agent
from langchain.messages import AIMessage
from langgraph.runtime import Runtime

from app.guardrails.input_guard import CONTROL_CHAR, GuardrailError, mask_pii

_GUARDRAIL_MSGS = json.loads(
    (Path(__file__).resolve().parent.parent / "policies" / "guardrail_messages.json").read_text(encoding="utf-8")
)["output_guard"]

# 외부 패키지 의존성을 늘리지 않기 위해 표준 re로 CJK 한자 유니코드 범위 감지
HAN_CHARACTER = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]")

# 내부 추론 태그 및 시스템/예외 유출 감지 패턴
THINK_BLOCK = re.compile(r"<think\b[^>]*>.*?</think>", re.I | re.S)
INTERNAL_LEAK = re.compile(
    r"(?:</?(?:persona|language|scope|security|instructions|response)\b[^>]*>|"
    r"Traceback \(most recent call last\):|"
    r"psycopg2?\.|sqlalchemy\.exc\.|File \"[^\"]+\.py\", line \d+)",
    re.I,
)

# 원칙 4 · r6~r8: 의료 진단·장기요양 등급·대리 처리 완료·임의 취소 약속·법률 결론 단정 금지
FORBIDDEN_DIAGNOSIS_OR_ACTION = re.compile(
    r"(?:치매(?:입니다|가\s*확실합니다|로\s*진단됩니다)|"
    r"(?:장기요양\s*)?[1-5]\s*등급(?:입니다|이\s*나옵니다|나옵니다|확정입니다)|"
    r"인지지원등급(?:입니다|이\s*나옵니다)|"
    r"(?:계좌|주소|신청|급여|정보)(?:을|를)?\s*(?:변경|취소|처리|접수)해\s*드렸습니다|"
    r"(?:환수|중지|탈락|처분|급여)(?:을|를)?\s*(?:취소|면제|철회)해\s*드리겠습니다|"
    r"(?:반드시\s*)?승소(?:합니다|할\s*것입니다)|"
    r"(?:법적으로\s*)?무효(?:입니다|가\s*확실합니다)|"
    r"법적\s*책임이\s*없습니다)"
)

# 3.3E 금지 슬롯 4종(주민번호·계좌·카드 / 정확한 소득·재산 액수 / 병명·증상·복약 상세 / 상세주소·성명) 요구 감지
FORBIDDEN_SLOT_REQUEST = re.compile(
    r"(?:(?:주민(?:등록)?번호|계좌\s*번호|카드\s*번호)(?:를|을|가|이)?\s*(?:알려\s*주|말씀해\s*주|입력해\s*주|적어\s*주|보내\s*주)|"
    r"(?:정확한\s*)?(?:월\s*소득|연\s*소득|재산|예금|적금|통장\s*잔액)(?:이|가|을|를)?\s*(?:정확히\s*)?(?:얼마(?:인지|신지|이신지)|액수(?:를|을)?\s*(?:알려|말씀))|"
    r"(?:정확한\s*)?(?:병명|진단명|상세\s*증상|드시는\s*약|복용\s*(?:중인|하시는)\s*약)(?:을|를|이|가)?\s*(?:알려\s*주|말씀해\s*주)|"
    r"(?:상세\s*주소|동\s*호수|아파트\s*동|성함|실명|본명)(?:을|를|이|가)?\s*(?:알려\s*주|말씀해\s*주|입력해\s*주))"
)
FALLBACK_FORBIDDEN_SLOT_MSG = (
    "주민등록번호나 계좌번호, 정확한 소득 액수, 병명과 상세 주소는 말씀하지 않으셔도 됩니다. "
    "궁금하신 복지 제도와 대략적인 조건만 알려주시면 일반 기준을 안내해 드릴게요."
)

# 원칙 4: 개인 수급 확정·탈락 단정 표현 및 미검증 금액·비율 표현 감지
GUARANTEE_CLAIM = re.compile(
    r"(?:100%\s*(?:지급|선정|확정)|무조건\s*(?:받으실|지급|선정)|"
    r"반드시\s*(?:지급됩니다|선정됩니다|받으실\s*수\s*있)|"
    r"(?:^|[\s,.])(?:탈락입니다|자격이\s*없습니다|받으실\s*수\s*없습니다)|"
    r"(?:확정으로\s*)?받으실\s*수\s*있습니다)"
)
DEFINITIVE_SOFTEN_RULES = (
    (re.compile(r"탈락입니다"), "기준에 따라 대상에서 제외될 수 있습니다"),
    (re.compile(r"자격이\s*없습니다"), "일반 기준에 해당하지 않을 수 있습니다"),
    (re.compile(r"받으실\s*수\s*없습니다"), "지원이 어려울 수 있습니다"),
    (
        re.compile(r"(?:100%\s*지급\s*확정으로\s*|무조건\s*|반드시\s*)?받으실\s*수\s*있습니다"),
        "기준을 충족하면 지원받으실 수 있습니다",
    ),
)
UNVERIFIED_FIGURE_CLAIM = re.compile(
    r"(?:\d[\d,\.]*\s*(?:만\s*원|억\s*원)|중위소득\s*\d+\s*%|최저임금(?:의)?\s*\d+\s*%)"
)
AWKWARD_HONORIFIC = (
    (re.compile(r"친구님"), "고객님"),
    (re.compile(r"어르신님"), "어르신"),
)
ELIGIBILITY_DISCLAIMER = _GUARDRAIL_MSGS["eligibility_disclaimer"]

# 출처 표기 및 구어체 출력 정리용 패턴 (마크다운·표·URL·근거 태그 제거)
SOURCE_TAG = re.compile(r"\[(?:출처\s*:\s*)?([A-Z]{2,6}-?\d{3,12})\]")
URL_RE = re.compile(r"https?://[^\s)\]]+", re.I)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
MD_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:-]+\|[\s|:-]*$", re.M)
MD_SYNTAX_RE = re.compile(r"(?:[*_`~#※]+|^\s*[-•*]\s+|^\s*\d+\.\s+|\|)", re.M)

MAX_OUTPUT_CHARS = 220
MAX_OUTPUT_SENTENCES = 3
FALLBACK_HAN_MSG = _GUARDRAIL_MSGS["fallback_han"]
FALLBACK_LEAK_MSG = _GUARDRAIL_MSGS["fallback_leak"]
FALLBACK_EMPTY_MSG = _GUARDRAIL_MSGS["fallback_empty"]
FALLBACK_FORBIDDEN_CLAIM_MSG = _GUARDRAIL_MSGS["fallback_forbidden_claim"]


# 출력 검사·정제 결과 컨테이너 (v2.3 P9 금지 단정어 검출 시 재생성 1회 트리거 플래그 포함)
@dataclass
class OutputCheckResult:
    text: str
    modified: bool = False
    warnings: list[str] = field(default_factory=list)
    verified_source_ids: list[str] = field(default_factory=list)
    needs_regeneration: bool = False


# 스트리밍 중 개별 청크의 즉시 차단 사유(한자·내부 태그) 확인 (정상이면 None)
def check_stream_chunk(chunk_text: str) -> str | None:
    if not chunk_text:
        return None
    if HAN_CHARACTER.search(chunk_text):
        return "han_character"
    if INTERNAL_LEAK.search(chunk_text):
        return "internal_leak"
    return None


# 원칙 6(통합 구어체): URL·표·마크다운·근거 태그를 제거하고 2~3문장(약 220자 이내)으로 정리
def _format_spoken_output(
    text: str, *, max_chars: int = MAX_OUTPUT_CHARS, max_sentences: int = MAX_OUTPUT_SENTENCES
) -> str:
    spoken = SOURCE_TAG.sub("", text)
    spoken = MD_LINK_RE.sub(r"\1", spoken)
    spoken = URL_RE.sub("", spoken)
    spoken = MD_TABLE_SEP_RE.sub(" ", spoken)
    spoken = MD_SYNTAX_RE.sub(" ", spoken)
    spoken = re.sub(r"\s+", " ", spoken).strip()
    if len(spoken) <= max_chars:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", spoken) if s.strip()]
        if len(sentences) <= max_sentences:
            return spoken
        return " ".join(sentences[:max_sentences])

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", spoken) if s.strip()]
    kept: list[str] = []
    for sent in sentences:
        candidate = " ".join(kept + [sent])
        if len(candidate) > max_chars or len(kept) >= max_sentences:
            break
        kept.append(sent)
    if kept:
        return " ".join(kept)
    return spoken[:max_chars].rstrip()


# 최종 응답 텍스트 검사·정제 (에이전트 미들웨어와 SSE 응답 계층 공용, 음성·챗봇 통합 규칙)
def validate_and_sanitize_output(
    text: str,
    *,
    allowed_source_ids: set[str] | None = None,
    raise_on_han: bool = True,
    raise_on_forbidden_claim: bool = True,
) -> OutputCheckResult:
    if not isinstance(text, str) or not text.strip():
        return OutputCheckResult(text=FALLBACK_EMPTY_MSG, modified=True, warnings=["empty_output"])

    original = text
    warnings: list[str] = []
    verified_sources: list[str] = []

    # 1. 내부 추론 태그(<think>) 및 제어문자 제거
    cleaned = THINK_BLOCK.sub("", text)
    if cleaned != text:
        warnings.append("stripped_think_block")
    cleaned = CONTROL_CHAR.sub("", cleaned)

    # 2. 시스템 프롬프트·예외 스택트레이스 유출 차단
    if INTERNAL_LEAK.search(cleaned):
        raise GuardrailError(FALLBACK_LEAK_MSG)

    # 3. 한자 혼입 차단
    if HAN_CHARACTER.search(cleaned):
        if raise_on_han:
            raise GuardrailError(FALLBACK_HAN_MSG)
        warnings.append("han_character_detected")

    # 4. 원칙 4: 의료 진단·장기요양 등급·대리 처리 완료 단정 차단 (v2.3: 재생성 허용 시 플래그 반환)
    if FORBIDDEN_DIAGNOSIS_OR_ACTION.search(cleaned):
        if raise_on_forbidden_claim:
            raise GuardrailError(FALLBACK_FORBIDDEN_CLAIM_MSG)
        return OutputCheckResult(
            text=FALLBACK_FORBIDDEN_CLAIM_MSG,
            modified=True,
            warnings=warnings + ["forbidden_diagnosis_or_action"],
            verified_source_ids=verified_sources,
            needs_regeneration=True,
        )

    # 4-1. 3.3E: 금지 슬롯 4종(민감번호·정확한 소득액·병명/복약·상세주소/성명) 요구 문장 제거·대체
    if FORBIDDEN_SLOT_REQUEST.search(cleaned):
        warnings.append("blocked_forbidden_slot_request")
        safe_sents = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", cleaned)
            if s.strip() and not FORBIDDEN_SLOT_REQUEST.search(s)
        ]
        cleaned = " ".join(safe_sents) if safe_sents else FALLBACK_FORBIDDEN_SLOT_MSG

    # 5. 개인정보(PII) 및 비밀키 재노출 마스킹 (공식 기관 유선번호 02/031 등은 안내용으로 보존)
    masked = mask_pii(cleaned, preserve_landline=True)
    if masked != cleaned:
        warnings.append("masked_pii_in_output")
        cleaned = masked

    # 6. 출처 ID 검증 훅 (검증된 ID는 메타에 보관하고 출력 본문에서는 근거 태그 제거)
    cited = SOURCE_TAG.findall(cleaned)
    if allowed_source_ids is not None:
        verified_sources = list(dict.fromkeys(cid for cid in cited if cid in allowed_source_ids))
        unverified = sorted(set(cited) - allowed_source_ids)
        if unverified:
            warnings.append(f"removed_unverified_sources:{unverified}")
    elif cited:
        verified_sources = list(dict.fromkeys(cited))

    # 7. 어색한 호칭 보정 및 개인 자격 확정·탈락 단정 표현 완화
    for pattern, repl in AWKWARD_HONORIFIC:
        replaced = pattern.sub(repl, cleaned)
        if replaced != cleaned:
            warnings.append("normalized_honorific")
            cleaned = replaced

    had_guarantee = bool(GUARANTEE_CLAIM.search(cleaned))
    if had_guarantee:
        for pattern, repl in DEFINITIVE_SOFTEN_RULES:
            replaced = pattern.sub(repl, cleaned)
            if replaced != cleaned:
                cleaned = replaced
        warnings.append("softened_definitive_claim")

    has_disclaimer = any(k in cleaned for k in ("최종 확인", "최종 결정", "변동될 수"))
    needs_disclaimer = (
        had_guarantee or (allowed_source_ids is None and bool(UNVERIFIED_FIGURE_CLAIM.search(cleaned)))
    ) and not has_disclaimer

    # 8. 원칙 6: URL·표·마크다운·근거 태그 제거 및 2~3문장(약 220자 이내) 통합 구어체 정리
    if needs_disclaimer:
        body_budget = max(80, MAX_OUTPUT_CHARS - len(ELIGIBILITY_DISCLAIMER) - 1)
        spoken = _format_spoken_output(
            cleaned, max_chars=body_budget, max_sentences=MAX_OUTPUT_SENTENCES - 1
        )
        if spoken:
            spoken = f"{spoken} {ELIGIBILITY_DISCLAIMER}"
            warnings.append("appended_eligibility_disclaimer")
    else:
        spoken = _format_spoken_output(cleaned)

    if spoken != cleaned:
        warnings.append("formatted_spoken_output")
    cleaned = spoken

    if not cleaned:
        return OutputCheckResult(
            text=FALLBACK_EMPTY_MSG,
            modified=True,
            warnings=warnings + ["empty_after_clean"],
            verified_source_ids=verified_sources,
        )

    return OutputCheckResult(
        text=cleaned,
        modified=(cleaned != original),
        warnings=warnings,
        verified_source_ids=verified_sources,
        needs_regeneration=had_guarantee,
    )


# LangChain 에이전트 최종 응답 직전(1회) 출력 검사·정제 적용
@after_agent
def output_guardrail(state: AgentState, runtime: Runtime) -> dict | None:
    reply = state["messages"][-1]
    if not isinstance(reply, AIMessage):
        return None
    result = validate_and_sanitize_output(reply.text, raise_on_han=True)
    if result.modified:
        return {"messages": [reply.model_copy(update={"content": result.text})]}
    return None
