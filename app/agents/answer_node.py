"""P8 본응답 생성 노드 (`answer_node`).

- v2.3 2계층 기억 입력: 최근 4턴(`HISTORY_MESSAGES=8`) 원문 대화 + `<call_state_summary>` 요약을 조합한다.
- P4→P8 개인 소득·재산 액수 치환을 제거하고 P8 금지 지침 + P9 1회 교정 재생성 2중 방어선을 적용한다.
- LangChain `create_agent` + `make_default_middlewares`로 스트리밍 생성하며 청크 단위 실시간 검사를 수행한다.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import aclosing
from typing import TYPE_CHECKING, Any

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.messages import AIMessageChunk
from langgraph.config import get_stream_writer
from langgraph.runtime import Runtime

from app.agents.state import CounselState, TurnContext
from app.guardrails import GuardrailError, check_stream_chunk, make_default_middlewares
from app.policies.prompts import WELFARE_SYSTEM_PROMPT
from app.rag.debug import record_payload
from app.schemas.intent import BIRTH_YEAR_RE, birth_year_age

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama

    from app.core.settings import Settings

# P8 2계층 기억: 최근 4턴(8메시지) 원문 + CallState 구조화 요약
HISTORY_MESSAGES = 8


@wrap_model_call
async def trace_answer_prompt(request, handler):
    messages = ([request.system_message] if request.system_message is not None else []) + request.messages
    record_payload(
        "answer_prompt", "sent",
        messages=[{"role": message.type, "content": message.content} for message in messages],
    )
    return await handler(request)


def build_system_prompt(
    state: CounselState,
    ctx: TurnContext,
    rag_service: Any,
) -> str:
    decision = state["decision"]
    assert decision is not None
    db_hits = state.get("db_hits") or []
    call_state = ctx.call_state

    context_sections: list[str] = []
    if call_state is not None:
        state_summary = call_state.to_p8_memory_summary()
        if state_summary:
            context_sections.append(f"<call_state_summary>\n{state_summary}\n</call_state_summary>")
    if db_hits and rag_service is not None and hasattr(rag_service, "format_welfare_context"):
        context_sections.append(rag_service.format_welfare_context(db_hits))
    if decision.analysis.intent == "ctrl.repeat" and call_state and call_state.last_assistant_reply:
        context_sections.append(
            f"[직전 안내 내용]\n{call_state.last_assistant_reply}\n"
            "위 내용을 더 쉽고 천천히 2~3문장으로 다시 설명해 주세요."
        )
    elif (
        decision.analysis.standalone_query
        and decision.analysis.standalone_query != decision.analysis.cleaned_text
    ):
        context_sections.append(f"[상담 맥락 기준 질의: {decision.analysis.standalone_query}]")
    if "수술" in decision.analysis.cleaned_text:
        context_sections.append(
            "[수술 지원 문의] 관련 사업을 찾은 것만으로 수술 종류, 나이, 지원 자격을 단정하지 마세요. "
            "이미 수술받았다고 했다면 사후 신청 가능 여부와 사전 신청 요건을 근거에서 먼저 확인하고, "
            "근거에 없는 소급 지원 여부는 확인이 필요하다고 안내하세요."
        )
    if decision.empathy_opening_hint:
        context_sections.append(f"[응대 톤 지시]\n{decision.empathy_opening_hint}")
    if age := birth_year_age(decision.analysis.cleaned_text):
        context_sections.append(
            f"[서버에서 계산한 만 나이]\n{age.explanation}\n"
            "생일 정보가 없으므로 고객의 만 나이를 하나로 단정하거나 다시 계산하지 마세요. "
            "고객의 나이를 설명할 때는 위 문장을 그대로 사용하고, 제도 기준 나이와 구분하세요."
        )

    if not context_sections:
        return WELFARE_SYSTEM_PROMPT
    return f"{WELFARE_SYSTEM_PROMPT}\n\n<reference_context>\n{'\n\n'.join(context_sections)}\n</reference_context>"


def make_answer_node(
    settings: Settings,
    model_factory: Callable[[], ChatOllama],
    rag_service: Any,
):
    async def answer_node(state: CounselState, runtime: Runtime[TurnContext]) -> dict[str, Any]:
        ctx = runtime.context
        writer = get_stream_writer()
        decision = state["decision"]
        assert decision is not None

        effective_prompt = build_system_prompt(state, ctx, rag_service)
        if ctx.call_mode:
            effective_prompt += (
                "\n\n[전화 상담] 화면 없이 듣는 분께 말하듯 쉬운 존댓말을 쓰세요. "
                "첫 문장은 30자 이내로 핵심부터 말하고 마침표로 끝내세요. 다음 문장에서는 금액이나 자격의 중요한 조건은 생략하지 마세요. "
                "표, 마크다운, 긴 주소나 링크를 읽지 말고 한 번에 한 가지씩 물어보세요."
            )
        parts: list[str] = []
        hold_output = False

        try:
            middleware = make_default_middlewares(settings.max_conversation_messages)
            if settings.rag_search_debug and settings.rag_search_debug_payloads:
                middleware.append(trace_answer_prompt)
            agent = create_agent(
                model=model_factory(),
                tools=[],
                system_prompt=effective_prompt,
                middleware=middleware,
            )
            recent_history = list(ctx.history[-HISTORY_MESSAGES:])
            question = decision.analysis.cleaned_text
            if age := birth_year_age(question):
                age_summary = (
                    f"만 {age.before_birthday}세 또는 {age.after_birthday}세"
                    if age.before_birthday != age.after_birthday else "만 0세"
                )
                question = BIRTH_YEAR_RE.sub(f"{age_summary}(서버 계산 기준 {age.reference_year}년)", question)
            stream = agent.astream(
                {"messages": [*recent_history, ("user", question)]},
                stream_mode="messages",
                version="v2",
            )
            async with aclosing(stream) as events:
                async for event in events:
                    if event["type"] != "messages":
                        continue
                    chunk, _ = event["data"]
                    if not isinstance(chunk, AIMessageChunk) or not (text := chunk.text) or hold_output:
                        continue
                    if check_stream_chunk(text):
                        hold_output = True
                        continue
                    parts.append(text)
                    writer({"type": "delta", "text": text})
        except GuardrailError as exc:
            message = str(exc)
            prefix = "\n\n" if parts else ""
            writer({"type": "delta", "text": f"{prefix}{message}"})
            writer({"type": "final", "answer": message, "ack": state.get("ack_text"), "decision": decision})
            return {
                "effective_system_prompt": effective_prompt,
                "blocked": True,
                "final_answer": message,
                "output_warnings": ["blocked_during_generation"],
            }

        return {
            "effective_system_prompt": effective_prompt,
            "raw_answer": "".join(parts),
            "streamed_parts": parts,
        }

    return answer_node
