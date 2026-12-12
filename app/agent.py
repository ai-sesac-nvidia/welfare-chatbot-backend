"""텍스트 상담 턴 그래프를 실행하고 결과를 SSE 계약으로 변환한다."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable, Sequence
from typing import TYPE_CHECKING
from uuid import uuid4

from app.core.models import make_model
from app.guardrails import normalize_and_mask
from app.rag import create_turn_graph, run_turn
from app.rag.debug import TurnDebug
from app.schemas.agent import AskResponse, Validation
from app.schemas.call_state import CallState
from app.schemas.intent import WelfareSlots
from app.services.chat import sse_event
from app.services.errors import llm_error, safe_diagnostic
from app.services.intent_service import IntentService
from app.services.metrics import Meter

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama

    from app.core.settings import Settings

logger = logging.getLogger("uvicorn.error")


class AgentService:
    def __init__(
        self,
        settings: Settings,
        repo,
        rag_service,
        model_factory: Callable[[], ChatOllama] | None = None,
        *,
        intent_service: IntentService | None = None,
    ) -> None:
        self.settings = settings
        self.intent_service = intent_service or IntentService(settings)
        self.graph = create_turn_graph(
            self.intent_service, rag_service, model_factory or (lambda: make_model(settings)),
        )

    async def ask(
        self,
        question: str,
        *,
        request_id: str | None = None,
        meter: Meter | None = None,
        history: Sequence[tuple[str, str]] = (),
        prev_slots: WelfareSlots | None = None,
        call_state: CallState | None = None,
    ) -> AsyncGenerator[str, None]:
        request_id = request_id or str(uuid4())
        meter = meter or Meter(self.settings)
        active_call = call_state if call_state is not None else CallState()
        debug = TurnDebug(request_id, active_call.call_id, normalize_and_mask(question))
        try:
            result = await run_turn(self.graph, {
                "question": question,
                "request_id": request_id,
                "history": list(history),
                "prev_slots": prev_slots,
                "call_state": active_call,
            }, debug=debug)
        except asyncio.CancelledError:
            self._write_debug(debug, "cancelled", output=None)
            raise
        except Exception as exc:
            self._write_debug(debug, "error", error=type(exc).__name__, output=None)
            error = llm_error(exc)
            logger.warning(
                "상담 턴 실행 실패 request_id=%s diagnostic=%s original_diagnostic=%s",
                request_id, safe_diagnostic(error), safe_diagnostic(exc) if exc is not error else None,
            )
            yield sse_event("error", error.envelope())
            return

        answer = result["answer"]
        latency = meter.summary()["latency_ms"]
        decision = result.get("decision")
        trace = (decision.turn_trace or {}) if decision else {}
        final_state = result["call_state"]
        logger.info("turn_trace_done %s", {
            **trace,
            "call_id": final_state.call_id,
            "turn_id": final_state.turn_id,
            "request_id": request_id,
            "route": result["route"],
            "exit_code": result["exit_code"],
            "already_told": final_state.already_told,
            "source_ids": [hit["serv_id"] for hit in result.get("evidence", [])],
            "output_warnings": result.get("warnings", []),
            "total_latency_ms": latency,
        })
        search_required = bool(
            decision and decision.should_call_agent
            and decision.analysis.intent not in ("ctrl.repeat", "chitchat")
        )
        response = AskResponse(
            request_id=request_id,
            status="completed" if answer.strip() else "incomplete",
            answer=answer,
            validation=Validation(
                citations_match_context=result.get("citations_match", True),
                required_tools_observed=bool(result.get("evidence")) or not search_required,
            ),
            latency_ms=latency,
        )
        self._write_debug(
            debug, response.status, route=result["route"], exit_code=result["exit_code"],
            turn_id=final_state.turn_id, output=response.model_dump(mode="json"),
            call_state=final_state.model_dump(mode="json"),
            decision=decision.model_dump(mode="json") if decision else None,
        )
        yield sse_event("delta", {"text": answer})
        yield sse_event("done", response.model_dump(mode="json"))


    @staticmethod
    def _write_debug(debug: TurnDebug, status: str, **fields) -> None:
        try:
            debug.write(status, **fields)
        except (OSError, TypeError, ValueError) as exc:
            logger.warning("rag_debug 저장 실패 error=%s", type(exc).__name__)
