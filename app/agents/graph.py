"""복지 상담 LangGraph 오케스트레이션 그래프 조립 (`app/agents/graph.py`).

실행 흐름 (업무 흐름 정의서 v2.3):
    START → guard(P2/P3) ─┬─ 차단/명확위기/R9·R10 ────────────────────────────────→ END
                          └─ 통과 → intent(P4) → router(P5) ─┬─ 즉시응답(위기·이관·되묻기·종료) → END
                                                             ├─ RAG(비분노) → ack(P6) ∥ rag(P7) → answer(P8) → output(P9) → END
                                                             ├─ RAG(분노)   ──────────→ rag(P7) → answer(P8) → output(P9) → END
                                                             └─ 일반/공감   ────────────────────→ answer(P8) → output(P9) → END
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from langgraph.graph import END, START, StateGraph

from app.agents.ack_node import make_ack_node
from app.agents.answer_node import make_answer_node
from app.agents.guard_node import make_guard_node
from app.agents.intent_node import make_intent_node
from app.agents.output_node import make_output_node
from app.agents.rag_node import make_rag_node
from app.agents.router_node import make_router_node
from app.agents.state import CounselState, TurnContext
from app.services.intent_service import IntentService

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph

    from app.core.settings import Settings
    from app.services.ack_agent import AckAgent


class CounselGraph:
    """에이전트별 노드를 분리 관리하고 LangGraph `StateGraph`로 연결한다."""

    def __init__(
        self,
        settings: Settings,
        *,
        intent_service: IntentService,
        rag_service: Any,
        model_factory: Callable[[], ChatOllama],
        ack_agent: AckAgent | None = None,
    ) -> None:
        self.settings = settings
        self.intent_service = intent_service
        self.rag_service = rag_service
        self.model_factory = model_factory
        self.ack_agent = ack_agent
        self.builder = self._build()

    def _build(self) -> StateGraph:
        graph = StateGraph(CounselState, context_schema=TurnContext)
        graph.add_node("guard", make_guard_node(self.intent_service))
        graph.add_node("intent", make_intent_node(self.intent_service))
        graph.add_node("router", make_router_node(
            self.intent_service, rag_service=self.rag_service, debug=self.settings.rag_search_debug,
        ))
        graph.add_node("ack", make_ack_node(self.ack_agent))
        graph.add_node("rag", make_rag_node(self.rag_service, debug=self.settings.rag_search_debug))
        graph.add_node("answer", make_answer_node(self.settings, self.model_factory, self.rag_service))
        graph.add_node("output", make_output_node(self.settings, self.model_factory))

        graph.add_edge(START, "guard")
        graph.add_conditional_edges("guard", self._after_guard, ["intent", END])
        graph.add_edge("intent", "router")
        graph.add_conditional_edges("router", self._after_router, ["ack", "rag", "answer", END])
        # ack과 rag는 같은 스텝에서 실행된다. 다음 스텝은 두 노드가 끝난 후 시작한다.
        graph.add_conditional_edges("rag", self._after_rag, ["answer", "output"])
        graph.add_conditional_edges("answer", self._after_answer, ["output", END])
        graph.add_edge("output", END)
        return graph

    @staticmethod
    def _after_guard(state: CounselState) -> str:
        return END if state.get("blocked") else "intent"

    def _after_router(self, state: CounselState) -> str | list[str]:
        decision = state.get("decision")
        if decision is None or not decision.should_call_agent:
            return END
        if decision.action.startswith("proceed_rag_"):
            if self.ack_agent is not None and decision.analysis.sentiment != "angry":
                return ["ack", "rag"]
            return "rag"
        return "answer"

    @staticmethod
    def _after_rag(state: CounselState) -> str:
        return "output" if state.get("retrieval_failure") else "answer"

    @staticmethod
    def _after_answer(state: CounselState) -> str:
        return END if state.get("blocked") else "output"

    def compile(self, checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
        return self.builder.compile(checkpointer=checkpointer)
