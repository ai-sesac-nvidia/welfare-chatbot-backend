import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from langchain.messages import AIMessage

from app.rag import create_turn_graph, run_turn
from app.rag.debug import TurnDebug
from app.schemas.call_state import CallState
from app.schemas.intent import IntentAnalysisResult, WelfareSlots, load_intent_policy


def test_graph_routes_and_retries() -> None:
    async def verify() -> None:
        analysis = IntentAnalysisResult(
            cleaned_text="기초연금 신청 방법 알려주세요",
            intent="ask.apply",
            sentiment="neutral",
            slots=WelfareSlots(service_name="기초연금"),
            needs_followup=False,
        )
        classifier = SimpleNamespace(policy=load_intent_policy(), aanalyze=AsyncMock(return_value=analysis))
        store = Mock()
        store.search_welfare.return_value = [{"serv_id": "WLF1", "score": 80}]
        store.format_welfare_context.return_value = "기초연금 신청 장소는 주소지 주민센터입니다."
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=[
            AIMessage(content="소득 기준 초과로 탈락입니다."),
            AIMessage(content="기초연금은 주소지 주민센터에서 신청해 주세요. [src:WLF1]"),
        ]))
        graph = create_turn_graph(classifier, store, lambda: model)
        call = CallState()
        request = {"question": analysis.cleaned_text, "request_id": "1", "history": [], "call_state": call}

        debug = TurnDebug(request["request_id"], call.call_id, request["question"])
        result = await run_turn(graph, request, debug=debug)
        events = debug.data["events"]
        assert [item["node"] for item in events if item["event"] == "node"] == [
            "safety_gate", "route_turn", "retrieve", "generate", "validate", "generate", "validate", "finish",
        ]
        assert [item["attempt"] for item in events if item["event"] == "generation_request"] == [1, 2]
        assert any(item["event"] == "tool_result" and item["selected"] for item in events)
        assert result["route"] == "answer" and result["exit_code"] == "E1"
        assert result["attempts"] == 2 and "탈락" not in result["answer"]
        assert call.already_told == ["기초연금"]
        store.search_welfare.assert_called_once()

        store.search_welfare.return_value = []
        new_call = CallState()
        result = await run_turn(graph, {**request, "call_state": new_call, "request_id": "2"})
        assert result["route"] == "unknown" and result["exit_code"] == "E2"
        assert not new_call.already_told
        assert model.ainvoke.await_count == 2

        store.reset_mock()
        result = await run_turn(graph, {**request, "question": "죽고 싶어요. 상담원 연결해 주세요."})
        assert result["route"] == "handoff_t1" and call.tier1_locked
        result = await run_turn(graph, request)
        assert result["route"] == "handoff_t1" and result["exit_code"] == "E5"
        store.search_welfare.assert_not_called()

        classifier.aanalyze.return_value = analysis.model_copy(update={
            "crisis_flag": "clear_crisis", "crisis_rule": "r1",
        })
        result = await run_turn(graph, {
            **request,
            "question": "짐을 전부 정리하고 이제 편히 떠나려는데요. 상담원 연결해 주세요.",
            "call_state": CallState(),
        })
        assert result["route"] == "handoff_t1"
        assert result["decision"].handoff_summary
        store.search_welfare.assert_not_called()

    asyncio.run(verify())


if __name__ == "__main__":
    test_graph_routes_and_retries()
