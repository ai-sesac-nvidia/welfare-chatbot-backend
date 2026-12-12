import asyncio
from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import AsyncMock, Mock, patch

from langchain.messages import AIMessage

from app.rag import create_turn_graph, run_turn
from app.rag.debug import TurnDebug
from app.rag.tools.hybrid import (
    BM25_AVAILABLE, BM25_SEARCH, CORPUS_DIMENSIONS, TABLE_AVAILABLE, VECTOR_SEARCH, HybridWelfareSearch,
)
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
            "safety_gate", "route_turn", "resolve_context", "rewrite_query", "expand_query",
            "retrieve", "generate", "validate", "generate", "validate", "finish",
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


def test_followup_search_plan() -> None:
    async def verify() -> None:
        question = "그거 신청은 어디서 해?"

        def analyze(*_args, **_kwargs):
            return IntentAnalysisResult(cleaned_text=question, intent="ask.apply", sentiment="neutral")

        classifier = SimpleNamespace(policy=load_intent_policy(), aanalyze=AsyncMock(side_effect=analyze))
        store = Mock()
        store.search_welfare.return_value = []
        graph = create_turn_graph(classifier, store, Mock())
        request = {"question": question, "request_id": "context"}
        result = await run_turn(graph, {
            **request, "history": [("user", "기초연금 알려줘"), ("assistant", "기초연금을 안내할게요.")],
            "call_state": CallState(),
        })
        assert result["search_query"] == "기초연금 신청처"
        assert result["expanded_queries"] == ("노령연금 접수처", "기초연금 온라인 신청")
        args = store.search_welfare.call_args
        assert args.args[0].service_name == "기초연금"
        assert args.kwargs["expansions"] == result["expanded_queries"]
        assert classifier.aanalyze.call_args.kwargs["prev_slots"].service_name == "기초연금"

        store.reset_mock()
        result = await run_turn(graph, {
            **request, "history": [("user", "기초연금하고 주택연금 알려줘")], "call_state": CallState(),
        })
        assert result["route"] == "clarify"
        assert result["call_state"].last_missing_slots == ["service_name"]
        store.search_welfare.assert_not_called()

    asyncio.run(verify())


def test_pre_retrieval_log_allows_missing_service_name() -> None:
    analysis = IntentAnalysisResult(
        cleaned_text="86세에게 어떤 복지 혜택이 있나요?",
        intent="ask.explore",
        sentiment="neutral",
        slots=WelfareSlots(age=86),
    )
    classifier = SimpleNamespace(policy=load_intent_policy(), aanalyze=AsyncMock(return_value=analysis))
    store = Mock()
    store.search_welfare.return_value = []
    graph = create_turn_graph(classifier, store, Mock())
    result = asyncio.run(run_turn(graph, {
        "question": analysis.cleaned_text, "request_id": "explore", "history": [], "call_state": CallState(),
    }))
    assert result["search_query"] == "86세 맞춤 복지서비스 추천"
    assert result["expanded_queries"] == ()
    store.search_welfare.assert_called_once()


def test_query_rewrite_prefers_explicit_keyword_over_inferred_theme() -> None:
    from app.rag.queries import rewrite

    analysis = IntentAnalysisResult(
        cleaned_text="뭐 연금 같은거 없어?",
        intent="ask.explore",
        sentiment="neutral",
        slots=WelfareSlots(age=86, interest_theme=["신체건강"], query_keywords=["연금"]),
    )
    assert rewrite(analysis) == "86세 연금 맞춤 복지서비스 추천"


def test_topic_correction_keeps_pension_when_classifier_omits_keyword() -> None:
    from time import perf_counter

    from app.schemas.intent import extract_slots_rule
    from app.services.intent_service import IntentService

    question = "아니 그거말고 연금같은거 말이야."
    previous = WelfareSlots(age=86, service_name="노인맞춤돌봄서비스", query_keywords=["방문돌봄"])
    raw = (
        '{"intent":"ctrl.correct","sentiment":"neutral","needs_followup":false,'
        '"slots":{"service_name":"노인맞춤돌봄서비스"}}'
    )
    analysis = IntentService()._finalize_result(question, raw, previous, extract_slots_rule(question), perf_counter())
    assert analysis.topic_changed
    assert analysis.slots.service_name is None
    assert analysis.slots.query_keywords == ["연금"]
    assert analysis.standalone_query == "86세 연금 자격 및 지원 안내"
    assert extract_slots_rule("연금 말고 돌봄").query_keywords == []


def test_expansion_ranks_each_document_once_per_channel() -> None:
    def row(doc_id: int, *, distance: float = 0.1):
        return SimpleNamespace(
            id=doc_id, payload={"serv_id": str(doc_id), "serv_nm": str(doc_id), "source": "중앙부처"},
            body=f"body {doc_id}", score=1, distance=distance,
        )

    connection = Mock()
    connection.scalar.side_effect = lambda statement, *_: {
        TABLE_AVAILABLE: True, BM25_AVAILABLE: True, CORPUS_DIMENSIONS: 1,
    }[statement]
    lexical = iter(([row(2)], [row(1)], [row(1)]))
    vector = iter(([row(2), row(4, distance=0.7)], [row(3)], [row(3)]))

    def execute(statement, *_):
        if statement is BM25_SEARCH:
            return Mock(all=Mock(return_value=next(lexical)))
        if statement is VECTOR_SEARCH:
            return Mock(all=Mock(return_value=next(vector)))
        return None

    connection.execute.side_effect = execute
    search = HybridWelfareSearch.__new__(HybridWelfareSearch)
    search.db = SimpleNamespace(read=lambda: nullcontext(connection))
    search.use_bm25 = True
    search.embeddings = SimpleNamespace(model="test", embed=Mock(return_value=[[1.0]]))
    search.reranker = SimpleNamespace(model="test", score=Mock(return_value=[0.5, 0.5, 0.5]))

    with patch("app.rag.tools.hybrid.record") as trace:
        hits = search.search(WelfareSlots(), query="정규 질의", expansions=("추가 검색", "확장 검색"), limit=3)
    assert [hit["serv_id"] for hit in hits] == ["2", "1", "3"]
    search.reranker.score.assert_called_once_with("정규 질의", ["body 2", "body 1", "body 3"])
    fusion = next(call.kwargs["ranked"] for call in trace.call_args_list if call.args == ("rank_fusion",))
    assert [item["score"] for item in fusion] == [2 / 61, 1 / 61, 1 / 61]


if __name__ == "__main__":
    test_graph_routes_and_retries()
    test_followup_search_plan()
    test_pre_retrieval_log_allows_missing_service_name()
    test_query_rewrite_prefers_explicit_keyword_over_inferred_theme()
    test_topic_correction_keeps_pension_when_classifier_omits_keyword()
    test_expansion_ranks_each_document_once_per_channel()
