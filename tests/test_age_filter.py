import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.agents.rag_node import make_rag_node
from app.agents.router_node import make_router_node
from app.agents.state import TurnContext
from app.rag.age_filter import age_conflict, applicant_age, policy_age
from app.schemas.call_state import CallState
from app.schemas.intent import IntentAnalysisResult, WelfareSlots, extract_slots_rule
from app.services.intent_service import IntentService


QUESTION = "이번에 내가 월세지원을 받으려 하는데 1960년생도 받을수있어?"
YOUTH = {
    "serv_id": "Y", "serv_nm": "청년월세 지원사업", "retrieval": "bm25",
    "target_detail": "※ 신규 접수 기간 안내\r19세~34세 독립거주 무주택 청년 중 소득 기준 충족자 ※ &#9312; 30세 이상, 혼인",
}


class AgeFilterTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.analysis = IntentAnalysisResult(
            intent="ask.eligibility", sentiment="neutral", cleaned_text=QUESTION,
            slots=extract_slots_rule(QUESTION), standalone_query="노년 월세 지원 대상",
            missing_slots=["service_name"], needs_followup=True, followup_question="제도명은요?",
        )
        self.runtime = SimpleNamespace(context=TurnContext(
            question=QUESTION, request_id="age-test", meter=Mock(), call_state=CallState(),
        ))
        self.rag = Mock()
        self.rag.search_welfare.return_value = [
            YOUTH,
            {"serv_id": "L", "serv_nm": "주거안정 월세대출", "retrieval": "bm25"},
            {"serv_id": "G", "serv_nm": "주거안정 월세대출 보증", "retrieval": "bm25"},
        ]

    def test_birthday_boundary(self):
        self.analysis.cleaned_text = "2026년 기준 1960년생"
        self.analysis.slots.age = 25
        self.assertEqual(applicant_age(self.analysis), (65, 66))
        self.assertTrue(age_conflict((65, 66), YOUTH))
        self.assertFalse(age_conflict((34, 35), YOUTH))
        self.assertFalse(age_conflict((18, 19), YOUTH))
        self.assertFalse(age_conflict(None, YOUTH))
        self.assertFalse(age_conflict((21, 21), YOUTH))

    def test_limits_and_uncertain_conditions(self):
        for text, expected in [
            ("지원 대상: 만 19세 이상 34세 이하", (19, 34)),
            ("만 65세 이상 어르신", (65, 120)),
            ("만 18세 미만", (0, 17)),
            ("19~39세", (19, 39)),
            ("만 18세 미만 자녀를 둔 가구", None),
            ("만 19~34세 청년 ※ 군 복무 기간만큼 상한 연장", None),
            ("19~34세 또는 65세 이상", None),
            ("월세 60만원 이하, 보증금 1억원 이하", None),
        ]:
            with self.subTest(text=text):
                self.assertEqual(policy_age({"target_detail": text}), expected)

    async def test_candidates(self):
        with patch("app.agents.router_node.get_stream_writer", return_value=Mock()):
            result = await make_router_node(IntentService(), rag_service=self.rag)(
                {"analysis": self.analysis, "context_resolution": "current_topic"}, self.runtime,
            )
        self.assertEqual(result["decision"].turn_trace["candidate_services"],
                         ["주거안정 월세대출", "주거안정 월세대출 보증"])
        self.assertNotIn("청년", result["final_answer"])

    async def test_evidence_and_explicit_policy(self):
        self.analysis.intent = "ask.explore"
        self.analysis.needs_followup = False
        self.analysis.missing_slots = []
        self.analysis.slots = WelfareSlots(age_band="65-69")
        self.analysis.cleaned_text = "월세 지원"
        with patch("app.agents.router_node.get_stream_writer", return_value=Mock()):
            state = await make_router_node(IntentService())({"analysis": self.analysis}, self.runtime)
        rag = make_rag_node(self.rag)
        result = await rag(state, self.runtime)
        self.assertEqual(result["allowed_source_ids"], {"L", "G"})
        state["decision"].analysis.slots.service_name = YOUTH["serv_nm"]
        state["decision"].analysis.cleaned_text = "청년월세 지원사업에 1960년생도 신청할 수 있나요?"
        result = await rag(state, self.runtime)
        self.assertEqual(result["allowed_source_ids"], {"Y"})
