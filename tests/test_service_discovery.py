import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.agents.intent_node import make_intent_node
from app.agents.router_node import make_router_node
from app.agents.state import TurnContext
from app.rag.discovery import choice_name
from app.schemas.call_state import CallState
from app.schemas.intent import IntentAnalysisResult, WelfareSlots
from app.services.intent_service import IntentService


class DiscoveryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.service = IntentService()
        self.rag = Mock()
        self.rag.search_welfare.return_value = [
            {"serv_id": str(i), "serv_nm": name, "retrieval": "bm25"}
            for i, name in enumerate(["미숙아 의료비 지원", "노인 무릎 수술 지원", "노인 개안수술비 지원"])
        ]
        self.ctx = TurnContext(question="수술비", request_id="test", meter=Mock(), call_state=CallState())
        self.ctx.call_state.next_turn()
        self.runtime = SimpleNamespace(context=self.ctx)
        self.analysis = IntentAnalysisResult(
            cleaned_text="노인 수술비 자격이 궁금해요", intent="ask.eligibility", sentiment="neutral",
            standalone_query="노년 수술 의료비 지원 대상 및 자격 조건",
            slots=WelfareSlots(life_cycle="노년", query_keywords=["수술", "의료비"]),
            needs_followup=True, missing_slots=["service_name"], followup_question="제도명은요?",
        )

    async def route(self, resolution="current_topic"):
        with patch("app.agents.router_node.get_stream_writer", return_value=Mock()):
            return await make_router_node(self.service, rag_service=self.rag)(
                {"analysis": self.analysis, "context_resolution": resolution}, self.runtime,
            )

    async def test_select_after_session_restore(self):
        first = await self.route()
        names = first["decision"].turn_trace["candidate_services"]
        self.assertEqual(names, ["노인 무릎 수술 지원", "노인 개안수술비 지원"])
        self.assertIn("2번", first["final_answer"])
        state = CallState.from_metadata(self.ctx.call_state.to_metadata())
        self.assertEqual(choice_name("무릎이요", state.service_choices), names[0])
        self.assertIsNone(choice_name("수술이요", state.service_choices))
        self.assertIsNone(choice_name("네", state.service_choices))
        self.ctx.call_state = state
        state.next_turn()
        selected = await make_intent_node(self.service)({"cleaned_text": "2번이요"}, self.runtime)
        self.analysis = selected["analysis"]
        self.assertEqual(self.analysis.intent, "ask.eligibility")
        self.assertEqual(self.analysis.slots.service_name, names[1])
        self.assertIn(names[1], self.analysis.standalone_query)
        second = await self.route(selected["context_resolution"])
        self.assertTrue(second["decision"].action.startswith("proceed_rag_"))
        self.assertIsNone(state.service_choices)
        self.rag.search_welfare.assert_called_once()

    async def test_ambiguous_context(self):
        await self.route("ambiguous")
        self.rag.search_welfare.assert_not_called()

    async def test_no_result(self):
        self.rag.search_welfare.return_value = []
        self.assertEqual((await self.route())["final_answer"], "제도명은요?")
        self.assertIsNone(self.ctx.call_state.service_choices)

    async def test_other_missing_slot(self):
        self.analysis.missing_slots = ["region"]
        await self.route()
        self.rag.search_welfare.assert_not_called()

    async def test_failure(self):
        self.rag.search_welfare.side_effect = RuntimeError()
        with self.assertLogs("uvicorn.error", level="WARNING"):
            self.assertEqual((await self.route())["final_answer"], "제도명은요?")
        self.assertIsNone(self.ctx.call_state.service_choices)

    async def test_single_confirmation_expires(self):
        self.rag.search_welfare.return_value = self.rag.search_welfare.return_value[1:2]
        await self.route()
        state = self.ctx.call_state
        self.assertEqual(choice_name("네", state.service_choices), "노인 무릎 수술 지원")
        self.assertIsNone(choice_name("2번", state.service_choices))
        state.next_turn()
        state.next_turn()
        self.assertIsNone(state.service_choices)

    async def test_handoff(self):
        self.analysis.intent = "ctrl.agent"
        self.analysis.sentiment = "angry"
        decision = (await self.route())["decision"]
        self.assertEqual(decision.route, "handoff_t3")
        self.rag.search_welfare.assert_not_called()

    async def test_phone_repeat_then_select(self):
        self.ctx.call_mode = True
        first = await self.route()
        self.assertEqual(first["final_answer"], "무릎 수술 쪽인가요, 아니면 눈 수술 쪽인가요?")
        state = self.ctx.call_state
        for reply in ("네", "다시 말씀해 주세요"):
            state.next_turn()
            result = await make_intent_node(self.service)({"cleaned_text": reply}, self.runtime)
            self.analysis = result["analysis"]
            repeated = await self.route(result["context_resolution"])
            self.assertEqual(repeated["final_answer"], first["final_answer"])
            self.assertEqual(state.service_choices.intent, "ask.eligibility")
        state.next_turn()
        selected = await make_intent_node(self.service)({"cleaned_text": "눈 쪽이요."}, self.runtime)
        self.assertEqual(selected["analysis"].slots.service_name, "노인 개안수술비 지원")
        self.assertEqual(selected["analysis"].intent, "ask.eligibility")
        self.rag.search_welfare.assert_called_once()

    async def test_phone_spoken_choices(self):
        self.ctx.call_mode = True
        await self.route()
        choices = self.ctx.call_state.service_choices
        for reply in ("무릎이요", "무릎 수술이에요", "첫 번째 거요", "앞에 거요"):
            self.assertEqual(choice_name(reply, choices, call_mode=True), choices.names[0])
        for reply in ("눈이요", "눈 수술이요", "두 번째요", "뒤에 거요"):
            self.assertEqual(choice_name(reply, choices, call_mode=True), choices.names[1])
        for reply in ("아니요", "둘 다 아니에요", "무릎 말고", "눈은 아니에요", "상담원 연결"):
            self.assertIsNone(choice_name(reply, choices, call_mode=True))
        self.assertIsNone(choice_name("눈이요", choices))

    async def test_phone_single_choice(self):
        self.ctx.call_mode = True
        self.rag.search_welfare.return_value = self.rag.search_welfare.return_value[2:]
        result = await self.route()
        self.assertEqual(result["final_answer"], "눈 수술에 대해 문의하신 게 맞나요?")
        choices = self.ctx.call_state.service_choices
        self.assertEqual(choice_name("네 맞아요", choices, call_mode=True), choices.names[0])

    def test_call_mode_defaults(self):
        from app.api.static_chat import StaticPrompt
        from app.schemas.messages import MessageCreate

        self.assertFalse(StaticPrompt(message="질문").call_mode)
        self.assertTrue(StaticPrompt(message="질문", call_mode=True).call_mode)
        self.assertFalse(MessageCreate(content="질문").call_mode)

    async def test_explicit_knee_skips_choice_and_filters_evidence(self):
        from app.agents.rag_node import make_rag_node

        self.analysis.cleaned_text = "지금 그 이번에 내가 무릎 수술을 했는데 말이야, 나라에서 돈 주는거 있어?"
        self.analysis.slots = WelfareSlots(query_keywords=["수술"])
        self.analysis.standalone_query = "수술 의료비 지원 대상"
        self.rag.search_welfare.return_value[1]["serv_nm"] = "노인 무릎인공관절 수술 지원 사업"
        state = await self.route()
        decision = state["decision"]
        self.assertEqual(decision.action, "proceed_rag_detail")
        self.assertEqual(decision.route, "answer")
        self.assertTrue(decision.should_call_agent)
        self.assertEqual(decision.turn_trace["slot_states"]["service_name"], "inferred")
        self.assertEqual(decision.analysis.slots.service_name, "노인 무릎인공관절 수술 지원 사업")
        self.assertFalse(decision.analysis.missing_slots)
        self.assertIsNone(self.ctx.call_state.service_choices)
        self.assertIn("무릎", self.rag.search_welfare.call_args.kwargs["query"])
        result = await make_rag_node(self.rag)(state, self.runtime)
        self.assertEqual(result["allowed_source_ids"], {"1"})

    async def test_explicit_eye_phone(self):
        self.ctx.call_mode = True
        self.analysis.cleaned_text = "눈 수술 비용 지원이 있나요?"
        decision = (await self.route())["decision"]
        self.assertEqual(decision.analysis.slots.service_name, "노인 개안수술비 지원")
        self.assertEqual(decision.route, "answer")

    async def test_multiple_procedures_still_clarify(self):
        self.analysis.cleaned_text = "무릎과 눈 수술 지원을 알고 싶어요"
        self.assertEqual((await self.route())["decision"].route, "clarify")

    async def test_back_surgery_does_not_select_knee(self):
        for text, phone in [
            ("무릎도 아프지만 이번에 받은 건 허리 수술이에요. 지원되나요?", True),
            ("무릎 수술은 안 했고 허리 수술을 받았어요. 지원되나요?", False),
        ]:
            with self.subTest(text=text):
                self.ctx.call_state = CallState()
                self.ctx.call_mode = phone
                self.analysis.cleaned_text = text
                self.analysis.slots.query_keywords = ["무릎", "수술"]
                result = await self.route()
                self.assertEqual(result["decision"].route, "clarify")
                self.assertIn("허리", result["final_answer"])
                self.assertNotIn("무릎", result["final_answer"])
                self.assertIsNone(self.ctx.call_state.service_choices)
                self.assertIsNone(self.analysis.slots.service_name)
                self.assertIn("허리", self.rag.search_welfare.call_args.kwargs["query"])

    def test_procedure_scope(self):
        from app.rag.keywords import surgery_sites

        for text, expected in [
            ("무릎 수술은 안 했어요", set()),
            ("무릎 수술을 받지 않았고 눈 수술을 받았어요", {"개안"}),
            ("눈 수술 말고 무릎 수술비요", {"무릎"}),
            ("눈이 아픈데 무릎 인공관절 수술했어요", {"무릎"}),
            ("무릎과 눈 수술", {"무릎", "개안"}),
            ("무릎 수술이랑 허리 디스크 수술", {"무릎", "허리"}),
            ("노인 수술비 지원", None),
        ]:
            with self.subTest(text=text):
                self.assertEqual(surgery_sites(text), expected)

    async def test_original_topic_overrides_generic_query(self):
        self.analysis.cleaned_text = "월세 말고 전기요금 감면 대상이 궁금해요"
        self.analysis.slots = WelfareSlots(query_keywords=["월세"])
        self.analysis.standalone_query = "지원 자격 조건"
        self.rag.search_welfare.return_value = [
            {"serv_id": str(i), "serv_nm": name, "retrieval": "bm25"}
            for i, name in enumerate(["청년 월세 지원", "수도요금 감면", "전기요금 복지할인"])
        ]
        decision = (await self.route())["decision"]
        self.assertEqual(decision.route, "answer")
        self.assertEqual(decision.analysis.slots.service_name, "전기요금 복지할인")
        self.assertIn("전기", self.rag.search_welfare.call_args.kwargs["query"])
        self.assertNotIn("월세", self.rag.search_welfare.call_args.args[0].query_keywords)

    async def test_compound_noun_precedes_scattered_matches(self):
        self.analysis.cleaned_text = "아동수당 얼마나 받을 수 있나요?"
        self.analysis.slots = WelfareSlots()
        self.analysis.standalone_query = "지원 금액"
        self.rag.search_welfare.return_value = [
            {"serv_id": str(i), "serv_nm": name, "retrieval": "bm25"}
            for i, name in enumerate(["입양아동 양육수당 지원", "아동수당 지급"])
        ]
        decision = (await self.route())["decision"]
        self.assertEqual(decision.analysis.slots.service_name, "아동수당 지급")

    async def test_multiple_scholarships_require_choice(self):
        self.ctx.call_mode = True
        self.analysis.cleaned_text = "국가장학금 대상이 누구예요?"
        self.analysis.slots = WelfareSlots()
        self.rag.search_welfare.return_value = [
            {"serv_id": str(i), "serv_nm": name, "retrieval": "bm25"}
            for i, name in enumerate(["국가보훈대상자 장학금", "국가장학금", "우수학생 국가장학금"])
        ]
        result = await self.route()
        self.assertEqual(result["decision"].route, "clarify")
        self.assertEqual(self.ctx.call_state.service_choices.names, ["국가장학금", "우수학생 국가장학금"])

    async def test_body_match_alone_does_not_confirm(self):
        self.analysis.cleaned_text = "난방비 지원은 얼마나 되나요?"
        self.analysis.slots = WelfareSlots()
        self.rag.search_welfare.return_value = [
            {"serv_id": "1", "serv_nm": "에너지 바우처", "benefit": "난방비 지원", "retrieval": "bm25"},
        ]
        result = await self.route()
        self.assertEqual(result["decision"].route, "clarify")
        self.assertIn("에너지 바우처", result["final_answer"])

    async def test_explore_reranks_after_retrieval(self):
        from app.agents.rag_node import make_rag_node

        self.analysis.intent = "ask.explore"
        self.analysis.cleaned_text = "청년 월세 지원 있나요?"
        self.analysis.standalone_query = "지원 제도"
        self.analysis.slots = WelfareSlots()
        self.analysis.missing_slots = []
        self.analysis.needs_followup = False
        self.analysis.followup_question = None
        self.rag.search_welfare.return_value = [
            {"serv_id": str(i), "serv_nm": name, "retrieval": "bm25"}
            for i, name in enumerate(["월세대출", "월세 보증", "전세 대출", "청년월세 지원사업"])
        ]
        state = await self.route()
        result = await make_rag_node(self.rag)(state, self.runtime)
        self.assertEqual(result["allowed_source_ids"], {"3"})
        self.assertIn("월세", self.rag.search_welfare.call_args.kwargs["query"])
