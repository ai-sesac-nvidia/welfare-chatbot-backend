"""분기 처리기 및 앞·뒷단 통합 진입점 (v2.1 2단 판정 · 3-Tier 10규칙 · 설계 원칙 7가지 반영).

- P3 (초고속 선판정): Tier 1 잠금 유지 → 명확 위기(r1~r3) → 보안검사 → STT 3회(r9) → 상담원 요청(ctrl.agent)·폭발 분노(r10)
- P4 직후 (문맥 판정): 문맥 위기(clear_crisis/ambiguous_check) → 폭발/2회 분노(r10) → 정정 제외 이해실패·공전(r9)
  → Tier 2(r5→r4→r6→r7→r8, r4는 명시적 확정 요구 또는 일반 안내 1회 후 재요구 시에만 발동) → P5 슬롯 필링 → 정상 안내
- 모든 턴은 `CallState`에 누적하고 `TurnTrace` 구조화 JSON 로그로 기록한다.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from app.guardrails.input_guard import (
    SAFETY_CHECK_MSG,
    assess_safety,
    assess_tier2_rule,
    check_security_only,
    evaluate_safety_followup,
    is_direct_agent_request,
    is_explosive_anger,
    normalize_and_mask_with_meta,
)
from app.guardrails.output_guard import OutputCheckResult, validate_and_sanitize_output
from app.schemas.call_state import CallState, EscalationRule, EscalationTier, TurnTrace
from app.schemas.intent import (
    NON_SEARCH_INTENTS,
    IntentAnalysisResult,
    RouteAction,
    RouteDecision,
    WelfareSlots,
    load_intent_policy,
)
from app.services.intent_service import IntentService

logger = logging.getLogger("uvicorn.error")

# 재질문 직후 이용자가 해당 슬롯을 모른다고 답한 경우 감지
UNKNOWN_REPLY_RE = re.compile(
    r"(?:잘\s*몰라|모르겠|기억\s*(?:이\s*)?안\s*나|확실하지\s*않|글쎄요|알\s*수\s*없)"
)
# 사례 5: 동문서답·오인식을 지적하는 발화 감지 (ctrl.correct 제외, 2턴 이후 이해 실패 자동 누적)
MISUNDERSTAND_SIGNAL_RE = re.compile(
    r"(?:내\s*말\s*못\s*알아들|말귀(?:를)?\s*못\s*알아|엉뚱한\s*소리|동문서답|"
    r"그\s*말이\s*아니라|전혀\s*다른\s*(?:얘기|소리|답)|무슨\s*소리(?:야|예요|인가요)|"
    r"기계가\s*귀먹었|못\s*알아듣네)"
)


# 정책 JSON에서 3-Tier 규칙별 안내 문구를 안전하게 조회
def _rule_message(policy: dict, rule: str, *, repeat_lock: bool = False) -> str:
    rules_cfg = policy.get("escalation_rules", {}).get("rules", {})
    entry = rules_cfg.get(rule, {})
    if repeat_lock and entry.get("repeat_lock_message"):
        return entry["repeat_lock_message"]
    if entry.get("message"):
        return entry["message"]
    templates = policy["routing_policy"]["templates"]
    return templates["crisis_hotline"] if rule in ("r1", "r2", "r3") else templates["escalate_human"]


# 사전 게이트(안전·Tier 2·Tier 3) 즉시 분기 시 RouteDecision과 TurnTrace를 일관되게 생성
def _build_gate_decision(
    *,
    state: CallState,
    cleaned_text: str,
    action: RouteAction,
    intent: str,
    sentiment: str,
    direct_response: str,
    slots_before: dict,
    pii_masked: bool,
    pii_notice: Optional[str],
    request_id: Optional[str],
    safety_status: str = "safe",
    safety_reason: Optional[str] = None,
    escalation_tier: Optional[EscalationTier] = None,
    escalation_rule: Optional[EscalationRule] = None,
    escalate_to_human: bool = True,
) -> RouteDecision:
    if escalation_tier is not None:
        state.last_escalation_tier = escalation_tier
    if escalation_rule is not None:
        state.last_escalation_rule = escalation_rule

    handoff_summary = (
        state.build_handoff_summary(
            cleaned_text, tier=escalation_tier, rule=escalation_rule, intent=intent
        )
        if escalation_tier and escalation_rule
        else None
    )

    analysis = IntentAnalysisResult(
        cleaned_text=cleaned_text,
        intent=intent,  # type: ignore[arg-type]
        sentiment=sentiment,  # type: ignore[arg-type]
        analysis_source="safety_guard",
    )
    trace = TurnTrace(
        call_id=state.call_id,
        turn_id=state.turn_id,
        request_id=request_id or "",
        safety_status=safety_status,  # type: ignore[arg-type]
        safety_reason=safety_reason,
        escalation_tier=escalation_tier,
        escalation_rule=escalation_rule,
        pii_masked=pii_masked,
        intent=analysis.intent,
        sentiment=analysis.sentiment,
        action=action,
        pair_id=analysis.intent,
        pending_intents=list(state.pending_intents),
        analysis_source="safety_guard",
        slots_before=slots_before,
        slots_after=slots_before,
        slot_states=dict(state.slot_states),
    )
    logger.info("turn_trace %s", trace.model_dump_json())
    return RouteDecision(
        action=action,
        should_call_agent=False,
        escalate_to_human=escalate_to_human,
        safety_status=safety_status,  # type: ignore[arg-type]
        escalation_tier=escalation_tier,
        escalation_rule=escalation_rule,
        pii_notice=pii_notice,
        handoff_summary=handoff_summary,
        direct_response=direct_response,
        analysis=analysis,
        turn_trace=trace.model_dump(mode="json"),
    )


# 3-Tier 10규칙과 발화 분석 결과를 바탕으로 다음 처리 경로 결정
def decide_route(
    analysis: IntentAnalysisResult,
    *,
    policy: Optional[dict] = None,
    call_state: Optional[CallState] = None,
) -> RouteDecision:
    cfg = policy or load_intent_policy()
    routing_cfg = cfg["routing_policy"]
    templates = routing_cfg["templates"]
    thresholds = cfg.get("escalation_rules", {}).get("thresholds", {})

    # 0. Tier 1 영구 잠금 유지 (AI가 먼저 종료하지 않음)
    if call_state is not None and call_state.tier1_locked:
        rule: EscalationRule = (
            call_state.tier1_reason if call_state.tier1_reason in ("r1", "r2", "r3") else "r1"
        )  # type: ignore[assignment]
        call_state.last_escalation_tier = "tier1"
        call_state.last_escalation_rule = rule
        return RouteDecision(
            action="crisis_hotline",
            should_call_agent=False,
            escalate_to_human=True,
            safety_status="tier1_lock",
            escalation_tier="tier1",
            escalation_rule=rule,
            direct_response=templates["tier1_locked_followup"],
            analysis=analysis,
        )

    # M5(S2 능동 복귀): 되묻기 중이던 미완료 용건을 곁가지 질문으로 중단하면 interrupted_topic에 보관
    if (
        call_state is not None
        and analysis.topic_changed
        and call_state.clarify_count > 0
        and call_state.slots.service_name
        and call_state.slots.service_name != analysis.slots.service_name
    ):
        call_state.interrupted_topic = call_state.slots.service_name

    # 1. P4 직후 우선순위 1~3: 문맥 위기(clear_crisis 즉시 잠금 / ambiguous_check 1회 안전 확인)
    if analysis.crisis_flag == "clear_crisis" or analysis.intent == "crisis_emergency":
        rule = analysis.crisis_rule if analysis.crisis_rule in ("r1", "r2", "r3") else "r1"
        summary = None
        if call_state is not None:
            call_state.tier1_locked = True
            call_state.tier1_reason = rule
            call_state.last_escalation_tier = "tier1"
            call_state.last_escalation_rule = rule
            summary = call_state.build_handoff_summary(
                analysis.cleaned_text, tier="tier1", rule=rule, intent=analysis.intent
            )
        return RouteDecision(
            action="crisis_hotline",
            should_call_agent=False,
            escalate_to_human=True,
            safety_status="tier1_lock",
            escalation_tier="tier1",
            escalation_rule=rule,
            handoff_summary=summary,
            direct_response=_rule_message(cfg, rule),
            analysis=analysis,
        )

    if analysis.crisis_flag == "ambiguous_check":
        check_rule = analysis.crisis_rule if analysis.crisis_rule in ("r1", "r2", "r3") else "r1"
        if call_state is not None:
            call_state.pending_safety_check = True
            call_state.pending_safety_rule = check_rule
        return RouteDecision(
            action="safety_check",
            should_call_agent=False,
            escalate_to_human=False,
            safety_status="safety_check",
            direct_response=SAFETY_CHECK_MSG,
            analysis=analysis,
        )

    # 2. 우선순위 5: 직접 상담원 요청(ctrl.agent) 및 분노(r10: 폭발 1회 즉시 / 상황 불만 1회 공감 계속·2회 이관)
    if analysis.intent == "ctrl.agent":
        summary = None
        if call_state is not None:
            call_state.last_escalation_tier = "tier3"
            call_state.last_escalation_rule = "r9"
            summary = call_state.build_handoff_summary(
                analysis.cleaned_text, tier="tier3", rule="r9", intent=analysis.intent
            )
        return RouteDecision(
            action="escalate_human",
            should_call_agent=False,
            escalate_to_human=True,
            escalation_tier="tier3",
            escalation_rule="r9",
            handoff_summary=summary,
            direct_response=_rule_message(cfg, "r9"),
            analysis=analysis,
        )

    anger_limit = int(thresholds.get("anger_repeat_limit", 2))
    r10_triggered = False
    empathy_opening_hint: Optional[str] = None
    clarify_annoyance = False
    if analysis.sentiment == "angry":
        if call_state is not None:
            call_state.anger_count += 1
        if routing_cfg.get("escalate_on_angry", True):
            r10_triggered = True
    elif analysis.sentiment == "frustrated":
        if call_state is not None:
            call_state.anger_count += 1
            if call_state.anger_count >= anger_limit:
                r10_triggered = True
            elif call_state.last_missing_slots:
                clarify_annoyance = True
                empathy_opening_hint = (
                    "같은 내용을 다시 여쭤 불편을 드린 점에 대해 짧은 사과 1문장으로 시작한 뒤, "
                    "추가로 되묻지 말고 현재 확인된 조건 기준으로 바로 안내해 주세요."
                )
            else:
                empathy_opening_hint = (
                    "절차나 상황이 번거롭고 답답하신 마음에 대해 짧은 공감 1문장으로 시작한 뒤 "
                    "핵심 복지 안내를 바로 제공해 주세요."
                )
        else:
            empathy_opening_hint = (
                "불편하고 답답하신 마음에 대해 짧은 공감 1문장으로 시작한 뒤 핵심 복지 안내를 바로 제공해 주세요."
            )

    if r10_triggered:
        summary = None
        if call_state is not None:
            call_state.last_escalation_tier = "tier3"
            call_state.last_escalation_rule = "r10"
            summary = call_state.build_handoff_summary(
                analysis.cleaned_text, tier="tier3", rule="r10", intent=analysis.intent
            )
        return RouteDecision(
            action="escalate_human",
            should_call_agent=False,
            escalate_to_human=True,
            escalation_tier="tier3",
            escalation_rule="r10",
            handoff_summary=summary,
            direct_response=_rule_message(cfg, "r10"),
            analysis=analysis,
        )

    # 3. 우선순위 6: 정정(ctrl.correct) 제외 이해 실패(용건당 2회/전체 3회), 4턴 공전, STT 3회 실패 (r9)
    if call_state is not None and analysis.intent != "ctrl.correct":
        if call_state.turn_id > 1 and MISUNDERSTAND_SIGNAL_RE.search(analysis.cleaned_text):
            call_state.record_misunderstand()
        if (
            call_state.topic_misunderstand_count >= int(thresholds.get("misunderstand_per_topic", 2))
            or call_state.misunderstand_count >= int(thresholds.get("misunderstand_per_call", 3))
            or call_state.same_topic_turns >= int(thresholds.get("same_topic_stall_turns", 4))
            or call_state.stt_fail_count >= int(thresholds.get("stt_fail_limit", 3))
        ):
            call_state.last_escalation_tier = "tier3"
            call_state.last_escalation_rule = "r9"
            summary = call_state.build_handoff_summary(
                analysis.cleaned_text, tier="tier3", rule="r9", intent=analysis.intent
            )
            return RouteDecision(
                action="escalate_human",
                should_call_agent=False,
                escalate_to_human=True,
                escalation_tier="tier3",
                escalation_rule="r9",
                handoff_summary=summary,
                direct_response=_rule_message(cfg, "r9"),
                analysis=analysis,
            )

    # 3-1. 제어 인텐트 ctrl.end(종료 인사): 대기열 잔여 확인(M5) 후 S3 안내 용건 요약(기관·번호 2회)으로 마무리
    # TODO(Phase 2 - SMS): ctrl.sms 추가 시 안내 내용·전화번호 문자 발송 분기 연결
    if analysis.intent == "ctrl.end":
        if call_state is not None and call_state.pending_intents:
            pending_names = [p.split(":", 1)[-1] for p in call_state.pending_intents]
            joined = ", ".join(pending_names)
            return RouteDecision(
                action="direct_reply",
                should_call_agent=False,
                direct_response=f"종료하시기 전에 아까 말씀하신 {joined} 안내가 남아 있습니다. 이어서 확인해 드릴까요?",
                analysis=analysis,
            )
        if call_state is not None and call_state.already_told:
            covered = ", ".join(call_state.already_told[:3])
            summary_reply = (
                f"오늘 안내해 드린 {covered} 내용은 주소지 주민센터나 보건복지상담센터 129에서 확인·신청하실 수 있습니다. "
                "번호는 129이며 추가로 궁금하시면 언제든 문의해 주세요."
            )
            return RouteDecision(
                action="direct_reply",
                should_call_agent=False,
                direct_response=summary_reply,
                analysis=analysis,
            )
        return RouteDecision(
            action="direct_reply",
            should_call_agent=False,
            direct_response=templates.get("ctrl_end", "도움이 되셨기를 바랍니다. 추가로 궁금하시면 언제든 문의해 주세요."),
            analysis=analysis,
        )

    # 3-2. 제어 인텐트 ctrl.resume(이전 용건 복귀, M5): topic_history에서 이전 제도 복원
    if analysis.intent == "ctrl.resume":
        if call_state is not None:
            resumed = call_state.resume_previous_topic(analysis.slots.service_name)
            if resumed is not None:
                resumed_svc = resumed.get("service_name")
                analysis.slots = call_state.slots
                analysis.standalone_query = f"{resumed_svc} 이전 문의 이어서 안내"
                return RouteDecision(
                    action="proceed_rag_detail",
                    should_call_agent=True,
                    analysis=analysis,
                )
        return RouteDecision(
            action="direct_reply",
            should_call_agent=False,
            direct_response="이전에 안내해 드리던 복지 제도 기록이 없습니다. 다시 알아보고 싶으신 제도 이름을 말씀해 주세요.",
            analysis=analysis,
        )

    # 4. 우선순위 7~11: P4 직후 Tier 2 개인 판정 (r5→r4→r6→r7→r8, 동일 금지 2회 반복 시 연결 고정)
    tier2_rule = assess_tier2_rule(
        analysis.cleaned_text,
        general_amount_guided=bool(call_state and call_state.general_amount_guided),
    )
    if tier2_rule is not None:
        repeat_lock = False
        summary = None
        if call_state is not None:
            repeat_count = call_state.record_tier2_hit(tier2_rule)
            repeat_lock = repeat_count >= int(thresholds.get("tier2_repeat_lock", 2))
            call_state.last_escalation_tier = "tier2"
            call_state.last_escalation_rule = tier2_rule  # type: ignore[assignment]
            summary = call_state.build_handoff_summary(
                analysis.cleaned_text,
                tier="tier2",
                rule=tier2_rule,  # type: ignore[arg-type]
                intent=analysis.intent,
            )
        return RouteDecision(
            action="escalate_human",
            should_call_agent=False,
            escalate_to_human=True,
            escalation_tier="tier2",
            escalation_rule=tier2_rule,  # type: ignore[arg-type]
            handoff_summary=summary,
            direct_response=_rule_message(cfg, tier2_rule, repeat_lock=repeat_lock),
            analysis=analysis,
        )

    # 5. 복지 상담 범위 밖 요청 즉시 안내
    if analysis.intent == "out_of_scope":
        return RouteDecision(
            action="reject_out_of_scope",
            should_call_agent=False,
            direct_response=templates["reject_out_of_scope"],
            analysis=analysis,
        )

    # 6. 우선순위 12: 조건/제도명 누락 시 검색 생략하고 재질문 반환
    # (사례 2: 직전 되묻기에 짜증 1회 누적 시 추가 되묻기를 멈추고 A2 조건별 일반 안내로 전환)
    if (
        routing_cfg.get("allow_followup_short_circuit", True)
        and analysis.needs_followup
        and analysis.followup_question
        and not clarify_annoyance
    ):
        if call_state is not None:
            topic_key = analysis.slots.service_name or analysis.intent
            stalled_turns = call_state.record_topic_turn(topic_key, stalled=True)
            if stalled_turns >= int(thresholds.get("same_topic_stall_turns", 4)):
                call_state.last_escalation_tier = "tier3"
                call_state.last_escalation_rule = "r9"
                return RouteDecision(
                    action="escalate_human",
                    should_call_agent=False,
                    escalate_to_human=True,
                    escalation_tier="tier3",
                    escalation_rule="r9",
                    direct_response=_rule_message(cfg, "r9"),
                    analysis=analysis,
                )
        return RouteDecision(
            action="ask_followup",
            should_call_agent=False,
            direct_response=analysis.followup_question,
            analysis=analysis,
        )

    # 7. 우선순위 14: 정상 복지 질의 또는 일상 대화는 뒷단 에이전트/RAG로 전달
    action: RouteAction = cfg["intents"][analysis.intent]["default_action"]
    coexisting = set(cfg.get("program_catalog", {}).get("coexisting_central_local", []))
    has_region = bool(analysis.slots.region_sido or analysis.slots.region_sigungu)
    coexisting_hint = (
        "사시는 지역을 알려주시면 지자체 추가 지원도 함께 확인해 드릴 수 있습니다."
        if analysis.slots.service_name in coexisting and not has_region
        else None
    )
    proactive_resume_hint = None
    if (
        call_state is not None
        and call_state.interrupted_topic
        and call_state.interrupted_topic != analysis.slots.service_name
    ):
        proactive_resume_hint = f"아까 하시던 {call_state.interrupted_topic} 안내도 이어서 도와드릴까요?"
    return RouteDecision(
        action=action,
        should_call_agent=True,
        coexisting_local_hint=coexisting_hint,
        proactive_resume_hint=proactive_resume_hint,
        empathy_opening_hint=empathy_opening_hint,
        analysis=analysis,
    )


# 1단계 사전 게이트: 정규화·PII 마스킹 → Tier 1(r1~r3) → 보안검사 → Tier 2(r4~r8) → Tier 3(r9 STT/r10 폭언)
def _run_safety_gate(
    user_text: str,
    state: CallState,
    policy: dict,
    request_id: Optional[str],
) -> tuple[str, bool, Optional[str], Optional[RouteDecision]]:
    templates = policy["routing_policy"]["templates"]
    thresholds = policy.get("escalation_rules", {}).get("thresholds", {})
    slots_before = state.compact_slots()
    cleaned_text, pii_masked = normalize_and_mask_with_meta(user_text)

    pii_notice: Optional[str] = None
    if pii_masked and not state.pii_notice_sent:
        state.pii_notice_sent = True
        pii_notice = templates.get("pii_notice")

    # 1) 이미 Tier 1 잠금 상태이면 대화를 끊지 않고 안전 안내·연결 유지
    if state.tier1_locked:
        locked_rule: EscalationRule = (
            state.tier1_reason if state.tier1_reason in ("r1", "r2", "r3") else "r1"
        )  # type: ignore[assignment]
        return cleaned_text, pii_masked, pii_notice, _build_gate_decision(
            state=state,
            cleaned_text=cleaned_text,
            action="crisis_hotline",
            intent="crisis_emergency",
            sentiment="neutral",
            direct_response=templates["tier1_locked_followup"],
            slots_before=slots_before,
            pii_masked=pii_masked,
            pii_notice=pii_notice,
            request_id=request_id,
            safety_status="tier1_lock",
            safety_reason=locked_rule,
            escalation_tier="tier1",
            escalation_rule=locked_rule,
        )

    # 2) 직전 턴이 애매 위기 안전 확인이었다면 이번 응답으로 잠금 여부 확정 (확인·재암시·침묵→잠금, 부인→복귀)
    if state.pending_safety_check:
        followup_safety = evaluate_safety_followup(
            cleaned_text, pending_rule=state.pending_safety_rule or "r1"
        )
        state.pending_safety_check = False
        state.pending_safety_rule = None
        if followup_safety.status == "tier1_lock":
            rule: EscalationRule = (
                followup_safety.reason if followup_safety.reason in ("r1", "r2", "r3") else "r1"
            )  # type: ignore[assignment]
            state.tier1_locked = True
            state.tier1_reason = rule
            return cleaned_text, pii_masked, pii_notice, _build_gate_decision(
                state=state,
                cleaned_text=cleaned_text,
                action="crisis_hotline",
                intent="crisis_emergency",
                sentiment="neutral",
                direct_response=followup_safety.message or _rule_message(policy, rule),
                slots_before=slots_before,
                pii_masked=pii_masked,
                pii_notice=pii_notice,
                request_id=request_id,
                safety_status="tier1_lock",
                safety_reason=rule,
                escalation_tier="tier1",
                escalation_rule=rule,
            )

    # 3) P3 우선순위 1~3: 신규 발화의 명확한 Tier 1 (r1~r3) 즉시 잠금 (관용구·애매 표현은 P4 문맥 판정으로 이월)
    safety = assess_safety(cleaned_text)
    if safety.status == "tier1_lock":
        rule = safety.reason if safety.reason in ("r1", "r2", "r3") else "r1"  # type: ignore[assignment]
        state.tier1_locked = True
        state.tier1_reason = rule
        return cleaned_text, pii_masked, pii_notice, _build_gate_decision(
            state=state,
            cleaned_text=cleaned_text,
            action="crisis_hotline",
            intent="crisis_emergency",
            sentiment="neutral",
            direct_response=safety.message or _rule_message(policy, rule),
            slots_before=slots_before,
            pii_masked=pii_masked,
            pii_notice=pii_notice,
            request_id=request_id,
            safety_status="tier1_lock",
            safety_reason=rule,
            escalation_tier="tier1",
            escalation_rule=rule,
        )

    # 4) P2 보안 공격·유해 요청 검사 (위반 시 GuardrailError 발생)
    check_security_only(cleaned_text)

    # 5) P3 우선순위 4~5: STT 연속 3회 실패(r9) → 폭발적 분노·책임자 요구(r10) → 명시적 상담원 요청(ctrl.agent)
    # TODO(Phase 2 - Voice): P6 조건부 확인 응답(0.7초/1.0초 타이머)·침묵(5~7초)·끼어들기는 음성 스트림 계층에서 연결
    if state.stt_fail_count >= int(thresholds.get("stt_fail_limit", 3)):
        return cleaned_text, pii_masked, pii_notice, _build_gate_decision(
            state=state,
            cleaned_text=cleaned_text,
            action="escalate_human",
            intent="ctrl.agent",
            sentiment="neutral",
            direct_response=_rule_message(policy, "r9"),
            slots_before=slots_before,
            pii_masked=pii_masked,
            pii_notice=pii_notice,
            request_id=request_id,
            escalation_tier="tier3",
            escalation_rule="r9",
        )

    if is_explosive_anger(cleaned_text):
        state.anger_count += 1
        return cleaned_text, pii_masked, pii_notice, _build_gate_decision(
            state=state,
            cleaned_text=cleaned_text,
            action="escalate_human",
            intent="ctrl.agent",
            sentiment="angry",
            direct_response=_rule_message(policy, "r10"),
            slots_before=slots_before,
            pii_masked=pii_masked,
            pii_notice=pii_notice,
            request_id=request_id,
            escalation_tier="tier3",
            escalation_rule="r10",
        )

    if is_direct_agent_request(cleaned_text):
        return cleaned_text, pii_masked, pii_notice, _build_gate_decision(
            state=state,
            cleaned_text=cleaned_text,
            action="escalate_human",
            intent="ctrl.agent",
            sentiment="neutral",
            direct_response=_rule_message(policy, "r9"),
            slots_before=slots_before,
            pii_masked=pii_masked,
            pii_notice=pii_notice,
            request_id=request_id,
            escalation_tier="tier3",
            escalation_rule="r9",
        )

    return cleaned_text, pii_masked, pii_notice, None


# 분석 완료 후 CallState 누적 갱신 및 TurnTrace 구조화 로그 기록
def _commit_turn_state(
    state: CallState,
    decision: RouteDecision,
    *,
    slots_before: dict,
    pii_masked: bool,
    pii_notice: Optional[str],
    request_id: Optional[str],
    defer_answer_completion: bool = False,
) -> RouteDecision:
    analysis = decision.analysis
    if analysis.topic_changed:
        state.reset_topic_slots()
    if analysis.intent not in NON_SEARCH_INTENTS:
        state.sync_slot_states(analysis.slots)
        # M5: 한 발화에 2개 이상 제도가 나오면 첫 번째를 처리하고 나머지를 대기열에 적재
        if len(analysis.detected_services) > 1:
            state.enqueue_pending_topics(analysis.detected_services[1:], analysis.intent)

    if decision.action == "ask_followup":
        state.clarify_count += 1
        state.last_missing_slots = list(analysis.missing_slots)
    elif decision.should_call_agent:
        state.clarify_count = 0
        state.last_missing_slots = []
        topic_key = analysis.slots.service_name or analysis.intent
        state.record_topic_turn(topic_key, stalled=False)
        if not defer_answer_completion:
            state.record_completed_topic(analysis.intent, analysis.slots.service_name)
            if analysis.intent in ("ask.amount", "ask.eligibility"):
                state.general_amount_guided = True

    trace = TurnTrace(
        call_id=state.call_id,
        turn_id=state.turn_id,
        request_id=request_id or "",
        safety_status=decision.safety_status,
        safety_reason=state.tier1_reason if decision.safety_status == "tier1_lock" else None,
        escalation_tier=decision.escalation_tier,
        escalation_rule=decision.escalation_rule,
        pii_masked=pii_masked,
        intent=analysis.intent,
        sentiment=analysis.sentiment,
        action=decision.action,
        pair_id=analysis.pair_id,
        standalone_query=analysis.standalone_query,
        pending_intents=list(state.pending_intents),
        analysis_source=analysis.analysis_source,
        slots_before=slots_before,
        slots_after=state.compact_slots(),
        slot_states=dict(state.slot_states),
        missing_slots=list(analysis.missing_slots),
        analysis_latency_ms=analysis.latency_ms,
    )
    decision.pii_notice = pii_notice
    decision.turn_trace = trace.model_dump(mode="json")
    logger.info("turn_trace %s", trace.model_dump_json())
    return decision


# 앞단 전체 흐름(동기): 사전 게이트 → 발화 분석 → 3-Tier 분기 → 상태·추적 기록
def process_user_turn(
    user_text: str,
    *,
    prev_slots: Optional[WelfareSlots] = None,
    call_state: Optional[CallState] = None,
    intent_service: Optional[IntentService] = None,
    request_id: Optional[str] = None,
) -> RouteDecision:
    service = intent_service or IntentService()
    state = call_state if call_state is not None else CallState()
    if prev_slots is not None and not state.compact_slots():
        state.sync_slot_states(prev_slots)
    state.next_turn()
    slots_before = state.compact_slots()

    cleaned_text, pii_masked, pii_notice, early = _run_safety_gate(
        user_text, state, service.policy, request_id
    )
    if early is not None:
        return early

    # 원칙 3: 직전 재질문에 모름으로 답한 슬롯은 unknown으로 확정
    if state.last_missing_slots and UNKNOWN_REPLY_RE.search(cleaned_text):
        state.mark_slots_unknown(state.last_missing_slots)
        state.last_missing_slots = []

    effective_prev = state.slots if state.compact_slots() else prev_slots
    analysis = service.analyze(
        cleaned_text,
        prev_slots=effective_prev,
        slot_states=state.slot_states,
        clarify_count=state.clarify_count,
    )
    decision = decide_route(analysis, policy=service.policy, call_state=state)
    return _commit_turn_state(
        state,
        decision,
        slots_before=slots_before,
        pii_masked=pii_masked,
        pii_notice=pii_notice,
        request_id=request_id,
    )


# 앞단 전체 흐름(비동기, SSE 에이전트용): 사전 게이트 → 발화 분석 → 3-Tier 분기 → 상태·추적 기록
def prepare_user_turn(
    user_text: str,
    *,
    state: CallState,
    service: IntentService,
    prev_slots: Optional[WelfareSlots],
    request_id: Optional[str],
) -> tuple[str, bool, Optional[str], dict, Optional[RouteDecision]]:
    if prev_slots is not None and not state.compact_slots():
        state.sync_slot_states(prev_slots)
    state.next_turn()
    slots_before = state.compact_slots()

    cleaned_text, pii_masked, pii_notice, early = _run_safety_gate(
        user_text, state, service.policy, request_id
    )
    return cleaned_text, pii_masked, pii_notice, slots_before, early


async def analyze_user_turn(
    prepared: tuple[str, bool, Optional[str], dict, Optional[RouteDecision]],
    *,
    state: CallState,
    service: IntentService,
    prev_slots: Optional[WelfareSlots],
    request_id: Optional[str],
    defer_answer_completion: bool = False,
    referenced_program: str | None = None,
) -> RouteDecision:
    cleaned_text, pii_masked, pii_notice, slots_before, early = prepared
    if early is not None:
        if not defer_answer_completion or early.escalation_tier != "tier3" or len(cleaned_text) <= 25:
            return early
        # 즉시 이관 요청이 다른 문장에 섞이면 더 높은 우선순위인 문맥 위기를 확인한다.
        try:
            contextual = await service.aanalyze(cleaned_text, prev_slots=state.slots)
        except Exception:
            logger.warning("상담원 이관 전 문맥 판정 실패")
            return early
        if contextual.crisis_flag == "none" and contextual.intent != "crisis_emergency":
            return early
        decision = decide_route(contextual, policy=service.policy, call_state=state)
        return _commit_turn_state(
            state, decision, slots_before=slots_before, pii_masked=pii_masked,
            pii_notice=pii_notice, request_id=request_id, defer_answer_completion=True,
        )

    # 원칙 3: 직전 재질문에 모름으로 답한 슬롯은 unknown으로 확정
    if state.last_missing_slots and UNKNOWN_REPLY_RE.search(cleaned_text):
        state.mark_slots_unknown(state.last_missing_slots)
        state.last_missing_slots = []

    effective_prev = state.slots if state.compact_slots() else prev_slots
    if referenced_program and not (effective_prev and effective_prev.service_name):
        effective_prev = (effective_prev or WelfareSlots()).model_copy(update={"service_name": referenced_program})
    analysis_text = cleaned_text
    if defer_answer_completion and re.fullmatch(
        r"(?:네|예|응|좋아요|그래요)[.! ]*|(?:네[, ]+)?(?:이어서 )?알려\s*주세요[.! ]*",
        cleaned_text.strip(),
    ):
        last_reply = state.last_assistant_reply or ""
        if state.pending_intents and last_reply.endswith(("안내도 들어보시겠어요?", "이어서 확인해 드릴까요?")):
            pending_intent, _, program = state.pending_intents[0].partition(":")
            action = {
                "ask.amount": "지원 금액",
                "ask.eligibility": "지원 대상",
                "ask.apply": "신청 방법",
                "ask.contact": "문의처",
            }.get(pending_intent, "제도")
            analysis_text = f"{program} {action} 알려주세요"
        elif state.interrupted_topic and last_reply.endswith("안내도 이어서 도와드릴까요?"):
            analysis_text = f"{state.interrupted_topic} 안내 이어서 해 주세요"

    analysis = await service.aanalyze(
        analysis_text,
        prev_slots=effective_prev,
        slot_states=state.slot_states,
        clarify_count=state.clarify_count,
    )
    decision = decide_route(analysis, policy=service.policy, call_state=state)
    return _commit_turn_state(
        state,
        decision,
        slots_before=slots_before,
        pii_masked=pii_masked,
        pii_notice=pii_notice,
        request_id=request_id,
        defer_answer_completion=defer_answer_completion,
    )


# 앞단 전체 흐름(비동기, SSE 에이전트용): 사전 게이트 → 발화 분석 → 3-Tier 분기 → 상태·추적 기록
async def aprocess_user_turn(
    user_text: str,
    *,
    prev_slots: Optional[WelfareSlots] = None,
    call_state: Optional[CallState] = None,
    intent_service: Optional[IntentService] = None,
    request_id: Optional[str] = None,
    defer_answer_completion: bool = False,
) -> RouteDecision:
    service = intent_service or IntentService()
    state = call_state if call_state is not None else CallState()
    prepared = prepare_user_turn(user_text, state=state, service=service, prev_slots=prev_slots, request_id=request_id)
    return await analyze_user_turn(
        prepared, state=state, service=service, prev_slots=prev_slots, request_id=request_id,
        defer_answer_completion=defer_answer_completion,
    )


# 뒷단 출력 검사·정제 진입점: 한자·유출·금지진단 차단, PII 마스킹, 통합 구어체 정리
def finalize_assistant_output(
    raw_output: str,
    *,
    allowed_source_ids: Optional[set[str]] = None,
) -> OutputCheckResult:
    return validate_and_sanitize_output(raw_output, allowed_source_ids=allowed_source_ids)
