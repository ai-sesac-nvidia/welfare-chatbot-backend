"""P7 복지 지식 근거 검색 노드."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.runtime import Runtime
from starlette.concurrency import run_in_threadpool

from app.agents.state import CounselState, TurnContext
from app.rag.age_filter import age_conflict, applicant_age
from app.rag.debug import record, record_payload, search_stage, search_trace
from app.rag.keywords import KeywordFocus
from app.rag.queries import expand, rewrite
from app.services.welfares import WelfareService

logger = logging.getLogger("uvicorn.error")
NO_EVIDENCE_ANSWER = "자료에서 확인하기 어렵습니다. 보건복지상담센터 129에 문의해 주세요."
POLICY_FIELDS = (
    "serv_id", "serv_nm", "url", "source", "region", "org", "summary", "target_detail",
    "criteria", "benefit", "apply_guide", "contact", "reference_year", "retrieval", "score",
)


def make_rag_node(rag_service: Any, *, debug: bool = False):
    async def rag_node(state: CounselState, runtime: Runtime[TurnContext]) -> dict[str, Any]:
        ctx = runtime.context
        decision = state["decision"]
        assert decision is not None
        analysis = decision.analysis

        with search_trace(ctx.request_id, enabled=debug):
            if analysis.intent == "ctrl.repeat" and ctx.call_state and ctx.call_state.last_assistant_reply:
                record("retrieval", "skipped", reason="repeat_previous_answer")
                return {"db_hits": [], "allowed_source_ids": None}

            hits = []
            focus = KeywordFocus()
            age = applicant_age(analysis)
            failure = "no_evidence"
            if rag_service is not None and hasattr(rag_service, "search_welfare"):
                try:
                    record("context_resolution", "completed", outcome=state.get("context_resolution"))
                    query = analysis.standalone_query or analysis.cleaned_text
                    expansions: tuple[str, ...] = ()
                    try:
                        with search_stage("query_rewrite") as result:
                            query = rewrite(analysis)
                            result["changed"] = query != analysis.cleaned_text
                    except (TypeError, ValueError):
                        record("query_rewrite_fallback", "completed", source="standalone_query" if analysis.standalone_query else "cleaned_text")
                    try:
                        with search_stage("query_expansion") as result:
                            expansions = expand(analysis, query)
                            result["count"] = len(expansions)
                    except (TypeError, ValueError):
                        record("query_expansion_fallback", "completed", count=0)
                    focus = await run_in_threadpool(KeywordFocus.from_analysis, analysis)
                    query = focus.enrich(query)
                    limit = 12 if focus.groups or focus.excluded or (age and not analysis.slots.service_name) else 3
                    record_payload(
                        "retrieval_input", "prepared", canonical_query=query, expanded_queries=expansions,
                        keywords=focus.groups, phrases=focus.phrases,
                        slots=analysis.slots.model_dump(mode="json", exclude_none=True),
                    )
                    analysis.standalone_query = query
                    if decision.turn_trace is not None:
                        decision.turn_trace["query_expansion_count"] = len(expansions)
                    with search_stage("retrieval", route=decision.action, limit=limit) as result:
                        options = {"expansions": expansions} if isinstance(rag_service, WelfareService) else {}
                        hits = await run_in_threadpool(
                            rag_service.search_welfare,
                            focus.search_slots(analysis.slots),
                            query=query,
                            limit=limit,
                            **options,
                        )
                        result["hit_count"] = len(hits)
                        result["methods"] = sorted({hit.get("retrieval", "ilike") for hit in hits})
                except Exception as exc:
                    failure = "retrieval_failed"
                    hits = []
                    logger.warning(
                        "[RAG][retrieval][failed] 복지 근거 조회 실패 request_id=%s error=%s",
                        ctx.request_id, type(exc).__name__,
                    )
            else:
                record("retrieval", "skipped", reason="service_unavailable")

            with search_stage("select_final_evidence", limit=3) as result:
                eligible = [
                    hit for hit in hits
                    if hit.get("serv_id")
                    and (hit.get("retrieval") or (hit.get("score") or 0) >= 40)
                    and (hit.get("source") != "지자체" or analysis.slots.region_sigungu)
                ]
                program = analysis.slots.service_name
                exact = [hit for hit in eligible if program and hit.get("serv_nm") == program]
                # Retain an explicitly requested policy so its age limit can be explained.
                compatible = [hit for hit in eligible if not age_conflict(age, hit)]
                result["age_excluded"] = len(eligible) - len(compatible) if not exact else 0
                selected = (exact or focus.rank_evidence(compatible))[:3]
                result["keyword_count"] = len(focus.groups)
                result["candidate_count"] = len(hits)
                result["source_ids"] = [hit["serv_id"] for hit in selected]
                result["policies"] = [
                    {field: hit[field] for field in POLICY_FIELDS if field in hit}
                    for hit in selected
                ]

            if selected:
                return {
                    "db_hits": selected,
                    "allowed_source_ids": {hit["serv_id"] for hit in selected},
                }

            record("retrieval_outcome", "completed", reason=failure)
            return {
                "decision": decision.model_copy(update={
                    "route": "unknown", "exit_code": "E2",
                    "coexisting_local_hint": None, "proactive_resume_hint": None,
                }),
                "db_hits": [],
                "allowed_source_ids": set(),
                "raw_answer": NO_EVIDENCE_ANSWER,
                "retrieval_failure": failure,
            }

    return rag_node
