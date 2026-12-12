from starlette.concurrency import run_in_threadpool

from app.rag.debug import record
from app.schemas.intent import IntentAnalysisResult


async def search_welfare(
    service, analysis: IntentAnalysisResult, *, query: str | None = None, expansions: tuple[str, ...] = (),
) -> list[dict]:
    if service is None:
        record("tool_skipped", tool="search_welfare", reason="service_unavailable")
        return []

    query = query or analysis.standalone_query or analysis.cleaned_text
    record("tool_call", tool="search_welfare", query=query, expansions=expansions,
           slots=analysis.slots.model_dump(mode="json"), limit=3)
    hits = await run_in_threadpool(
        service.search_welfare,
        analysis.slots,
        query=query,
        limit=3,
        **({"expansions": expansions} if expansions else {}),
    )
    selected = [
        hit for hit in hits
        if hit.get("serv_id") and (hit.get("retrieval") or hit.get("score", 0) >= 40)
        and (hit.get("source") != "지자체" or analysis.slots.region_sigungu)
    ]
    record("tool_result", tool="search_welfare", candidates=hits, selected=selected)
    return selected
