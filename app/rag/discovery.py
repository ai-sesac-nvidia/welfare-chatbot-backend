"""Look up named services before asking the caller to identify one."""

import logging
import re
from typing import Any

from starlette.concurrency import run_in_threadpool

from app.rag.age_filter import age_conflict, applicant_age
from app.rag.debug import record_payload, search_stage
from app.schemas.call_state import ServiceChoices
from app.schemas.intent import IntentAnalysisResult
from app.rag.keywords import GENERIC, KeywordFocus

logger = logging.getLogger("uvicorn.error")
SENIOR_TERMS = ("노년", "노인", "어르신", "고령")
ORDINALS = {"1번": 0, "첫번째": 0, "일번": 0, "2번": 1, "두번째": 1, "3번": 2, "세번째": 2, "삼번": 2}


# Keep official names in the session and use short labels only when unambiguous.
def spoken_labels(names: list[str] | tuple[str, ...]) -> list[str]:
    labels = []
    for name in names:
        compact = "".join(name.split())
        if "무릎" in compact and "수술" in compact:
            label = "무릎 수술"
        elif "개안수술" in compact or "눈수술" in compact:
            label = "눈 수술"
        else:
            label = re.sub(r"\s+지원\s*사업$", " 지원", name)
        labels.append(label)
    return labels if len(set(labels)) == len(labels) else list(names)


def call_question(names: tuple[str, ...]) -> str:
    labels = spoken_labels(names)
    if len(labels) == 1:
        return f"{labels[0]}에 대해 문의하신 게 맞나요?"
    if len(labels) == 2:
        return f"{labels[0]} 쪽인가요, 아니면 {labels[1]} 쪽인가요?"
    return f"{', '.join(labels)} 중 어느 쪽인지 말씀해 주시겠어요?"


def choice_name(text: str, choices: ServiceChoices, *, call_mode: bool = False) -> str | None:
    reply = re.sub(r"\s+", "", text).rstrip(".!?")
    term = re.sub(r"(?:이요|요|입니다|으로)$", "", reply)
    if call_mode:
        spoken = re.sub(r"^(?:아,|저는|그,)", "", reply)
        spoken = re.sub(r"(?:쪽|거|것)?(?:이요|이에요|예요|요|입니다|이죠|이야|으로|이맞아요)$", "", spoken)
        if len(choices.names) == 1 and spoken in {"네", "예", "맞아", "맞습니다", "네맞아", "네맞습니다", "그거맞아", "네그거"}:
            return choices.names[0]
        if spoken in {"첫", "처음", "앞에", "먼저", "하나"}:
            return choices.names[0]
        if spoken in {"뒤에", "나중", "두번", "둘"} and len(choices.names) == 2:
            return choices.names[1]
        if spoken and spoken not in GENERIC:
            labels = spoken_labels(choices.names)
            matches = [name for name, label in zip(choices.names, labels)
                       if spoken == label.replace(" ", "") or
                       (spoken in {"눈", "무릎"} and label.startswith(spoken + " "))]
            if len(matches) == 1:
                return matches[0]
        term = spoken
    if term in ORDINALS:
        pos = ORDINALS[term]
        return choices.names[pos] if pos < len(choices.names) else None
    if len(choices.names) == 1 and reply in {"네", "예", "맞아요", "맞습니다"}:
        return choices.names[0]
    if len(term) < 2 or term in GENERIC or term.isdigit():
        return None
    matches = [name for name in choices.names if term in "".join(name.split())]
    return matches[0] if len(matches) == 1 else None


async def find_services(service: Any, analysis: IntentAnalysisResult) -> tuple[tuple[str, ...], KeywordFocus]:
    slots = analysis.slots
    focus = KeywordFocus()
    if (service is None or analysis.intent not in {"ask.amount", "ask.eligibility"}
            or slots.service_name or analysis.missing_slots != ["service_name"]):
        return (), focus
    try:
        focus = await run_in_threadpool(KeywordFocus.from_analysis, analysis)
        if not focus.groups:
            return (), focus
        age = applicant_age(analysis)
        senior = age[0] >= 65 if age else slots.life_cycle == "노년"
        query = focus.enrich(analysis.standalone_query or analysis.cleaned_text)
        if senior:
            query += " 노인 어르신"
        record_payload("discovery_query", "prepared", keywords=focus.groups, phrases=focus.phrases, query=query)
        with search_stage("service_discovery", limit=12) as result:
            hits = await run_in_threadpool(service.search_welfare, focus.search_slots(slots), query=query, limit=12)
            result["hit_count"] = len(hits)
            result["keyword_count"] = len(focus.groups)
            result["age_excluded"] = 0
            ranked = {}
            for hit in hits:
                name = (hit.get("serv_nm") or "").strip()
                if not name or not hit.get("serv_id") or len(name) > 100:
                    continue
                if age_conflict(age, hit):
                    result["age_excluded"] += 1
                    continue
                if senior and any(word in name for word in ("미숙아", "신생아", "영유아", "선천성이상아")):
                    continue
                if hit.get("source") == "지자체" and not slots.region_sigungu:
                    continue
                if not hit.get("retrieval") and (hit.get("score") or 0) < 40:
                    continue
                score = focus.score(hit)
                if not score or (not score.title and score.details < len(focus.groups)):
                    continue
                target = name + " " + (hit.get("target_detail") or "")
                relevant = senior and any(term in target for term in SENIOR_TERMS)
                ranked[name] = (score.title, score.phrase, relevant, score.details)
            names = sorted(ranked, key=ranked.get, reverse=True)
            if names:
                best = ranked[names[0]]
                if best[0] == len(focus.groups):
                    names = [name for name in names if ranked[name][:2] == best[:2]]
                elif best[0]:
                    names = [name for name in names if ranked[name][0]]
                if best[2]:
                    names = [name for name in names if ranked[name][2]]
            result["candidate_count"] = min(len(names), 3)
            return tuple(names[:3]), focus
    except Exception as exc:
        logger.warning("Service discovery failed: %s", type(exc).__name__)
        return (), KeywordFocus()
