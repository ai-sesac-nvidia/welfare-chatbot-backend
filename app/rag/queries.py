import re

from app.guardrails import normalize_and_mask
from app.schemas.intent import PROGRAM_ALIASES, IntentAnalysisResult, extract_all_services_rule
from app.services.intent_service import build_standalone_query


CONTEXT_REFERENCE = re.compile(
    r"(?:그거|그것|그\s*(?:제도|지원|사업)|(?:아까|방금|앞서)\s*(?:말한|말씀|얘기|안내))"
)
ELLIPTICAL_FOLLOWUP = re.compile(
    r"(?:신청(?:\s*(?:방법|장소))?|접수처|신청처|자격|지원\s*금액|문의처)(?:은|는|이|가|을|를)?\s*"
    r"(?:어디(?:서|에)?|어떻게|얼마)?\s*"
    r"(?:해(?:요)?|하나요|하죠|예요|인가요|인지|알려\s*주(?:세요|실래요)|알려\s*줘)?[.!?]*"
)
APPLICATION_LOCATION = re.compile(r"(?:어디(?:서|에)?|신청처|접수처|신청\s*장소)")
EXPANSION_PURPOSES = {
    "ask.apply": ("접수처 구비서류", "온라인 신청"),
    "ask.contact": ("담당 기관 대표번호", "상담 문의처"),
    "ask.eligibility": ("선정기준 지원대상", "신청 자격"),
    "ask.amount": ("급여액 지원 한도", "지급액 본인부담"),
    "ask.explore": ("복지서비스 안내", "지원사업 개요"),
    "ctrl.correct": ("지원대상 선정기준", "제도 안내"),
}


def refers_to_context(text: str) -> bool:
    return bool(CONTEXT_REFERENCE.search(text) or ELLIPTICAL_FOLLOWUP.fullmatch(text.strip()))


def recent_programs(history: list[tuple[str, str]]) -> list[str]:
    for role, message in reversed(history[-8:]):
        if role == "user" and (programs := extract_all_services_rule(normalize_and_mask(message))):
            return programs
    return []


def rewrite(analysis: IntentAnalysisResult) -> str:
    purpose = None
    if analysis.intent == "ask.apply" and APPLICATION_LOCATION.search(analysis.cleaned_text):
        purpose = "신청처"
    return (
        build_standalone_query(analysis.cleaned_text, analysis.intent, analysis.slots, purpose=purpose)
        or analysis.standalone_query
        or analysis.cleaned_text
    )


def expand(analysis: IntentAnalysisResult, query: str) -> tuple[str, ...]:
    program = analysis.slots.service_name
    purposes = EXPANSION_PURPOSES.get(analysis.intent)
    if not program or not purposes:
        return ()

    aliases = [alias for alias, canonical in PROGRAM_ALIASES.items() if canonical == program and alias != program]
    alias = max(aliases, key=len, default=program)
    at_which_office = analysis.intent == "ask.apply" and APPLICATION_LOCATION.search(analysis.cleaned_text)
    first, second = ("접수처", "온라인 신청") if at_which_office else purposes
    proposals = (
        build_standalone_query(
            analysis.cleaned_text, analysis.intent, analysis.slots.model_copy(update={"service_name": alias}),
            purpose=first,
        ),
        build_standalone_query(analysis.cleaned_text, analysis.intent, analysis.slots, purpose=second),
    )
    seen = {"".join(query.casefold().split())}
    variants = []
    for proposal in proposals:
        if not proposal:
            continue
        variant = " ".join(proposal.split())
        key = "".join(variant.casefold().split())
        if key not in seen:
            seen.add(key)
            variants.append(variant)
    return tuple(variants)
