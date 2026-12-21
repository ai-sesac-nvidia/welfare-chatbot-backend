"""Conservative age exclusions for policy discovery, not an eligibility decision."""

import re

from app.schemas.intent import BIRTH_YEAR_RE, IntentAnalysisResult, birth_year_age

AgeRange = tuple[int, int]
BANDS = {"<55": (0, 54), "55-59": (55, 59), "60-64": (60, 64), "65-69": (65, 69), "70+": (70, 120)}
# Require an age unit. Amounts, application dates and housing sizes are not ages.
RANGE = re.compile(
    r"(?<!\d)(?:만\s*)?(\d{1,3})\s*(?:세|살)?\s*(?:[~∼～–—-]|부터|이상\s*[,·]?)\s*"
    r"(?:만\s*)?(\d{1,3})\s*(?:세|살)\s*(미만|이하|까지)?"
)
BOUND = re.compile(r"(?<!\d)(?:만\s*)?(\d{1,3})\s*(?:세|살)\s*(이상|초과|이하|미만)")
SUBJECT = re.compile(r"자녀|배우자|부모|부양|가족|보호자|가구원|피부양|우대|특례|예외|제외|다만|또는|병역|군복무")
PREFIX = re.compile(r"^(?:(?:지원|신청)?대상(?:자)?|신청자|대상연령|연령|나이|공통요건|연령요건)?$")


def applicant_age(analysis: IntentAnalysisResult) -> AgeRange | None:
    text = analysis.cleaned_text
    if BIRTH_YEAR_RE.search(text):
        age = birth_year_age(text)
        return (age.before_birthday, age.after_birthday) if age else None
    if analysis.slots.age is not None:
        return analysis.slots.age, analysis.slots.age
    return BANDS.get(analysis.slots.age_band or "")


def policy_age(hit: dict) -> AgeRange | None:
    # Only accept an unambiguous applicant condition, not an age mentioned in a benefit example.
    for field in ("target_detail", "criteria"):
        text = hit.get(field) or ""
        if not text:
            continue
        # A footnote may set a separate income test (e.g. "※ 30세 이상 ...").
        # Keep notices before the first age and do not discard explicit age exceptions.
        first = re.search(r"\d\s*(?:세|살)", text)
        if first:
            boundary = text.find("※", first.end())
            if boundary >= 0:
                if re.search(r"연령|나이|예외|특례|병역|군\s*복무|연장|추가\s*대상", text[boundary:]):
                    return None
                text = text[:boundary]
        matches = list(RANGE.finditer(text))
        if not matches:
            matches = list(BOUND.finditer(text))
        if not matches:
            continue
        if len(matches) != 1 or SUBJECT.search(text):
            return None
        match = matches[0]
        if re.search(r"\d\s*(?:세|살)", text[:match.start()] + text[match.end():]):
            return None
        prefix = re.split(r"[\r\n]", text[:match.start()])[-1]
        if not PREFIX.fullmatch(re.sub(r"[^가-힣]", "", prefix)):
            return None
        n = int(match[1])
        if match.re is RANGE:
            lo, hi = n, int(match[2]) - (match[3] == "미만")
        else:
            lo, hi = {"이상": (n, 120), "초과": (n + 1, 120),
                      "이하": (0, n), "미만": (0, n - 1)}[match[2]]
        return (lo, hi) if 0 <= lo <= hi <= 120 else None
    return None


def age_conflict(age: AgeRange | None, hit: dict) -> bool:
    if age is None:
        return False
    limits = policy_age(hit)
    return limits is not None and (age[1] < limits[0] or age[0] > limits[1])
