"""복지 발화 분석(2층 인텐트·감정·확장 슬롯·재질문) 및 라우팅 Pydantic 스키마.

- `app/policies/intent_policy.json`을 단일 기준(Single Source of Truth)으로 읽어 사용한다.
- 공공데이터포털 15090532(중앙부처)·15108347(지자체) OpenAPI 필터와 v2.0 프로필/용건 슬롯을 통합 지원한다.
- 구어체·별칭 정규화(`@PROGRAM`, 한글 수사 `@AGE`, `@BENEFIT`, `@HOUSEHOLD`, `@GRADE`, `@HOUSING`, `@UTILITY`)와
  프로필 유지/용건 초기화 수명 분리 병합(`merge_slots`)을 제공한다.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

POLICY_PATH = Path(__file__).resolve().parent.parent / "policies" / "intent_policy.json"


# 의도·슬롯·분기 정책 JSON 로드
def load_intent_policy(path: Path = POLICY_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


POLICY = load_intent_policy()
VALID_LIFE_CYCLES = tuple(POLICY["slot_catalog"]["life_cycle"])
VALID_AGE_BANDS = tuple(POLICY["slot_catalog"]["age_band"])
VALID_HOUSEHOLD_TYPES = tuple(POLICY["slot_catalog"]["household_type"])
VALID_INTEREST_THEMES = tuple(POLICY["slot_catalog"]["interest_theme"])
VALID_BENEFIT_STATUSES = tuple(POLICY["slot_catalog"]["benefit_status"])
VALID_HOUSING_TENURES = tuple(POLICY["slot_catalog"]["housing_tenure"])
VALID_LTC_GRADES = tuple(POLICY["slot_catalog"]["ltc_grade"])
VALID_DEMENTIA_DX = tuple(POLICY["slot_catalog"]["dementia_dx"])
VALID_UTILITY_TYPES = tuple(POLICY["slot_catalog"]["utility_type"])
VALID_CALLER_ROLES = tuple(POLICY["slot_catalog"]["caller_role"])

# 2층 인텐트 (정보 5종 + 제어 5종 + 안전·일상·범위밖 3종)
# TODO(Phase 2 - SMS): 문자 발송 API 연동 시 제어 인텐트에 "ctrl.sms" 추가
IntentType = Literal[
    "ask.explore",
    "ask.eligibility",
    "ask.amount",
    "ask.apply",
    "ask.contact",
    "ctrl.agent",
    "ctrl.correct",
    "ctrl.repeat",
    "ctrl.resume",
    "ctrl.end",
    "crisis_emergency",
    "chitchat",
    "out_of_scope",
]
INFO_INTENTS = frozenset({"ask.explore", "ask.eligibility", "ask.amount", "ask.apply", "ask.contact"})
NON_SEARCH_INTENTS = frozenset({"ctrl.agent", "ctrl.repeat", "ctrl.resume", "ctrl.end", "crisis_emergency", "chitchat", "out_of_scope"})

SentimentType = Literal["positive", "neutral", "frustrated", "angry"]
CrisisFlagType = Literal["none", "ambiguous_check", "clear_crisis"]
CrisisRuleType = Literal["r1", "r2", "r3"]
RouteAction = Literal[
    "proceed_rag_list",
    "proceed_rag_detail",
    "proceed_rag_apply",
    "proceed_rag_contact",
    "ask_followup",
    "safety_check",
    "escalate_human",
    "crisis_hotline",
    "direct_reply",
    "reject_out_of_scope",
]

# 대화 끝까지 유지되는 프로필 슬롯 vs 새 용건 전환 시 초기화되는 용건 슬롯
PROFILE_SCALAR_KEYS = (
    "region_sido",
    "region_sigungu",
    "age",
    "age_band",
    "life_cycle",
    "benefit_status",
    "housing_tenure",
    "ltc_grade",
    "dementia_dx",
    "caller_role",
)
PROFILE_LIST_KEYS = ("household_type",)
TOPIC_SCALAR_KEYS = ("service_name", "utility_type")
TOPIC_LIST_KEYS = ("interest_theme", "query_keywords")


# OpenAPI(중앙·지자체) 필터와 v2.0 대상자 프로필·용건 슬롯을 통합한 슬롯 구조
class WelfareSlots(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # 대상자 프로필 슬롯 (대화 끝까지 유지)
    region_sido: Optional[str] = Field(default=None, description="시/도 정규 명칭 (예: 서울특별시)")
    region_sigungu: Optional[str] = Field(default=None, description="시/군/구명 (예: 강남구, 성남시)")
    age: Optional[int] = Field(default=None, ge=0, le=120, description="발화에 명시된 나이(정수)")
    age_band: Optional[str] = Field(default=None, description="연령 구간 (<55, 55-59, 60-64, 65-69, 70+)")
    life_cycle: Optional[str] = Field(default=None, description="생애주기 7종 중 1개")
    household_type: list[str] = Field(default_factory=list, description="가구상황 목록")
    benefit_status: Optional[str] = Field(default=None, description="현재 수급 자격·계층 (생계, 의료 1종/2종, 차상위 등)")
    housing_tenure: Optional[str] = Field(default=None, description="주거 점유 형태 (자가, 전세, 월세, 공공임대)")
    ltc_grade: Optional[str] = Field(default=None, description="장기요양 등급 상태 (등급 있음, 없음, 신청 중)")
    dementia_dx: Optional[str] = Field(default=None, description="치매 진단 상태 (진단 받음, 검사 전)")
    caller_role: Optional[str] = Field(default=None, description="문의자 역할 (본인, 가족·대리인, 조력자)")

    # 용건 전용 슬롯 (새 복지 주제로 전환 시 초기화)
    service_name: Optional[str] = Field(default=None, description="정규화된 복지제도·제도군 명칭")
    interest_theme: list[str] = Field(default_factory=list, description="관심주제 목록")
    utility_type: Optional[str] = Field(default=None, description="감면 대상 요금 항목 (전기, 가스, 수도, 통신, TV, 교통)")
    query_keywords: list[str] = Field(default_factory=list, description="검색 핵심 키워드 1~4개")


# LLM 단일 패스(1회 호출)에서 강제하는 JSON 응답 스키마
class UnifiedLLMOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: IntentType
    sentiment: SentimentType
    crisis_flag: CrisisFlagType = Field(
        default="none",
        description="P4 문맥 위기 판정(none: 위기 없음·일상 관용구 / ambiguous_check: 애매 위기 1회 확인 / clear_crisis: 간접·은유적 위기 확정)",
    )
    crisis_rule: Optional[CrisisRuleType] = Field(
        default=None,
        description="문맥 위기 규칙(r1 자살·자해 / r2 학대·방임 / r3 생존위기, crisis_flag가 none이면 null)",
    )
    slots: WelfareSlots = Field(default_factory=WelfareSlots)
    needs_followup: bool = Field(description="검색 전 추가 질문이 필요한지 여부")
    missing_slots: list[str] = Field(default_factory=list, description="부족한 슬롯명 목록")
    followup_question: Optional[str] = Field(default=None, description="추가 질문이 필요할 때 건넬 짧은 1문장")

    @model_validator(mode="after")
    def normalize_and_validate(self) -> "UnifiedLLMOutput":
        # P4 문맥 위기 필드 일관성 정규화 (v2.1 5.3절)
        if self.intent == "crisis_emergency" and self.crisis_flag == "none":
            self.crisis_flag = "clear_crisis"
            self.crisis_rule = self.crisis_rule or "r1"
        if self.crisis_flag == "none":
            self.crisis_rule = None
        else:
            self.crisis_rule = self.crisis_rule or "r1"
            self.needs_followup = False
            self.missing_slots = []
            self.followup_question = None

        # 비검색·제어·단순 연락처 의도는 재질문을 강제 해제
        if self.intent in NON_SEARCH_INTENTS or self.intent in ("ask.contact", "ctrl.correct"):
            self.needs_followup = False
            self.missing_slots = []
            self.followup_question = None

        # 카탈로그 외 표기 변형 및 구어체 별칭을 표준 값으로 정규화
        if self.slots.region_sido:
            self.slots.region_sido = normalize_sido(self.slots.region_sido)
        if self.slots.age is not None:
            if not self.slots.life_cycle:
                self.slots.life_cycle = age_to_life_cycle(self.slots.age)
            if not self.slots.age_band:
                self.slots.age_band = age_to_age_band(self.slots.age)
        if self.slots.life_cycle and self.slots.life_cycle not in VALID_LIFE_CYCLES:
            self.slots.life_cycle = _normalize_life_cycle(self.slots.life_cycle)
        if self.slots.age_band and self.slots.age_band not in VALID_AGE_BANDS:
            self.slots.age_band = None
        if self.slots.service_name:
            self.slots.service_name = normalize_program_name(self.slots.service_name)
        if self.slots.benefit_status and self.slots.benefit_status not in VALID_BENEFIT_STATUSES:
            self.slots.benefit_status = _normalize_benefit_status(self.slots.benefit_status)
        if self.slots.housing_tenure and self.slots.housing_tenure not in VALID_HOUSING_TENURES:
            self.slots.housing_tenure = _normalize_housing_tenure(self.slots.housing_tenure)
        if self.slots.ltc_grade and self.slots.ltc_grade not in VALID_LTC_GRADES:
            self.slots.ltc_grade = _normalize_ltc_grade(self.slots.ltc_grade)
        if self.slots.dementia_dx and self.slots.dementia_dx not in VALID_DEMENTIA_DX:
            self.slots.dementia_dx = _normalize_dementia_dx(self.slots.dementia_dx)
        if self.slots.utility_type and self.slots.utility_type not in VALID_UTILITY_TYPES:
            self.slots.utility_type = _normalize_utility_type(self.slots.utility_type)
        if self.slots.caller_role and self.slots.caller_role not in VALID_CALLER_ROLES:
            self.slots.caller_role = None

        self.slots.household_type = list(
            dict.fromkeys(v for v in (_normalize_household(x) for x in self.slots.household_type) if v)
        )
        self.slots.interest_theme = list(
            dict.fromkeys(v for v in (_normalize_interest(x) for x in self.slots.interest_theme) if v)
        )
        return self


# 발화 분석 서비스(app/services/intent_service.py)가 반환하는 최종 분석 결과
class IntentAnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cleaned_text: str
    intent: IntentType
    sentiment: SentimentType
    crisis_flag: CrisisFlagType = "none"
    crisis_rule: Optional[CrisisRuleType] = None
    slots: WelfareSlots = Field(default_factory=WelfareSlots)
    needs_followup: bool = False
    missing_slots: list[str] = Field(default_factory=list)
    followup_question: Optional[str] = None
    topic_changed: bool = False
    pair_id: Optional[str] = None
    standalone_query: Optional[str] = None
    detected_services: list[str] = Field(default_factory=list)
    analysis_source: Literal["rule_fast", "safety_guard", "qwen_unified", "fast_classifier"] = "qwen_unified"
    latency_ms: float = 0.0


# 상담 파이프라인 분기 처리기(app/services/pipeline_router.py)가 반환하는 다음 행동 결정
class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: RouteAction
    should_call_agent: bool
    escalate_to_human: bool = False
    safety_status: Literal["safe", "safety_check", "tier1_lock"] = "safe"
    escalation_tier: Optional[Literal["tier1", "tier2", "tier3"]] = None
    escalation_rule: Optional[
        Literal["r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"]
    ] = None
    pii_notice: Optional[str] = None
    coexisting_local_hint: Optional[str] = None
    proactive_resume_hint: Optional[str] = None
    empathy_opening_hint: Optional[str] = None
    handoff_summary: Optional[str] = None
    direct_response: Optional[str] = None
    analysis: IntentAnalysisResult
    turn_trace: Optional[dict] = None


# 결정적 규칙 기반 슬롯 선추출용 정규화 사전 및 정규식
SIDO_MAP = {
    "서울": "서울특별시", "서울시": "서울특별시", "서울특별시": "서울특별시",
    "부산": "부산광역시", "부산시": "부산광역시", "부산광역시": "부산광역시",
    "대구": "대구광역시", "대구시": "대구광역시", "대구광역시": "대구광역시",
    "인천": "인천광역시", "인천시": "인천광역시", "인천광역시": "인천광역시",
    "광주": "광주광역시", "광주시": "광주광역시", "광주광역시": "광주광역시",
    "대전": "대전광역시", "대전시": "대전광역시", "대전광역시": "대전광역시",
    "울산": "울산광역시", "울산시": "울산광역시", "울산광역시": "울산광역시",
    "세종": "세종특별자치시", "세종시": "세종특별자치시", "세종특별자치시": "세종특별자치시",
    "경기": "경기도", "경기도": "경기도",
    "강원": "강원특별자치도", "강원도": "강원특별자치도", "강원특별자치도": "강원특별자치도",
    "충북": "충청북도", "충청북도": "충청북도",
    "충남": "충청남도", "충청남도": "충청남도",
    "전북": "전북특별자치도", "전라북도": "전북특별자치도", "전북특별자치도": "전북특별자치도",
    "전남": "전라남도", "전라남도": "전라남도",
    "경북": "경상북도", "경상북도": "경상북도",
    "경남": "경상남도", "경상남도": "경상남도",
    "제주": "제주특별자치도", "제주도": "제주특별자치도", "제주특별자치도": "제주특별자치도",
}

# 자주 쓰이는 구·동/지역 별칭 → 표준 시/도·시/군/구 매핑
REGION_ALIASES = {
    "분당": ("경기도", "성남시"),
    "일산": ("경기도", "고양시"),
    "판교": ("경기도", "성남시"),
    "동탄": ("경기도", "화성시"),
    "송도": ("인천광역시", "연수구"),
}

SIDO_RE = re.compile(
    r"(서울특별시|서울시|서울|부산광역시|부산시|부산|대구광역시|대구시|대구|"
    r"인천광역시|인천시|인천|광주광역시|광주시|광주|대전광역시|대전시|대전|"
    r"울산광역시|울산시|울산|세종특별자치시|세종시|세종|경기도|경기|"
    r"강원특별자치도|강원도|강원|충청북도|충북|충청남도|충남|"
    r"전북특별자치도|전라북도|전북|전라남도|전남|경상북도|경북|경상남도|경남|"
    r"제주특별자치도|제주도|제주)(?=\s|$|[.,!?]|[가-힣]*[시군구]|에|의|로|이요|이에요|예요|입니다|살|거주)"
)

SIGUNGU_RE = re.compile(
    r"(?<![가-힣])((?:중|동|서|남|북)구|[가-힣]{2,4}(?:구|군)|"
    r"(?:수원|용인|성남|고양|화성|부천|남양주|안산|평택|안양|시흥|파주|김포|의정부|광명|하남|군포|오산|이천|안성|구리|포천|의왕|양주|여주|과천|"
    r"창원|김해|진주|양산|거제|통영|사천|밀양|포항|구미|경산|경주|안동|김천|영주|상주|영천|"
    r"청주|충주|제천|천안|아산|서산|당진|공주|논산|보령|전주|익산|군산|정읍|남원|김제|"
    r"순천|여수|목포|광양|나주|춘천|원주|강릉|동해|속초|삼척|태백|서귀포)시?)"
)
SIGUNGU_STOPWORDS = {"가구", "인가구", "연구", "요구", "청구", "친구", "식구", "인구", "창구", "입구", "출구"}
AGE_RE = re.compile(r"(?:만\s*)?(\d{1,3})\s*(?:세|살)")

# 한글 수사 나이 파싱용 사전 (전 연령 고유어 + 한자어 나이 표현)
NATIVE_TENS = {
    "스물": 20, "스무": 20, "서른": 30, "마흔": 40, "쉰": 50,
    "예순": 60, "일흔": 70, "여든": 80, "아흔": 90,
}
NATIVE_ONES = {
    "하나": 1, "한": 1, "둘": 2, "두": 2, "셋": 3, "세": 3,
    "넷": 4, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9,
}
SINO_TENS = {
    "이십": 20, "삼십": 30, "사십": 40, "오십": 50,
    "육십": 60, "칠십": 70, "팔십": 80, "구십": 90,
}
SINO_ONES = {"일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "칠": 7, "팔": 8, "구": 9}
NATIVE_AGE_RE = re.compile(
    r"(스물|스무|서른|마흔|쉰|예순|일흔|여든|아흔)"
    r"(하나|한|둘|두|셋|세|넷|네|다섯|여섯|일곱|여덟|아홉)?"
    r"(?!\s*(?:만\s*원|억|원|%|퍼센트|개|명|번|회|년|개월|시간|분))"
    r"(?=\s|$|[.,!?]|살|세|이|야|인데|넘)"
)
SINO_MIXED_AGE_RE = re.compile(
    r"(이십|삼십|사십|오십|육십|칠십|팔십|구십)"
    r"(하나|한|둘|두|셋|세|넷|네|다섯|여섯|일곱|여덟|아홉|일|이|삼|사|오|육|칠|팔|구)?"
    r"(?=\s*(?:살|세|넘|노인|어르신))"
)

# 구어체·별칭 → 표준 복지제도군 명칭 매핑 (@PROGRAM)
PROGRAM_ALIASES = {
    "노령연금": "기초연금",
    "집맡기고받는연금": "주택연금",
    "주택담보노후연금보증": "주택연금",
    "실버론": "노후긴급자금",
    "노후긴급자금대부": "노후긴급자금",
    "문화누리": "통합문화이용권",
    "문화누리카드": "통합문화이용권",
    "치매약값": "치매치료관리비",
    "방문요양": "노인장기요양보험",
    "요양원": "노인장기요양보험",
    "장기요양보험": "노인장기요양보험",
    "장기요양": "노인장기요양보험",
    "틀니임플란트": "틀니·임플란트",
    "틀니": "틀니·임플란트",
    "임플란트": "틀니·임플란트",
    "요금감면": "요금감면",
    "전기세감면": "요금감면",
    "통신비감면": "요금감면",
    "가스비감면": "요금감면",
}

KNOWN_SERVICES = [
    "기초연금", "주택연금", "노후긴급자금", "통합문화이용권", "요금감면",
    "청년월세 특별지원", "청년월세지원", "청년도약계좌", "청년내일저축계좌",
    "생계급여", "의료급여", "주거급여", "교육급여", "기초생활수급",
    "부모급여", "아동수당", "첫만남이용권", "양육수당", "아이돌봄서비스",
    "노인맞춤돌봄서비스", "노인장기요양보험", "노인일자리", "치매치료관리비",
    "치매검사비", "틀니·임플란트", "무릎인공관절", "독감접종", "대상포진", "보청기",
    "장애인활동지원", "장애인연금", "장애수당",
    "긴급복지지원", "에너지바우처", "국민취업지원제도",
    "실업급여", "구직급여", "국민내일배움카드",
    "한부모가족지원", "산후조리비", "출산장려금", "출산지원금",
]


# 한 발화에 언급된 복지제도들을 등장 순서대로 모두 추출 (M5 다중 용건 대기열용)
def extract_all_services_rule(text: str) -> list[str]:
    service_focus = text.split("말고", 1)[1].strip() if "말고" in text else text
    compact = service_focus.replace(" ", "")
    candidates: list[tuple[int, int, str]] = []
    for alias, std_name in PROGRAM_ALIASES.items():
        pos = compact.find(alias)
        if pos != -1:
            candidates.append((pos, -len(alias), std_name))
    for svc in KNOWN_SERVICES:
        token = svc.replace(" ", "")
        pos = compact.find(token)
        if pos != -1:
            candidates.append((pos, -len(token), svc))
    candidates.sort(key=lambda item: (item[0], item[1]))
    found: list[str] = []
    for _, _, name in candidates:
        if name not in found:
            found.append(name)
    return found


# 동명이지역(경기도 광주시 vs 광주광역시, 강원/경남 고성군, 공통 구 이름) 구분용 정규식
GYEONGGI_GWANGJU_RE = re.compile(r"경기(?:도)?\s*광주(?:시)?")
GWANGJU_METRO_RE = re.compile(
    r"광주광역시|(?:전라(?:남도|도)|전남)\s*광주|광주(?:시)?\s*(?:동구|서구|남구|북구|광산구)"
)
BARE_GWANGJU_RE = re.compile(r"(?<![가-힣])광주(?:시)?(?=\s|$|[.,!?]|에|의|로|이요|이에요|예요|입니다|살|거주)")
BARE_GOSEONG_RE = re.compile(r"(?<![가-힣])고성(?:군)?(?=\s|$|[.,!?]|에|의|로|이요|이에요|예요|입니다|살|거주)")
AMBIGUOUS_GU_NAMES = frozenset({"중구", "동구", "서구", "남구", "북구"})


# 동명이지역(광주·고성·공통 구 이름)이 시/도 단서 없이 단독 언급되면 1회 확인 질문 반환
def detect_ambiguous_region(
    text: str,
    slots: WelfareSlots,
    *,
    prev_slots: Optional[WelfareSlots] = None,
) -> Optional[str]:
    if prev_slots is not None and prev_slots.region_sido:
        return None
    if BARE_GWANGJU_RE.search(text) and not GYEONGGI_GWANGJU_RE.search(text) and not GWANGJU_METRO_RE.search(text):
        return "광주광역시와 경기도 광주시 중 어느 쪽에 거주하고 계신가요?"
    if BARE_GOSEONG_RE.search(text) and not re.search(r"(?:강원|경남|경상남도)", text):
        return "강원특별자치도 고성군과 경상남도 고성군 중 어느 쪽에 거주하고 계신가요?"
    if not slots.region_sido and slots.region_sigungu in AMBIGUOUS_GU_NAMES:
        return f"말씀하신 {slots.region_sigungu}는 여러 광역시에 있습니다. 어느 시·도의 {slots.region_sigungu}인지 함께 알려주시겠어요?"
    return None
# 시/도 약칭을 표준 행정구역명으로 정규화
def normalize_sido(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    cleaned = raw.strip()
    return SIDO_MAP.get(cleaned, cleaned)


# 구어체·별칭 복지제도명을 표준 제도군 명칭으로 정규화 (@PROGRAM)
def normalize_program_name(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    compact = raw.replace(" ", "").strip()
    if compact in PROGRAM_ALIASES:
        return PROGRAM_ALIASES[compact]
    return raw.strip()


# 한글 수사 나이(고유어 '예순다섯'·'일흔둘'·'스물여덟', 한자어 '칠십넷'·'육십오세')를 정수로 변환
def parse_korean_age(text: str) -> Optional[int]:
    m_num = AGE_RE.search(text)
    if m_num:
        val = int(m_num.group(1))
        if 0 <= val <= 120:
            return val
    m_native = NATIVE_AGE_RE.search(text)
    if m_native:
        tens = NATIVE_TENS[m_native.group(1)]
        ones = NATIVE_ONES.get(m_native.group(2) or "", 0)
        return tens + ones
    m_sino = SINO_MIXED_AGE_RE.search(text)
    if m_sino:
        tens = SINO_TENS[m_sino.group(1)]
        ones_token = m_sino.group(2) or ""
        ones = NATIVE_ONES.get(ones_token, SINO_ONES.get(ones_token, 0))
        return tens + ones
    return None


# 정수 나이를 복지로 생애주기 6단계로 매핑
def age_to_life_cycle(age: int) -> str:
    if age <= 5:
        return "영유아"
    if age <= 12:
        return "아동"
    if age <= 18:
        return "청소년"
    if age <= 34:
        return "청년"
    if age <= 64:
        return "중장년"
    return "노년"


# 정수 나이를 v2.0 + 전 연령 호환 연령 구간으로 매핑 (<55, 55-59, 60-64, 65-69, 70+)
def age_to_age_band(age: int) -> str:
    if age < 55:
        return "<55"
    if age <= 59:
        return "55-59"
    if age <= 64:
        return "60-64"
    if age <= 69:
        return "65-69"
    return "70+"


def _normalize_life_cycle(raw: str) -> Optional[str]:
    r = raw.strip()
    if r in VALID_LIFE_CYCLES:
        return r
    for kw, val in [
        ("노인", "노년"), ("어르신", "노년"), ("시니어", "노년"), ("고령", "노년"),
        ("아기", "영유아"), ("신생아", "영유아"), ("유아", "영유아"),
        ("어린이", "아동"), ("초등", "아동"),
        ("중학", "청소년"), ("고등", "청소년"),
        ("임산부", "임신·출산"), ("임신", "임신·출산"), ("출산", "임신·출산"),
        ("중년", "중장년"), ("장년", "중장년"),
    ]:
        if kw in r:
            return val
    return None


def _normalize_household(raw: str) -> Optional[str]:
    r = raw.strip()
    if r in VALID_HOUSEHOLD_TYPES:
        return r
    for kw, val in [
        ("한부모", "한부모·조손"), ("조손", "한부모·조손"), ("미혼모", "한부모·조손"),
        ("다문화", "다문화·탈북민"), ("탈북", "다문화·탈북민"),
        ("부부", "부부가구"), ("영감이랑", "부부가구"), ("할멈이랑", "부부가구"), ("둘이", "부부가구"),
        ("자녀", "자녀동거"), ("아들이랑", "자녀동거"), ("딸이랑", "자녀동거"),
        ("독거", "1인가구"), ("혼자", "1인가구"), ("1인", "1인가구"),
        ("보훈", "보훈대상자"), ("유공자", "보훈대상자"),
        ("기초수급", "저소득"), ("차상위", "저소득"), ("저소득", "저소득"),
        ("장애", "장애인"), ("다자녀", "다자녀"),
    ]:
        if kw in r:
            return val
    return None


def _normalize_interest(raw: str) -> Optional[str]:
    r = raw.strip()
    if r in VALID_INTEREST_THEMES:
        return r
    for kw, val in [
        ("월세", "주거"), ("전세", "주거"), ("임대", "주거"), ("주거", "주거"),
        ("취업", "일자리"), ("구직", "일자리"), ("일자리", "일자리"),
        ("병원", "신체건강"), ("의료", "신체건강"), ("임플란트", "신체건강"), ("틀니", "신체건강"),
        ("우울", "정신건강"), ("심리", "정신건강"),
        ("보육", "보육·교육"), ("교육", "보육·교육"), ("어린이집", "보육·교육"), ("장학", "보육·교육"),
        ("생활", "생활지원"), ("생계", "생활지원"), ("에너지", "생활지원"), ("난방", "생활지원"), ("요금", "생활지원"),
        ("금융", "서민금융"), ("대출", "서민금융"), ("저축", "서민금융"), ("계좌", "서민금융"),
        ("돌봄", "돌봄·요양"), ("요양", "돌봄·요양"), ("간병", "돌봄·요양"),
        ("문화", "문화·여가"), ("여가", "문화·여가"),
        ("긴급", "안전·위기"), ("위기", "안전·위기"),
    ]:
        if kw in r:
            return val
    return None


def _normalize_benefit_status(raw: str) -> Optional[str]:
    r = raw.replace(" ", "").strip()
    if raw.strip() in VALID_BENEFIT_STATUSES:
        return raw.strip()
    for kw, val in [
        ("의료1종", "의료 1종"), ("의료급여1종", "의료 1종"), ("1종", "의료 1종"),
        ("의료2종", "의료 2종"), ("의료급여2종", "의료 2종"), ("2종", "의료 2종"),
        ("생계급여", "생계"), ("기초수급", "생계"), ("생계수급", "생계"),
        ("주거급여", "주거"), ("차상위", "차상위"),
        ("기초연금", "기초연금"), ("노령연금", "기초연금"), ("없음", "없음"),
    ]:
        if kw in r:
            return val
    return None


def _normalize_housing_tenure(raw: str) -> Optional[str]:
    r = raw.replace(" ", "").strip()
    if r in VALID_HOUSING_TENURES:
        return r
    for kw, val in [
        ("공공임대", "공공임대"), ("임대아파트", "공공임대"), ("영구임대", "공공임대"), ("국민임대", "공공임대"),
        ("내집", "자가"), ("자가", "자가"), ("전세", "전세"), ("월세", "월세"), ("세살", "월세"),
    ]:
        if kw in r:
            return val
    return None


def _normalize_ltc_grade(raw: str) -> Optional[str]:
    r = raw.replace(" ", "").strip()
    if raw.strip() in VALID_LTC_GRADES:
        return raw.strip()
    if any(k in r for k in ("신청중", "심사중")):
        return "신청 중"
    if any(k in r for k in ("등급받", "등급있", "1등급", "2등급", "3등급", "4등급", "5등급", "인지지원")):
        return "등급 있음"
    if any(k in r for k in ("등급없", "없음")):
        return "없음"
    return None


def _normalize_dementia_dx(raw: str) -> Optional[str]:
    r = raw.replace(" ", "").strip()
    if raw.strip() in VALID_DEMENTIA_DX:
        return raw.strip()
    if any(k in r for k in ("진단받", "확진", "진단됨")):
        return "진단 받음"
    if any(k in r for k in ("검사전", "아직검사")):
        return "검사 전"
    return None


def _normalize_utility_type(raw: str) -> Optional[str]:
    r = raw.replace(" ", "").strip()
    if r in VALID_UTILITY_TYPES:
        return r
    for kw, val in [
        ("전기", "전기"), ("가스", "가스"), ("수도", "수도"),
        ("휴대폰", "통신"), ("핸드폰", "통신"), ("통신", "통신"),
        ("TV", "TV"), ("티비", "TV"), ("수신료", "TV"),
        ("지하철", "교통"), ("기차", "교통"), ("교통", "교통"),
    ]:
        if kw in r or kw in raw.upper():
            return val
    return None


# 정규식·사전으로 정형·구어체 슬롯을 선추출 (정정 표현 '말고'가 있으면 새 대상 우선)
def extract_search_topic_keywords(text: str) -> list[str]:
    focus = text.partition("말고")[2] if "말고" in text else text
    return ["연금"] if "연금" in "".join(focus.split()) else []


def extract_slots_rule(text: str) -> WelfareSlots:
    data: dict = {
        "region_sido": None,
        "region_sigungu": None,
        "age": None,
        "age_band": None,
        "life_cycle": None,
        "household_type": [],
        "benefit_status": None,
        "housing_tenure": None,
        "ltc_grade": None,
        "dementia_dx": None,
        "caller_role": None,
        "service_name": None,
        "interest_theme": [],
        "utility_type": None,
        "query_keywords": extract_search_topic_keywords(text),
    }

    # 프로필 슬롯(지역·나이·가구 등)은 전체 문장에서 추출하고, 제도명만 'A 말고 B' 정정 시 B를 우선
    focus_text = text
    service_focus = text.split("말고", 1)[1].strip() if "말고" in text else text

    for alias, (sido, sgg) in REGION_ALIASES.items():
        if alias in focus_text:
            data["region_sido"] = sido
            data["region_sigungu"] = sgg
            break

    # 동명이지역 '광주' 구분: 경기도 광주시 vs 광주광역시(전남/전라도/5개 구 명시), 단독 '광주'는 미확정 유지
    if not data["region_sido"]:
        if GYEONGGI_GWANGJU_RE.search(focus_text):
            data["region_sido"] = "경기도"
            data["region_sigungu"] = "광주시"
        elif GWANGJU_METRO_RE.search(focus_text):
            data["region_sido"] = "광주광역시"
            m_gu = re.search(r"(동구|서구|남구|북구|광산구)", focus_text)
            if m_gu:
                data["region_sigungu"] = m_gu.group(1)
        elif not BARE_GWANGJU_RE.search(focus_text):
            m_sido = SIDO_RE.search(focus_text)
            if m_sido:
                data["region_sido"] = normalize_sido(m_sido.group(1))

    if not data["region_sigungu"]:
        for m_sgg in SIGUNGU_RE.finditer(focus_text):
            cand = m_sgg.group(1)
            if cand not in SIGUNGU_STOPWORDS and not cand.endswith(
                ("서울시", "부산시", "인천시", "대구시", "광주시", "대전시", "울산시", "세종시")
            ):
                if not cand.endswith(("구", "군", "시")):
                    cand = f"{cand}시"
                data["region_sigungu"] = cand
                break

    age_val = parse_korean_age(focus_text)
    if age_val is not None:
        data["age"] = age_val
        data["age_band"] = age_to_age_band(age_val)
        data["life_cycle"] = age_to_life_cycle(age_val)

    if not data["life_cycle"]:
        for kw, val in [
            ("임신", "임신·출산"), ("출산", "임신·출산"), ("아기 낳", "임신·출산"), ("산후", "임신·출산"),
            ("영유아", "영유아"), ("신생아", "영유아"), ("어린이집", "영유아"),
            ("아동", "아동"), ("초등학생", "아동"),
            ("청소년", "청소년"), ("고등학생", "청소년"), ("중학생", "청소년"),
            ("청년", "청년"), ("대학생", "청년"),
            ("중장년", "중장년"),
            ("노년", "노년"), ("노인", "노년"), ("어르신", "노년"), ("독거노인", "노년"), ("할머니", "노년"), ("할아버지", "노년"),
        ]:
            if kw in focus_text:
                data["life_cycle"] = val
                break

    # 부정 표현('혼자 안 살')은 1인가구로 오탐하지 않음
    no_alone = bool(re.search(r"혼자\s*안\s*살", focus_text))
    for kw, val in [
        ("한부모", "한부모·조손"), ("조손", "한부모·조손"), ("혼자 키우", "한부모·조손"),
        ("다자녀", "다자녀"), ("셋째", "다자녀"), ("아이 셋", "다자녀"), ("애가 셋", "다자녀"),
        ("장애인", "장애인"), ("장애가", "장애인"),
        ("다문화", "다문화·탈북민"), ("탈북", "다문화·탈북민"),
        ("보훈", "보훈대상자"), ("국가유공자", "보훈대상자"),
        ("부부", "부부가구"), ("영감이랑 둘이", "부부가구"), ("할멈이랑 둘이", "부부가구"),
        ("자녀와 함께", "자녀동거"), ("아들이랑 같이", "자녀동거"), ("딸이랑 같이", "자녀동거"),
        ("1인가구", "1인가구"), ("1인 가구", "1인가구"), ("독거", "1인가구"), ("혼자 살", "1인가구"), ("혼자 사", "1인가구"),
        ("저소득", "저소득"), ("기초수급", "저소득"), ("차상위", "저소득"), ("기초생활수급", "저소득"),
    ]:
        if val == "1인가구" and no_alone:
            continue
        if kw in focus_text and val not in data["household_type"]:
            data["household_type"].append(val)

    # 현재 수급 자격 (@BENEFIT) — '기초연금 받고 있어요' 등 보유 문맥 또는 명시 수급 계층만 추출
    compact_focus = focus_text.replace(" ", "")
    for kw, val in [
        ("의료1종", "의료 1종"), ("의료급여1종", "의료 1종"),
        ("의료2종", "의료 2종"), ("의료급여2종", "의료 2종"),
        ("차상위", "차상위"), ("기초수급", "생계"), ("생계수급", "생계"),
    ]:
        if kw in compact_focus:
            data["benefit_status"] = val
            break

    # 주거 점유 형태 (@HOUSING)
    for kw, val in [
        ("임대아파트", "공공임대"), ("공공임대", "공공임대"), ("영구임대", "공공임대"), ("국민임대", "공공임대"),
        ("내집", "자가"), ("자가", "자가"), ("전세", "전세"), ("월세", "월세"), ("세살아", "월세"), ("세사는데", "월세"),
    ]:
        if kw in compact_focus:
            data["housing_tenure"] = val
            break

    # 장기요양 등급·치매 진단 상태 (@GRADE)
    if any(k in compact_focus for k in ("등급신청중", "장기요양신청중")):
        data["ltc_grade"] = "신청 중"
    elif any(k in compact_focus for k in ("등급받았", "등급있", "장기요양1등급", "장기요양2등급", "장기요양3등급", "장기요양4등급", "장기요양5등급")):
        data["ltc_grade"] = "등급 있음"
    elif "등급없" in compact_focus:
        data["ltc_grade"] = "없음"

    if any(k in compact_focus for k in ("치매진단받", "치매확진")):
        data["dementia_dx"] = "진단 받음"
    elif any(k in compact_focus for k in ("아직검사전", "치매검사전")):
        data["dementia_dx"] = "검사 전"

    # 감면 대상 요금 항목 (@UTILITY)
    for kw, val in [
        ("전기세", "전기"), ("전기요금", "전기"),
        ("가스비", "가스"), ("도시가스", "가스"), ("가스요금", "가스"),
        ("수도세", "수도"), ("수도요금", "수도"),
        ("휴대폰", "통신"), ("핸드폰", "통신"), ("통신비", "통신"), ("통신요금", "통신"),
        ("수신료", "TV"), ("티비요금", "TV"),
        ("지하철", "교통"), ("기차", "교통"), ("교통비", "교통"),
    ]:
        if kw in compact_focus:
            data["utility_type"] = val
            break

    # 문의자 역할 (caller_role)
    if any(k in focus_text for k in ("복지사", "요양보호사", "이웃", "대신 전화")):
        data["caller_role"] = "조력자"
    elif any(k in focus_text for k in ("어머니", "아버지", "부모님", "할머니", "할아버지", "아내가", "남편이", "아이가")):
        data["caller_role"] = "가족·대리인"

    # 제도명 추출: 'A 말고 B' 정정 발화는 B에서, 다중 언급 시 등장 순서 첫 번째 제도를 주 용건으로 선택
    found_services = extract_all_services_rule(text)
    if found_services:
        data["service_name"] = found_services[0]

    return WelfareSlots.model_validate(data)


# 슬롯 계층 병합: 프로필 슬롯은 유지, topic_changed=True이면 이전 용건 슬롯(service_name/utility_type 등) 초기화
def merge_slots(
    *slot_layers: Optional[WelfareSlots], topic_changed: bool = False
) -> WelfareSlots:
    merged: dict = WelfareSlots().model_dump()
    layers = [layer for layer in slot_layers if layer is not None]
    for idx, layer in enumerate(layers):
        d = layer.model_dump()
        skip_topic = topic_changed and idx == 0 and len(layers) > 1
        for key in PROFILE_SCALAR_KEYS:
            if d.get(key) is not None:
                merged[key] = d[key]
        for key in PROFILE_LIST_KEYS:
            for item in d.get(key, []):
                if item and item not in merged[key]:
                    merged[key].append(item)
        if not skip_topic:
            for key in TOPIC_SCALAR_KEYS:
                if d.get(key) is not None:
                    merged[key] = d[key]
            for key in TOPIC_LIST_KEYS:
                for item in d.get(key, []):
                    if item and item not in merged[key]:
                        merged[key].append(item)
    return WelfareSlots.model_validate(merged)
