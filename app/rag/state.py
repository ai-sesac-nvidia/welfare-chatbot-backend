from typing import Any, TypedDict

from app.schemas.call_state import CallState
from app.schemas.intent import RouteDecision, WelfareSlots


class TurnState(TypedDict, total=False):
    question: str
    request_id: str
    history: list[tuple[str, str]]
    prev_slots: WelfareSlots | None
    call_state: CallState
    prepared: tuple[str, bool, str | None, dict, RouteDecision | None]
    decision: RouteDecision
    evidence: list[dict[str, Any]]
    draft: str
    attempts: int
    warnings: list[str]
    answer: str
    route: str
    exit_code: str | None
    citations_match: bool
