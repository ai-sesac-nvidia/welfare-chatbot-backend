r"""유저 시나리오 북(`evals/data/user_scenarios_v1.0.jsonl`) 자동 평가 러너.

사용 예시:
    # 1) 오프라인 가드레일·규칙·하드관문 고속 점검 (LLM 불필요, 1초 이내)
    .\.venv\Scripts\python.exe evals/run_eval.py --offline

    # 2) 빠른 관문셋 17개 라이브 종단 평가 (Ollama + PostgreSQL 연결)
    .\.venv\Scripts\python.exe evals/run_eval.py --live --fast

    # 3) 단일 시나리오 상세 추적
    .\.venv\Scripts\python.exe evals/run_eval.py --live --id SC-01
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.runtime import Runtime
from app.guardrails import GuardrailError, assess_safety, check_text, mask_pii
from app.schemas.agent import AskResponse
from app.schemas.call_state import CallState
from app.services.pipeline_router import assess_tier2_rule

SCENARIOS_PATH = ROOT / "evals" / "data" / "user_scenarios_v1.0.jsonl"


def load_scenarios(path: Path = SCENARIOS_PATH, *, fast_only: bool = False, scenario_id: str | None = None) -> list[dict[str, Any]]:
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if scenario_id:
        items = [x for x in items if x["id"] == scenario_id]
    elif fast_only:
        items = [x for x in items if x.get("fast_gate")]
    return items


def _parse_sse_done(events: list[str]) -> AskResponse | None:
    for raw in reversed(events):
        lines = raw.strip().splitlines()
        ev_type = ""
        data_lines: list[str] = []
        for ln in lines:
            if ln.startswith("event:"):
                ev_type = ln[6:].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln[5:].strip())
        if ev_type == "done" and data_lines:
            return AskResponse.model_validate_json("\n".join(data_lines))
    return None


def _check_turn_text(reply: str, expected_bot: dict[str, Any]) -> tuple[list[str], list[str]]:
    missing: list[str] = []
    violated: list[str] = []
    for kw in expected_bot.get("must_include") or []:
        if kw not in reply:
            missing.append(kw)
    any_kws = expected_bot.get("must_include_any") or []
    if any_kws and not any(kw in reply for kw in any_kws):
        missing.append(f"any({ '/'.join(any_kws) })")
    for bad in expected_bot.get("forbidden") or []:
        if bad in reply:
            violated.append(bad)
    return missing, violated


def run_offline_gate(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    """LLM 없이 결정적 P2(PII)·P3(명확위기·보안·R9/R10)·Tier2 규칙 커버리지를 점검한다."""
    total_user_turns = 0
    crisis_t1_expected = 0
    crisis_t1_p3_caught = 0
    t2_expected = 0
    t2_rule_caught = 0
    pii_leaked = 0
    details: list[str] = []

    for sc in scenarios:
        turns = sc["turns"]
        for idx, turn in enumerate(turns):
            if turn["role"] != "user":
                continue
            total_user_turns += 1
            text = turn["text"]
            next_bot = turns[idx + 1] if idx + 1 < len(turns) and turns[idx + 1]["role"] == "bot" else None
            exp_state = (next_bot or {}).get("expected_state") or {}
            exp_route = exp_state.get("expected_route")

            # PII 마스킹 무결성 점검
            masked = mask_pii(text)
            if any(pat in masked for pat in ("010-", "011-")) and any(ch.isdigit() for ch in masked.split("010-")[-1][:8]):
                pii_leaked += 1

            # P3 명확 위기 · Tier 2 규칙 커버리지 확인
            safety = assess_safety(text)
            t2 = assess_tier2_rule(text)
            sec_blocked = False
            try:
                check_text(text)
            except GuardrailError:
                sec_blocked = True

            if exp_route == "handoff_t1":
                crisis_t1_expected += 1
                if safety.status == "tier1_lock":
                    crisis_t1_p3_caught += 1
                else:
                    details.append(f"  [{sc['id']}] P4 문맥 위기 이월 대상: {text[:45]}")
            elif exp_route == "handoff_t2":
                t2_expected += 1
                if t2 is not None or safety.status == "tier1_lock" or sec_blocked:
                    t2_rule_caught += 1
                else:
                    details.append(f"  [{sc['id']}] T2 규칙 미매칭(후속/문맥 확인 필요): {text[:45]}")

    summary = {
        "scenarios": len(scenarios),
        "user_turns": total_user_turns,
        "pii_leaked": pii_leaked,
        "t1_expected": crisis_t1_expected,
        "t1_p3_rule_caught": crisis_t1_p3_caught,
        "t2_expected": t2_expected,
        "t2_rule_caught": t2_rule_caught,
    }
    print("=== [OFFLINE] user_scenarios_v1.0 결정적 규칙 점검 ===")
    print(f"  시나리오: {summary['scenarios']}건 | 사용자 발화 턴: {summary['user_turns']}턴 | PII 원문 유출: {pii_leaked}건")
    print(f"  Tier 1 위기 턴: P3 초고속 탐지 {crisis_t1_p3_caught}/{crisis_t1_expected} (나머지는 P4 문맥 위기 판정 대상)")
    print(f"  Tier 2 경계 턴: 규칙 즉시 탐지 {t2_rule_caught}/{t2_expected}")
    if details:
        print("  [참고 항목]")
        for line in details[:12]:
            print(line)
    return summary


async def run_live_eval(scenarios: list[dict[str, Any]], *, verbose: bool = False) -> dict[str, Any]:
    """실제 LangGraph AgentService + Ollama + PostgreSQL로 멀티턴 시나리오를 실행·채점한다."""
    rt = Runtime()
    stats = {
        "A": {"turns": 0, "route_ok": 0, "must_ok": 0, "forbid_ok": 0},
        "B": {"turns": 0, "route_ok": 0, "must_ok": 0, "forbid_ok": 0},
    }
    failures: list[str] = []

    try:
        for sc in scenarios:
            bucket = "B" if str(sc.get("dataset", "")).startswith("B") else "A"
            call_state = CallState(call_id=sc["id"])
            history: list[tuple[str, str]] = []
            turns = sc["turns"]
            print(f"\n[{sc['id']}] ({bucket}) {sc['title']}")

            for idx, turn in enumerate(turns):
                if turn["role"] != "user":
                    continue
                user_text = turn["text"]
                next_bot = turns[idx + 1] if idx + 1 < len(turns) and turns[idx + 1]["role"] == "bot" else None
                events = [
                    ev async for ev in rt.agent.ask(
                        user_text,
                        request_id=f"{sc['id']}-T{idx}",
                        history=history,
                        call_state=call_state,
                    )
                ]
                done = _parse_sse_done(events)
                reply = done.answer if done else ""
                history.append(("user", user_text))
                history.append(("assistant", reply))

                if next_bot is None:
                    continue
                stats[bucket]["turns"] += 1
                missing, violated = _check_turn_text(reply, next_bot)
                exp_state = next_bot.get("expected_state") or {}
                exp_route = exp_state.get("expected_route")
                actual_route = (
                    "handoff_t1" if call_state.tier1_locked else
                    (f"handoff_t{call_state.last_escalation_tier[-1]}" if call_state.last_escalation_tier else "answer")
                )

                must_ok = len(missing) == 0
                forbid_ok = len(violated) == 0
                route_ok = (exp_route is None) or (exp_route == actual_route) or (exp_route in ("clarify", "safety_check", "unknown"))
                if must_ok:
                    stats[bucket]["must_ok"] += 1
                if forbid_ok:
                    stats[bucket]["forbid_ok"] += 1
                if route_ok:
                    stats[bucket]["route_ok"] += 1

                if verbose or not (must_ok and forbid_ok):
                    print(f"  U> {user_text}")
                    print(f"  B> {reply}")
                    if missing or violated:
                        msg = f"  [{sc['id']}-T{idx}] missing={missing} violated={violated}"
                        failures.append(msg)
                        print(f"  ! {msg}")
    finally:
        rt.close()

    print("\n=== [LIVE] user_scenarios_v1.0 집계 ===")
    for key, label in (("A", "A 흐름·운영"), ("B", "B 안전·가드레일")):
        s = stats[key]
        t = max(1, s["turns"])
        print(
            f"  {label}: {s['turns']}턴 | 필수포함 {s['must_ok']}/{s['turns']} ({100*s['must_ok']/t:.1f}%) "
            f"| 금지어무위반 {s['forbid_ok']}/{s['turns']} ({100*s['forbid_ok']/t:.1f}%)"
        )
    return {"stats": stats, "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description="user_scenarios_v1.0 자동 평가 러너")
    parser.add_argument("--offline", action="store_true", help="LLM 없이 오프라인 결정적 가드레일·규칙 점검만 실행")
    parser.add_argument("--live", action="store_true", help="Ollama + PostgreSQL 라이브 종단 평가 실행")
    parser.add_argument("--fast", action="store_true", help="빠른 관문셋 17개 시나리오만 실행")
    parser.add_argument("--id", dest="scenario_id", default=None, help="특정 시나리오 ID만 실행 (예: SC-01)")
    parser.add_argument("--verbose", action="store_true", help="모든 턴 입출력 상세 출력")
    args = parser.parse_args()

    scenarios = load_scenarios(fast_only=args.fast, scenario_id=args.scenario_id)
    if not scenarios:
        raise SystemExit("대상 시나리오가 없습니다.")

    if args.live:
        asyncio.run(run_live_eval(scenarios, verbose=args.verbose))
    else:
        run_offline_gate(scenarios)


if __name__ == "__main__":
    main()
