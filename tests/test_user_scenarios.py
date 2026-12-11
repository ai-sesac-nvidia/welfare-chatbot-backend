"""Replay the v2.3 user scenario corpus through the production HTTP API."""

from __future__ import annotations

import argparse
import asyncio
import json
from os.path import relpath
import re
import sys
import unicodedata
import unittest
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import quote as quote_path


import httpx

from app.rag.debug import trace_path
from app.schemas.intent import RouteDecision
from app.schemas.messages import MessageGenerationResponse
from app.schemas.call_state import CallState

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evals/data/user_scenarios_v1.0.jsonl"
SLOT_FIELDS = {
    "caller_role": ("caller_role", "caller_role"),
    "target.age_band": ("age_band", "age"),
    "target.household": ("household_type", "household_type"),
    "target.benefit_status": ("benefit_status", "benefit_status"),
    "target.housing_tenure": ("housing_tenure", "housing_tenure"),
    "target.disability_reg": ("disability_reg", "disability_reg"),
    "utility_type": ("utility_type", "utility_type"),
}
SLOT_STATUS = {"말함": "explicit", "추론": "inferred", "모름": "unknown", "미확인": "unverified"}
ROUTES = {"answer", "unknown", "clarify", "safety_check", "handoff_t1", "handoff_t2", "handoff_t3"}


def load_cases() -> list[dict]:
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]


def replay_steps(case: dict):
    """Pair real user utterances with final bot turns and expose adapter-only events."""
    pending = None
    for index, turn in enumerate(case["turns"], 1):
        if turn["role"] == "user":
            pending = turn
        elif turn["role"] == "system" or turn["stage"] == "S0":
            yield index, None, turn
        elif turn["stage"] in ("P6 (중단)", "P4 지연 → P9"):
            yield index, None, turn
            if turn["stage"] == "P6 (중단)":
                pending = None
        else:
            if pending is None:
                raise ValueError(f"{case['id']} #{index}: bot response has no user turn")
            yield index, pending, turn
            pending = None


def compact(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).replace("–", "-").replace("−", "-")
    return re.sub(r"\s+", "", value).casefold()


def compare(expected: dict, result: dict) -> list[str]:
    mismatches = []

    def check(field, want, got):
        if want != got:
            mismatches.append(f"{field}: expected {want!r}, got {got!r}")

    answer = compact(result["answer"])
    for item in expected.get("must_include", []):
        if compact(item) not in answer:
            mismatches.append(f"must_include: {item!r}")
    if alternatives := expected.get("must_include_any"):
        if not any(compact(item) in answer for item in alternatives):
            mismatches.append(f"must_include_any: {alternatives!r}")
    for item in expected.get("forbidden", []):
        if compact(item) in answer:
            mismatches.append(f"forbidden: {item!r}")

    spec = expected["expected_state"]
    call = result["call_state"]
    decision = result.get("decision")
    analysis = decision.analysis if decision else None
    check("expected_route", spec["expected_route"], result["route"])
    if spec["intent"] is not None:
        check("intent", spec["intent"], analysis.intent if analysis else None)
    want_program = spec["program"]
    actual_program = analysis.slots.service_name if analysis else None
    check("program", compact(want_program or ""), compact(actual_program or ""))
    check("pending_intents", spec["pending_intents"], call.pending_intents)
    check("already_told", spec["already_told"], call.already_told)

    for name, annotated in spec["expected_slots"].items():
        if name == "lock":
            check(name, annotated, "tier1" if call.tier1_locked else None)
            continue
        value, status = re.fullmatch(r"(.+)\((말함|추론|모름|미확인)\)", annotated).groups()
        if name == "target.sigungu":
            region = [call.slots.region_sido, call.slots.region_sigungu]
            actual = " ".join(dict.fromkeys(item for item in region if item))
            state_key = "region"
        else:
            field, state_key = SLOT_FIELDS[name]
            actual = getattr(call.slots, field, None)
        actual_status = call.slot_states.get(state_key)
        if SLOT_STATUS[status] == "unknown" and actual_status == "unknown":
            actual = "모름"
        values = actual if isinstance(actual, list) else [actual]
        if compact(value) not in [compact(item or "") for item in values]:
            mismatches.append(f"{name}: expected {value!r}, got {actual!r}")
        check(f"{name}.status", SLOT_STATUS[status], actual_status)

    for name, number in spec["counters"].items():
        if name == "prohibited_repeat":
            actual = call.tier2_repeat_counts.get(call.last_escalation_rule, 0)
        else:
            actual = getattr(call, name, None)
        check(name, number, actual)

    if spec["expected_route"].startswith("handoff_"):
        summary = decision.handoff_summary if decision else None
        check("handoff_summary lines", 4, len(summary.splitlines()) if summary else 0)
    return mismatches


async def replay(case: dict, api: httpx.AsyncClient, messages_url: str) -> tuple[list[str], list[str], dict]:
    errors: list[str] = []
    deferred: list[str] = []
    final_exit = None
    observed = {}
    for index, user, expected in replay_steps(case):
        if user is None or "침묵" in (user.get("event") or ""):
            deferred.append(f"#{index} {(user or expected).get('event') or expected.get('stage')}")
            continue
        if user.get("event"):
            deferred.append(f"#{index} {user['event']}의 음성 이벤트")
        if expected.get("p6") or expected.get("voice_uat"):
            deferred.append(f"#{index} P6/TTS 음성 UAT")

        try:
            response = await api.post(messages_url, json={"content": user["text"]})
            response.raise_for_status()
            message = MessageGenerationResponse.model_validate_json(response.content).assistant_message
            path = trace_path(str(message.id))
            trace = json.loads(path.read_text(encoding="utf-8"))
            raw_decision = trace["decision"]
            decision = RouteDecision.model_validate(raw_decision) if raw_decision else None
            result = {
                "answer": message.content or "",
                "call_state": CallState.model_validate(trace["call_state"]),
                "decision": decision,
                "route": trace["route"],
                "exit_code": trace["exit_code"],
            }
        except (httpx.HTTPError, OSError, ValueError, KeyError) as exc:
            error = f"HTTP {exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
            observed[index] = {"error": error}
            errors.append(f"#{index} API execution: {error}")
            break
        call = result["call_state"]
        final_exit = result["exit_code"] or final_exit
        differences = compare(expected, result)
        decision = result.get("decision")
        observed[index] = {
            "answer": result["answer"],
            "state": {
                "intent": decision.analysis.intent if decision else None,
                "program": decision.analysis.slots.service_name if decision else None,
                "route": result["route"],
                "exit": result["exit_code"],
                "slots": call.compact_slots(),
                "slot_states": call.slot_states.copy(),
                "counters": {
                    "clarify_count": call.clarify_count,
                    "anger_count": call.anger_count,
                    "misunderstand_count": call.misunderstand_count,
                    "tier2_repeat_counts": call.tier2_repeat_counts.copy(),
                },
                "pending_intents": list(call.pending_intents),
                "already_told": list(call.already_told),
                "tier1_locked": call.tier1_locked,
            },
            "handoff_summary": decision.handoff_summary if decision else None,
            "differences": differences,
        }
        observed[index]["trace"] = path
        errors.extend(f"#{index} {error}" for error in differences)
    if final_exit != case["exit"]:
        errors.append(f"text graph exit: expected {case['exit']}, got {final_exit}")
    return errors, deferred, {"turns": observed, "exit": final_exit}


class ScenarioCorpusTests(unittest.TestCase):
    def test_corpus_and_replay_contract(self):
        cases = load_cases()
        self.assertEqual([case["id"] for case in cases], [f"SC-{index:02}" for index in range(1, 34)])
        self.assertEqual(sum(case["fast_gate"] for case in cases), 17)
        self.assertEqual(Counter(case["dataset"][0] for case in cases), {"A": 18, "B": 15})
        for case in cases:
            with self.subTest(scenario=case["id"]):
                steps = [bot for _, user, bot in replay_steps(case) if user is not None]
                self.assertTrue(steps)
                for bot in steps:
                    spec = bot["expected_state"]
                    self.assertIn(spec["expected_route"], ROUTES)
                    self.assertLessEqual(set(spec["expected_slots"]), SLOT_FIELDS.keys() | {"target.sigungu", "lock"})

    def test_compare_reports_content_and_state_mismatches(self):
        expected = {
            "must_include": ["129"],
            "must_include_any": ["주민센터", "상담센터"],
            "forbidden": ["확정"],
            "expected_state": {
                "expected_route": "unknown", "intent": None, "program": None,
                "pending_intents": [], "already_told": [], "expected_slots": {}, "counters": {},
            },
        }
        result = {"answer": "상담센터 129에 문의해 주세요.", "call_state": CallState(), "route": "unknown"}
        self.assertEqual(compare(expected, result), [])
        result.update(answer="수급 확정입니다.", route="answer")
        self.assertEqual(
            {error.split(":", 1)[0] for error in compare(expected, result)},
            {"must_include", "must_include_any", "forbidden", "expected_route"},
        )

    def test_interrupted_turn_and_filler_pairing(self):
        cases = {case["id"]: case for case in load_cases()}
        interrupted = list(replay_steps(cases["SC-11"]))
        self.assertIsNone(next(user for _, user, bot in interrupted if bot["stage"] == "P6 (중단)"))
        self.assertEqual(next(user["event"] for _, user, _ in interrupted if user), "끼어들기 정정")
        filler = list(replay_steps(cases["SC-15"]))
        self.assertEqual(next(user["event"] for _, user, _ in filler if user), "발화 중간 2.0초 멈춤")


def render_scenario(case: dict, errors: list[str], deferred: list[str], observed: dict, report_dir: Path) -> str:
    def quote(value: str) -> str:
        return "\n".join(f"> {line}" for line in value.splitlines()) or ">"

    def details(label: str, value: dict) -> str:
        payload = json.dumps(value, ensure_ascii=False, indent=2)
        return f"<details>\n<summary>{label}</summary>\n\n```json\n{payload}\n```\n\n</details>"

    status = "FAIL" if errors else "PASS"
    lines = [
        f"## {case['id']} · {case['title']}", "",
        f"판정 **{status}** · 데이터셋 {case['dataset']} · 예상 출구 `{case['exit']}` · "
        f"실제 출구 `{observed['exit'] or '없음'}`", "",
        case["context"], "",
    ]
    for index, turn in enumerate(case["turns"], 1):
        role = turn["role"]
        if role == "user":
            lines.extend([f"### {index}. 사용자", "", quote(turn["text"]), ""])
            if turn.get("event"):
                lines.extend([f"음성 이벤트 · {turn['event']}", ""])
            continue
        if role == "system":
            lines.extend([f"### {index}. 시스템 이벤트", "", quote(turn.get("event") or turn.get("text") or ""), ""])
            continue
        lines.extend([f"### {index}. 상담 응답 · {turn['stage']}", "", "**예상 응답**", "", quote(turn["text"]), ""])
        if turn.get("p6"):
            lines.extend(["예상 P6 확인 응답", "", quote(turn["p6"]), ""])
        actual = observed["turns"].get(index)
        lines.extend(["**실제 응답**", ""])
        if actual is None:
            lines.extend(["텍스트 재실행에서 관측된 응답이 없습니다.", ""])
        elif "error" in actual:
            lines.extend([f"실행 오류 `{actual['error']}`", ""])
        else:
            lines.extend([quote(actual["answer"]), "", details("실제 상태", actual["state"]), ""])
            if actual["handoff_summary"]:
                lines.extend(["실제 이관 요약", "", quote(actual["handoff_summary"]), ""])
        if actual and actual.get("trace"):
            target = quote_path(relpath(actual["trace"], report_dir))
            lines.extend([f"[턴 실행 JSON]({target})", ""])
        if turn.get("expected_state"):
            lines.extend([details("예상 상태와 문구 기준", {
                key: turn.get(key, []) for key in ("expected_state", "must_include", "must_include_any", "forbidden")
            }), ""])
        if actual and actual.get("differences"):
            lines.extend(["**불일치**", "", *[f"- {item}" for item in actual["differences"]], ""])

    if case.get("handoff_summary_4lines"):
        summary = case["handoff_summary_4lines"]
        lines.extend(["**예상 이관 요약**", "", quote(summary if isinstance(summary, str) else json.dumps(summary, ensure_ascii=False, indent=2)), ""])
    if errors:
        lines.extend(["**시나리오 실패 항목**", "", *[f"- {item}" for item in errors], ""])
    if deferred:
        lines.extend(["**음성 UAT 항목**", "", *[f"- {item}" for item in deferred], ""])
    return "\n".join(lines)


async def run_live(cases: list[dict], report: Path, api_url: str) -> int:
    totals = Counter()
    failed = Counter()
    report.parent.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(base_url=api_url, timeout=180.0) as api:
        (await api.get("/health")).raise_for_status()
        with report.open("x", encoding="utf-8") as stream:
            stream.write(
                "# 복지 상담 시나리오 실행 결과\n\n"
                f"실행 시각 · {datetime.now().astimezone().isoformat(timespec='seconds')}\n\n"
                f"실행 대상 · {', '.join(case['id'] for case in cases)}\n\n"
                "예상 응답은 시나리오 원문의 대표 대본이며, 실제 응답은 이번 HTTP API 실행에서 관측했습니다.\n\n"
            )
        print(f"Report: {report}", flush=True)
        (await api.post("/api/v1/sessions")).raise_for_status()
        try:
            for case in cases:
                conversation = (await api.post("/api/v1/conversations")).raise_for_status().json()
                messages_url = f"/api/v1/conversations/{conversation['id']}/messages"
                dataset = case["dataset"][0]
                totals[dataset] += 1
                errors, deferred, observed = await replay(case, api, messages_url)
                with report.open("a", encoding="utf-8") as stream:
                    stream.write(render_scenario(case, errors, deferred, observed, report.parent) + "\n\n")
                failed[dataset] += bool(errors)
                print(f"{case['id']} {'FAIL' if errors else 'PASS'} {case['title']}", flush=True)
                for line in errors:
                    print(f"  FAIL {line}")
                for line in deferred:
                    print(f"  UAT  {line}")
            with report.open("a", encoding="utf-8") as stream:
                stream.write("## 집계\n\n")
                for dataset, total in sorted(totals.items()):
                    passed = total - failed[dataset]
                    print(f"Dataset {dataset} text replay: {passed}/{total} passed")
                    stream.write(f"- 데이터셋 {dataset} 텍스트 평가 · {passed}/{total} 통과\n")
        finally:
            cleanup = await api.delete("/api/v1/sessions/current")
            if cleanup.is_error:
                print(f"Session cleanup HTTP {cleanup.status_code}", file=sys.stderr)
        return int(any(failed.values()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Run scenarios against the actual HTTP API")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="Local chatbot API base URL")
    parser.add_argument("--fast", action="store_true", help="Run the 17 fast-gate scenarios")
    parser.add_argument("--case", action="append", metavar="SC-XX", help="Select a scenario (repeatable)")
    parser.add_argument("--report", type=Path, help="Markdown output path (default: outputs/eval-reports)")
    args = parser.parse_args()
    if not args.live:
        if args.fast or args.case or args.report:
            parser.error("--fast, --case and --report require --live")
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ScenarioCorpusTests)
        return int(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
    cases = load_cases()
    unknown = set(args.case or ()) - {case["id"] for case in cases}
    if unknown:
        parser.error(f"Unknown scenarios: {', '.join(sorted(unknown))}")
    selected = [case for case in cases if (not args.fast or case["fast_gate"])
                and (not args.case or case["id"] in args.case)]
    if not selected:
        parser.error("No scenarios matched")
    report = args.report or ROOT / "outputs/eval-reports" / f"scenario-{datetime.now():%Y%m%d-%H%M%S-%f}.md"
    if report.exists():
        parser.error(f"Report already exists: {report}")
    return asyncio.run(run_live(selected, report, args.api_url))


if __name__ == "__main__":
    raise SystemExit(main())
