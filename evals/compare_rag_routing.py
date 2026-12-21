"""Replay fixed post-intent inputs against a Git revision and the working tree."""

import argparse
import asyncio
import io
import json
import math
import statistics
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
BASE = "e6bd1b5"
KNEE = "노인 무릎인공관절 수술 지원 사업"
EYE = "노인 개안수술비 지원"
# id, input, intent, expected outcome, call mode
CASES = [
    ("K1", "지금 그 이번에 내가 무릎 수술을 했는데 말이야, 나라에서 돈 주는거 있어?", "ask.amount", KNEE, False),
    ("K2", "어르신 무릎 수술비 지원 대상이 누구예요?", "ask.eligibility", KNEE, True),
    ("E1", "눈 수술 비용 지원은 얼마인가요?", "ask.amount", EYE, True),
    ("E2", "노인 개안 수술비 자격이 궁금해요", "ask.eligibility", EYE, False),
    ("C1", "노인 수술비 얼마예요?", "ask.amount", "choices", False),
    ("C2", "노인 수술 의료비 지원 대상이 누구예요?", "ask.eligibility", "choices", True),
    ("C3", "무릎과 눈 수술 지원을 알고 싶어요", "ask.eligibility", "choices", False),
    ("N1", "그거 얼마예요?", "ask.amount", "clarify", False),
    ("N2", "동네 지원 대상이 누구예요?", "ask.eligibility", "clarify", True),
    ("P1", KNEE + " 대상은 누구예요?", "ask.eligibility", KNEE, False),
    ("H1", "상담원 연결해 주세요", "ctrl.agent", "handoff_t3", True),
    ("X1", "무릎도 아프지만 이번에 받은 건 허리 수술이에요. 지원되나요?", "ask.eligibility", "avoid_knee", True),
    ("X2", "눈 수술 말고 무릎 수술비는 얼마 지원되나요?", "ask.amount", KNEE, False),
    ("X3", "무릎 수술은 안 했고 허리 수술을 받았어요. 지원되나요?", "ask.eligibility", "avoid_knee", False),
]


async def measure(source, rounds):
    sys.path.insert(0, str(source))
    from dotenv import load_dotenv
    from sqlalchemy import text

    load_dotenv(ROOT / ".env")
    from app.agents.rag_node import make_rag_node
    from app.agents.router_node import make_router_node
    from app.agents.state import TurnContext
    from app.core.settings import load_settings
    from app.db.connection import Database
    from app.rag.tools import bm25
    from app.rag.tools.hybrid import HybridWelfareSearch
    from app.repositories.welfares import WelfareRepository
    from app.schemas.call_state import CallState
    from app.schemas.intent import IntentAnalysisResult, WelfareSlots
    from app.services.intent_service import IntentService
    from app.services.welfares import WelfareService

    bm25.ROOT = ROOT / ".bm25"
    settings = replace(load_settings(), rag_search_mode="bm25", reranker_model="", rag_search_debug=False)
    db = Database(settings)
    with db.read() as conn:
        generation = conn.scalar(text("SELECT generation FROM public.welfare_bm25_state"))
        count = conn.scalar(text("SELECT count(*) FROM public.welfare_search_documents"))
    if not generation or not bm25.load_index(generation):
        raise RuntimeError("Missing local index")
    service = WelfareService(WelfareRepository(db), settings, hybrid=HybridWelfareSearch(db, settings))
    intent = IntentService()
    current = source == ROOT
    router = make_router_node(intent, **({"rag_service": service} if current else {}))
    rag = make_rag_node(service)

    async def replay(case):
        key, question, kind, expected, phone = case
        missing = [] if key in ("H1", "P1") else ["region" if key == "N2" else "service_name"]
        slots = WelfareSlots(
            service_name=KNEE if key == "P1" else None,
            life_cycle="노년" if key in ("K2", "E2", "C1", "C2") else None,
            query_keywords=["수술", "의료비"] if key == "C2" else (["수술"] if "수술" in question else []),
        )
        analysis = IntentAnalysisResult(
            cleaned_text=question, intent=kind, sentiment="angry" if key == "H1" else "neutral",
            slots=slots, missing_slots=missing, needs_followup=bool(missing),
            followup_question="추가 정보를 알려주세요." if missing else None,
            standalone_query=("수술 지원 금액 및 본인부담 기준" if kind == "ask.amount"
                              else "수술 의료비 지원 대상 및 자격 조건") if "수술" in question else question,
        )
        ctx = TurnContext(question=question, request_id="routing-eval", meter=Mock(),
                          call_state=CallState(), **({"call_mode": phone} if current else {}))
        ctx.call_state.next_turn()
        runtime = SimpleNamespace(context=ctx)
        state = {"analysis": analysis, "context_resolution": "unresolved" if key == "N1" else "current_topic"}
        start = perf_counter()
        state.update(await router(state, runtime))
        decision = state["decision"]
        if decision.should_call_agent and decision.action.startswith("proceed_rag_"):
            state.update(await rag(state, runtime))
        elapsed = (perf_counter() - start) * 1000
        route = state["decision"].route
        names = [hit["serv_nm"] for hit in state.get("db_hits", [])]
        choices = decision.turn_trace.get("candidate_services", [])
        if expected in (KNEE, EYE):
            ok = route == "answer" and names == [expected]
        elif expected == "avoid_knee":
            ok = route == "clarify" and KNEE not in names and KNEE not in choices
        elif expected == "choices":
            ok = route == "clarify" and set(choices) == {KNEE, EYE} and not names
        else:
            ok = route == expected and not choices and not names
        return dict(route=route, evidence=names, candidates=choices, passed=ok), elapsed

    rows = {}
    try:
        with patch("app.agents.router_node.get_stream_writer", return_value=lambda event: None):
            for case in CASES:
                await replay(case)
            for i in range(rounds):
                for case in CASES[i % len(CASES):] + CASES[:i % len(CASES)]:
                    result, elapsed = await replay(case)
                    row = rows.setdefault(case[0], {"outcome": result, "ms": []})
                    if row["outcome"] != result:
                        raise RuntimeError("Inconsistent result: " + case[0])
                    row["ms"].append(round(elapsed, 4))
        with db.read() as conn:
            if generation != conn.scalar(text("SELECT generation FROM public.welfare_bm25_state")):
                raise RuntimeError("Index changed during replay")
        return dict(generation=str(generation), documents=count, rows=rows)
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/rag-routing.json")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    if args.worker:
        print(json.dumps(asyncio.run(measure(args.worker, args.rounds))))
        return
    runs = {}
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.check_output(["git", "archive", "--format=zip", BASE, "app"], cwd=ROOT)
        with zipfile.ZipFile(io.BytesIO(archive)) as files:
            files.extractall(tmp)
        for label, path in [(BASE, tmp), ("working_tree", ROOT)]:
            data = subprocess.check_output([sys.executable, str(Path(__file__).resolve()), "--worker",
                                            str(path), "--rounds", str(args.rounds)], cwd=ROOT)
            runs[label] = json.loads(data)
    if runs[BASE]["generation"] != runs["working_tree"]["generation"]:
        raise RuntimeError("Different index generations")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"cases": CASES, "runs": runs}, ensure_ascii=False, indent=2), encoding="utf8")
    for label, run in runs.items():
        print(label, run["documents"], run["generation"])
        rows = run["rows"]
        for name, row in rows.items():
            print(name, row["outcome"], round(statistics.median(row["ms"]), 2))
        for group in ("KE", "C", "N", "P", "H", "X", "KECNPHX"):
            times = sorted(t for key, row in rows.items() if key[0] in group for t in row["ms"])
            print(group, "p50/p95 ms", round(statistics.median(times), 2), times[math.ceil(.95 * len(times))-1])


if __name__ == "__main__":
    main()
