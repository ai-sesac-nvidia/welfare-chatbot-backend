"""Compare a baseline Git revision and the current RAG pipeline against the same database.

Run with `.venv/bin/python -m tests.compare_rag_query_improvements`.
Ollama, the welfare database and the configured search models must be available.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "60c322e3c12b8c9896c75369f4a07119b2d85428"
QUESTION = "내가 이번에 66살 되는데, 나라에서 달마다 주는 돈 같은거 있어?"


async def run_turn(question: str) -> dict:
    # The subprocess runs either the archived source or the current working tree.
    sys.path.insert(0, str(Path.cwd()))
    from app.core.models import make_model
    from app.core.preflight import resolve_device
    from app.core.settings import load_settings
    from app.db.connection import Database
    from app.rag.debug import TurnDebug
    from app.rag.graph import create_turn_graph, run_turn as invoke
    from app.rag.tools.hybrid import HybridWelfareSearch
    from app.repositories.welfares import WelfareRepository
    from app.schemas.call_state import CallState
    from app.services.intent_service import IntentService
    from app.services.welfares import WelfareService

    settings = load_settings()
    database = Database(settings)
    try:
        hybrid = (
            HybridWelfareSearch(database, settings, resolve_device(settings.device))
            if settings.rag_search_mode != "none" else None
        )
        service = WelfareService(WelfareRepository(database), settings, hybrid=hybrid)
        graph = create_turn_graph(IntentService(settings), service, lambda: make_model(settings))
        call = CallState()
        debug = TurnDebug("query-comparison", call.call_id, question)
        result = await invoke(graph, {
            "question": question,
            "request_id": "query-comparison",
            "call_state": call,
            "history": [],
        }, debug=debug)
        analysis = result["decision"].analysis if "decision" in result else None
        return {
            "intent": analysis.intent if analysis else None,
            "search_query": next((
                event["query"] for event in debug.data["events"] if event["event"] == "tool_call"
            ), result.get("search_query")),
            "expanded_queries": result.get("expanded_queries", ()),
            "nodes": [event["node"] for event in debug.data["events"] if event["event"] == "node"],
            "evidence": [
                {"id": hit["serv_id"], "name": hit["serv_nm"], "retrieval": hit.get("retrieval")}
                for hit in result.get("evidence", [])
            ],
            "route": result.get("route"),
            "warnings": result.get("warnings", []),
            "answer": result.get("answer"),
        }
    finally:
        database.close()


def run_version(source: Path, question: str) -> dict:
    execution = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker", "--question", question],
        cwd=source,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return json.loads(execution.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default=BASELINE, help="Git revision before query improvements")
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--expect-service", help="Fail if applied retrieval omits this service name")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(asyncio.run(run_turn(args.question)), ensure_ascii=False))
        return 0

    load_dotenv(ROOT / ".env", override=False)
    baseline = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{args.baseline}^{{commit}}"],
        cwd=ROOT,
        text=True,
    ).strip()
    archive = subprocess.check_output(["git", "archive", baseline, "app", "sql"], cwd=ROOT)
    with TemporaryDirectory(prefix="chatbot-rag-baseline-") as directory:
        with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
            bundle.extractall(directory, filter="data")
        before = run_version(Path(directory), args.question)
    after = run_version(ROOT, args.question)
    print(json.dumps({
        "question": args.question,
        "baseline_revision": baseline,
        "before": before,
        "after": after,
    }, ensure_ascii=False, indent=2))
    if args.expect_service and not any(hit["name"] == args.expect_service for hit in after["evidence"]):
        print(f"Expected service was missing after improvements: {args.expect_service}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
