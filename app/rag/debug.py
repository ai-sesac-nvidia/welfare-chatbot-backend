"""Local, per-turn diagnostics. Payloads are written only to the ignored trace directory."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from hashlib import sha256

from app.core.settings import ROOT

logger = logging.getLogger("uvicorn.error")
TRACE_DIR = ROOT / ".rag-debug"
_active: ContextVar[TurnDebug | None] = ContextVar("rag_turn_debug", default=None)


def trace_path(request_id: str) -> Path:
    return TRACE_DIR / f"{sha256(request_id.encode()).hexdigest()}.json"


class TurnDebug:
    def __init__(self, request_id: str, call_id: str, question: str) -> None:
        self.started = perf_counter()
        self.data = {
            "request_id": request_id,
            "call_id": call_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "input": question,
            "events": [],
        }

    def record(self, event: str, **fields) -> None:
        self.data["events"].append({
            "event": event,
            "elapsed_ms": round((perf_counter() - self.started) * 1000, 2),
            **fields,
        })

    def write(self, status: str, **fields) -> Path:
        TRACE_DIR.mkdir(mode=0o700, exist_ok=True)
        destination = trace_path(self.data["request_id"])
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=TRACE_DIR, prefix=".turn-", delete=False
            ) as stream:
                temp_path = Path(stream.name)
                json.dump(
                    {**self.data, "status": status, "latency_ms": round((perf_counter() - self.started) * 1000, 2), **fields},
                    stream, ensure_ascii=False, indent=2, allow_nan=False,
                )
                stream.write("\n")
            os.replace(temp_path, destination)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        node_names = [item["node"] for item in self.data["events"] if item["event"] == "node"]
        logger.info(
            "rag_debug request_id=%s route=%s nodes=%s trace=%s",
            self.data["request_id"], fields.get("route"), ",".join(node_names),
            destination.relative_to(ROOT),
        )
        return destination


def activate(debug: TurnDebug):
    return _active.set(debug)


def deactivate(token) -> None:
    _active.reset(token)


def record(event: str, **fields) -> None:
    if debug := _active.get():
        debug.record(event, **fields)
