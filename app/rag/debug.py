"""Emit the same retrieval events to the server log and a local JSON trace."""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from app.core.settings import ROOT

logger = logging.getLogger("uvicorn.error")
TRACE_DIR = ROOT / ".rag-debug"
_active: ContextVar[SearchTrace | None] = ContextVar("rag_search_trace", default=None)


class SearchTrace:
    def __init__(self, request_id: str, *, include_payloads: bool = False) -> None:
        self.request_id = request_id
        self.include_payloads = include_payloads
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.started = perf_counter()
        self.events: list[dict] = []

    @contextmanager
    def capture(self):
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)

    def record(self, stage: str, status: str, **details) -> None:
        event = {
            "stage": stage,
            "status": status,
            "elapsed_ms": round((perf_counter() - self.started) * 1000, 2),
            **details,
        }
        self.events.append(event)
        logger.info(
            "[RAG][%s][%s] %s",
            stage, status, json.dumps({"request_id": self.request_id, **event}, ensure_ascii=False),
        )

    def write(self) -> None:
        TRACE_DIR.mkdir(mode=0o700, exist_ok=True)
        filename = sha256(self.request_id.encode()).hexdigest()
        destination = TRACE_DIR / f"search-{filename}.json"
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=TRACE_DIR, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(
                    {"request_id": self.request_id, "started_at": self.started_at, "events": self.events},
                    stream, ensure_ascii=False, indent=2,
                )
                stream.write("\n")
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        logger.info("[RAG][trace][completed] request_id=%s path=%s", self.request_id, destination)

    def finish(self) -> None:
        try:
            self.write()
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("[RAG][trace][failed] request_id=%s error=%s", self.request_id, type(exc).__name__)


@contextmanager
def search_trace(request_id: str, *, enabled: bool):
    active = _active.get()
    if not enabled or (active is not None and active.request_id == request_id):
        yield
        return

    trace = SearchTrace(request_id)
    try:
        with trace.capture():
            yield
    finally:
        trace.finish()


def record(stage: str, status: str, **details) -> None:
    if trace := _active.get():
        trace.record(stage, status, **details)


def record_payload(stage: str, status: str, **details) -> None:
    if (trace := _active.get()) and trace.include_payloads:
        trace.record(stage, status, **details)


@contextmanager
def search_stage(stage: str, **details):
    record(stage, "started", **details)
    started = perf_counter()
    result: dict = {}
    try:
        yield result
    except Exception as exc:
        record(
            stage, "failed", duration_ms=round((perf_counter() - started) * 1000, 2),
            error=type(exc).__name__, **details,
        )
        raise
    else:
        record(
            stage, "completed", duration_ms=round((perf_counter() - started) * 1000, 2),
            **{**details, **result},
        )
