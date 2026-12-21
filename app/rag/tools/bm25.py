"""Portable BM25 snapshots. PostgreSQL publishes a generation only on commit."""

import json
import logging
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from uuid import UUID, uuid4

import bm25s
import psycopg

from app.rag.tools.tokenizer import tokenize

ROOT = Path(__file__).resolve().parents[3] / ".bm25"
logger = logging.getLogger(__name__)


def prepare_index(source: list[tuple]) -> bm25s.BM25:
    print(f"Building Kiwi BM25 index for {len(source):,} documents...", flush=True)
    tokens = [tokenize(f"{row[2]} {row[5]}") for row in source]
    if not any(tokens):
        raise ValueError("No indexable BM25 terms")
    index = bm25s.BM25()
    index.index(tokens, show_progress=False)
    return index


def publish_index(conn: psycopg.Connection, prepared: bm25s.BM25 | None) -> None:
    conn.execute(files("sql").joinpath("welfare_bm25.sql").read_text(encoding="utf8"))
    # Vector-only updates can reuse the index only if its documents are unchanged.
    fingerprint, = conn.execute("""
        SELECT md5(string_agg(md5(json_build_array(id, source, sido, sigungu, title, body)::text),
                              '' ORDER BY id))
        FROM public.welfare_search_documents
    """).fetchone()
    if prepared is None:
        conn.execute("DELETE FROM public.welfare_bm25_state WHERE fingerprint <> %s", (fingerprint,))
        return

    rows = conn.execute("""
        SELECT doc.id, doc.source, doc.sido, doc.sigungu
        FROM welfare_search_stage AS stage
        JOIN public.welfare_search_documents AS doc USING (source, serv_id, sido, sigungu)
        ORDER BY stage.position
    """).fetchall()
    generation = uuid4()
    save_snapshot(ROOT / str(generation), prepared, rows)
    conn.execute("""
        INSERT INTO public.welfare_bm25_state (generation, fingerprint) VALUES (%s, %s)
        ON CONFLICT (singleton) DO UPDATE SET generation = excluded.generation,
            fingerprint = excluded.fingerprint
    """, (generation, fingerprint))


def save_snapshot(directory: Path, index: bm25s.BM25, rows: list[tuple]) -> None:
    if len(rows) != index.scores["num_docs"]:
        raise ValueError("BM25 document count mismatch")
    directory.mkdir(parents=True)
    index.save(str(directory), show_progress=False)
    (directory / "documents.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf8"
    )


class LocalIndex:
    def __init__(self, directory: Path):
        self.documents = json.loads((directory / "documents.json").read_text(encoding="utf8"))
        self.index = bm25s.BM25.load(str(directory), show_progress=False)
        if len(self.documents) != self.index.scores["num_docs"]:
            raise ValueError("BM25 document count mismatch")

    def search(self, terms: list[str], *, regional: bool, sido: str, sigungu: str, limit: int) -> dict[int, float]:
        if not terms:
            return {}
        scores = self.index.get_scores(terms)
        matches = []
        for i in scores.nonzero()[0]:
            doc_id, source, province, district = self.documents[i]
            if source == "central" or (regional and province == sido and district in ("", sigungu)):
                matches.append((doc_id, float(scores[i])))
        matches.sort(key=lambda item: (-item[1], item[0]))
        return dict(matches[:limit])


@lru_cache(maxsize=1)
def _load(generation: UUID) -> LocalIndex:
    return LocalIndex(ROOT / str(generation))


def load_index(generation: UUID) -> LocalIndex | None:
    try:
        return _load(generation)
    except (OSError, ValueError, KeyError, EOFError):
        logger.warning("BM25 snapshot unavailable. Run reindex_welfare.py --bm25-only", exc_info=True)
        return None
