"""Refresh the PostgreSQL welfare search corpus and available indexes."""

import argparse
from importlib.resources import files

import httpx
import psycopg
from psycopg.types.json import Jsonb

from app.core.settings import load_settings
from app.rag.tools.embeddings import MODEL, embed

TABLE = "public.welfare_search_documents"


def sql_file(name: str) -> str:
    return files("sql").joinpath(name).read_text(encoding="utf-8")


def refresh(conn: psycopg.Connection, ollama_url: str) -> None:
    conn.execute("SELECT pg_advisory_lock(hashtext('welfare_search_refresh'))")
    conn.execute(sql_file("welfare_vectors.sql"))
    source = conn.execute(sql_file("welfare_search_source.sql")).fetchall()
    if not source:
        raise RuntimeError("Welfare source returned no indexable documents")

    conn.execute("""
        CREATE TEMP TABLE welfare_search_stage ON COMMIT PRESERVE ROWS AS
        SELECT source, serv_id, title, sido, sigungu, body, payload, embedding_model, embedding
        FROM public.welfare_search_documents WITH NO DATA
    """)
    with conn.cursor().copy("""
        COPY welfare_search_stage (source, serv_id, title, sido, sigungu, body, payload, embedding_model)
        FROM STDIN
    """) as copy:
        for source_name, serv_id, title, sido, sigungu, body, payload in source:
            copy.write_row((source_name, serv_id, title, sido, sigungu, body, Jsonb(payload), MODEL))
    conn.execute("""
        UPDATE welfare_search_stage AS stage SET embedding = doc.embedding
        FROM public.welfare_search_documents AS doc
        WHERE (stage.source, stage.serv_id, stage.sido, stage.sigungu)
            = (doc.source, doc.serv_id, doc.sido, doc.sigungu)
          AND stage.body = doc.body AND stage.embedding_model = doc.embedding_model
    """)
    pending = conn.execute("""
        SELECT ctid, body FROM welfare_search_stage WHERE embedding IS NULL
    """).fetchall()
    conn.commit()
    print(f"Documents: {len(source):,}. Embeddings to build: {len(pending):,}.", flush=True)

    with httpx.Client(timeout=120) as client:
        for offset in range(0, len(pending), 16):
            batch = pending[offset:offset + 16]
            vectors = embed(client, ollama_url, [body for _, body in batch])
            with conn.cursor() as cursor:
                cursor.executemany(
                    "UPDATE welfare_search_stage SET embedding = %s::vector WHERE ctid = %s::tid",
                    [(vector, row_id) for (row_id, _), vector in zip(batch, vectors, strict=True)],
                )
            conn.commit()
            if offset % 256 == 0 or offset + len(batch) == len(pending):
                print(f"Embedded {offset + len(batch):,}/{len(pending):,}", flush=True)

    with conn.transaction():
        conn.execute("""
            INSERT INTO public.welfare_search_documents
                (source, serv_id, title, sido, sigungu, body, payload, embedding_model, embedding)
            SELECT source, serv_id, title, sido, sigungu, body, payload, embedding_model, embedding
            FROM welfare_search_stage
            ON CONFLICT (source, serv_id, sido, sigungu) DO UPDATE
                SET title = excluded.title, body = excluded.body, payload = excluded.payload,
                    embedding_model = excluded.embedding_model, embedding = excluded.embedding
                WHERE (welfare_search_documents.title, welfare_search_documents.body,
                       welfare_search_documents.payload, welfare_search_documents.embedding_model)
                   IS DISTINCT FROM (excluded.title, excluded.body, excluded.payload, excluded.embedding_model)
        """)
        conn.execute("""
            DELETE FROM public.welfare_search_documents AS doc
            WHERE NOT EXISTS (
                SELECT 1 FROM welfare_search_stage AS stage
                WHERE (stage.source, stage.serv_id, stage.sido, stage.sigungu)
                    = (doc.source, doc.serv_id, doc.sido, doc.sigungu)
            )
        """)
        conn.execute(f"ANALYZE {TABLE}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--vector-only", action="store_true", help="Refresh documents and the HNSW index")
    mode.add_argument("--bm25-only", action="store_true", help="Build BM25 on the existing corpus")
    args = parser.parse_args()
    settings = load_settings()
    dsn = settings.database_url.replace("postgresql+psycopg:", "postgresql:", 1)
    with psycopg.connect(dsn) as conn:
        if not args.bm25_only:
            refresh(conn, settings.ollama_base_url)
        if not args.vector_only:
            conn.execute(sql_file("welfare_bm25.sql"))
    print("Welfare search index build complete.", flush=True)


if __name__ == "__main__":
    main()
