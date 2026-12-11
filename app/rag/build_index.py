"""Refresh the PostgreSQL welfare search corpus and available indexes."""

import argparse
from importlib.resources import files

import psycopg
from psycopg.types.json import Jsonb

from app.core.preflight import resolve_device
from app.core.settings import load_settings
from app.rag.tools.embeddings import Embeddings

TABLE = "public.welfare_search_documents"


def sql_file(name: str) -> str:
    return files("sql").joinpath(name).read_text(encoding="utf-8")


def refresh(conn: psycopg.Connection, embeddings: Embeddings | None) -> None:
    conn.execute("SELECT pg_advisory_lock(hashtext('welfare_search_refresh'))")
    dimension = len(embeddings.embed(["dimension check"])[0]) if embeddings else None
    conn.execute(sql_file("welfare_vectors.sql"))
    source = conn.execute(sql_file("welfare_search_source.sql")).fetchall()
    if not source:
        raise RuntimeError("Welfare source returned no indexable documents")

    conn.execute("""
        CREATE TEMP TABLE welfare_search_stage ON COMMIT PRESERVE ROWS AS
        SELECT source, serv_id, title, sido, sigungu, body, payload, embedding_model, embedding::vector AS embedding
        FROM public.welfare_search_documents WITH NO DATA
    """)
    embedding_model = embeddings.model if embeddings else None
    with conn.cursor().copy("""
        COPY welfare_search_stage (source, serv_id, title, sido, sigungu, body, payload, embedding_model)
        FROM STDIN
    """) as copy:
        for source_name, serv_id, title, sido, sigungu, body, payload in source:
            copy.write_row((source_name, serv_id, title, sido, sigungu, body, Jsonb(payload), embedding_model))
    conn.execute("""
        UPDATE welfare_search_stage AS stage SET embedding = doc.embedding, embedding_model = doc.embedding_model
        FROM public.welfare_search_documents AS doc
        WHERE (stage.source, stage.serv_id, stage.sido, stage.sigungu)
            = (doc.source, doc.serv_id, doc.sido, doc.sigungu)
          AND stage.body = doc.body
          AND (stage.embedding_model IS NULL OR (
              stage.embedding_model = doc.embedding_model AND vector_dims(doc.embedding) = %s
          ))
    """, (dimension,))
    pending = conn.execute("""
        SELECT ctid, body FROM welfare_search_stage WHERE embedding IS NULL
    """).fetchall() if embeddings else []
    conn.commit()
    print(f"Documents: {len(source):,}. Embeddings to build: {len(pending):,}.", flush=True)

    if embeddings:
        for offset in range(0, len(pending), 16):
            batch = pending[offset:offset + 16]
            vectors = embeddings.embed([body for _, body in batch])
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
            ALTER TABLE public.welfare_search_documents
                ALTER COLUMN embedding DROP NOT NULL,
                ALTER COLUMN embedding_model DROP NOT NULL
        """)
        dimensions = conn.execute("""
            SELECT DISTINCT vector_dims(embedding) FROM welfare_search_stage WHERE embedding IS NOT NULL
        """).fetchall()
        if len(dimensions) > 1:
            raise RuntimeError("Welfare search corpus contains mixed embedding dimensions")
        if dimensions:
            dimension, = dimensions[0]
            current_type, = conn.execute("""
                SELECT format_type(atttypid, atttypmod) FROM pg_attribute
                WHERE attrelid = 'public.welfare_search_documents'::regclass AND attname = 'embedding'
            """).fetchone()
            if current_type != f"vector({dimension})":
                conn.execute("DROP INDEX IF EXISTS public.welfare_search_hnsw")
                conn.execute(f"""
                    ALTER TABLE public.welfare_search_documents ALTER COLUMN embedding
                    TYPE vector({dimension}) USING CASE
                        WHEN vector_dims(embedding) = {dimension} THEN embedding
                    END
                """)
        conn.execute("""
            INSERT INTO public.welfare_search_documents
                (source, serv_id, title, sido, sigungu, body, payload, embedding_model, embedding)
            SELECT source, serv_id, title, sido, sigungu, body, payload, embedding_model, embedding
            FROM welfare_search_stage
            ON CONFLICT (source, serv_id, sido, sigungu) DO UPDATE
                SET title = excluded.title, body = excluded.body, payload = excluded.payload,
                    embedding_model = excluded.embedding_model, embedding = excluded.embedding
                WHERE (welfare_search_documents.title, welfare_search_documents.body,
                       welfare_search_documents.payload, welfare_search_documents.embedding_model,
                       welfare_search_documents.embedding)
                   IS DISTINCT FROM (excluded.title, excluded.body, excluded.payload,
                                     excluded.embedding_model, excluded.embedding)
        """)
        conn.execute("""
            DELETE FROM public.welfare_search_documents AS doc
            WHERE NOT EXISTS (
                SELECT 1 FROM welfare_search_stage AS stage
                WHERE (stage.source, stage.serv_id, stage.sido, stage.sigungu)
                    = (doc.source, doc.serv_id, doc.sido, doc.sigungu)
            )
        """)
        if dimensions:
            conn.execute("""
                CREATE INDEX IF NOT EXISTS welfare_search_hnsw
                ON public.welfare_search_documents USING hnsw (embedding vector_cosine_ops)
            """)
        conn.execute(f"ANALYZE {TABLE}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--vector-only", action="store_true", help="Refresh documents and the HNSW index")
    mode.add_argument("--bm25-only", action="store_true", help="Refresh documents and build BM25 without generating embeddings")
    args = parser.parse_args()
    settings = load_settings()
    if args.vector_only and not settings.embedding_model:
        parser.error("--vector-only requires EMBEDDING_MODEL")
    embeddings = None
    if not args.bm25_only and settings.embedding_model:
        embeddings = Embeddings(settings.embedding_model, resolve_device(settings.device))
    dsn = settings.database_url.replace("postgresql+psycopg:", "postgresql:", 1)
    with psycopg.connect(dsn) as conn:
        refresh(conn, embeddings)
        if not args.vector_only:
            conn.execute(sql_file("welfare_bm25.sql"))
    print("Welfare search index build complete.", flush=True)


if __name__ == "__main__":
    main()
