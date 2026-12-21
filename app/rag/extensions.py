"""Enable pgvector for the shared welfare document table."""

import psycopg


class ExtensionError(RuntimeError):
    pass


def _version(conn: psycopg.Connection) -> str | None:
    row = conn.execute("SELECT extversion FROM pg_catalog.pg_extension WHERE extname = 'vector'").fetchone()
    return row[0] if row else None


def ensure_extensions(conn: psycopg.Connection) -> None:
    try:
        with conn.transaction():
            version = _version(conn)
            if not version:
                print("vector: installing...", flush=True)
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                version = _version(conn)
                if not version:
                    raise ExtensionError("vector: missing after CREATE EXTENSION")
        print(f"vector: {version}", flush=True)
    except psycopg.Error as exc:
        hint = exc.diag.message_hint or ""
        if exc.sqlstate == "42501":
            hint = "Ask the database administrator to install this extension."
        elif exc.sqlstate in {"0A000", "58P01"}:
            hint = f"Check pgvector files on the PostgreSQL server (PG {conn.info.server_version // 10000})."
        raise ExtensionError(f"vector: {exc.diag.message_primary or exc} {hint}") from exc
