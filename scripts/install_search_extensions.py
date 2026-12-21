"""Enable pgvector in DATABASE_URL."""

import argparse
import sys
from pathlib import Path

import psycopg


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.core.settings import load_settings
    from app.rag.extensions import ExtensionError, ensure_extensions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector-only", action="store_true", help=argparse.SUPPRESS)
    parser.parse_args()
    dsn = load_settings().database_url.replace("postgresql+psycopg:", "postgresql:", 1)
    try:
        with psycopg.connect(dsn) as conn:
            ensure_extensions(conn)
    except ExtensionError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
