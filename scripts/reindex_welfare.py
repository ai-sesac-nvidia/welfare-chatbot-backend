"""Rebuild the welfare search indexes with the project environment."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sys.path.insert(0, str(ROOT))

    from app.rag.build_index import main as build_index

    build_index()


if __name__ == "__main__":
    main()
