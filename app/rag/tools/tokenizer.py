"""Shared Korean tokenizer for documents and queries."""

from functools import lru_cache

from kiwipiepy import Kiwi


@lru_cache(maxsize=1)
def _kiwi() -> Kiwi:
    return Kiwi(num_workers=2)


def tokenize(text: str) -> list[str]:
    return [
        token.form.lower() for token in _kiwi().tokenize(text)
        if token.tag in {"NNG", "NNP", "NR", "SL", "SN", "SH", "XR"}
    ]
