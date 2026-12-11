import math

import httpx

MODEL = "bge-m3"
DIMENSIONS = 1024


def embed(client: httpx.Client, base_url: str, documents: list[str]) -> list[list[float]]:
    response = client.post(
        f"{base_url.rstrip('/')}/api/embed",
        json={"model": MODEL, "input": documents, "truncate": True},
    )
    response.raise_for_status()
    vectors = response.json()["embeddings"]
    if len(vectors) != len(documents) or any(
        len(vector) != DIMENSIONS or not all(math.isfinite(value) for value in vector)
        or not any(vector)
        for vector in vectors
    ):
        raise RuntimeError("Ollama returned invalid welfare search embeddings")
    return vectors
