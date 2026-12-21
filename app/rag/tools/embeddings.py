from functools import cached_property
from threading import Lock

import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


def resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"

    for device, available in (
        ("cuda", torch.cuda.is_available()),
        ("mps", torch.backends.mps.is_available()),
    ):
        if available and requested in ("auto", device):
            try:
                torch.zeros(1, device=device).add_(1).cpu()
            except RuntimeError:
                continue
            return device

    if requested == "auto":
        return "cpu"
    raise RuntimeError(f"Embedding device unavailable: {requested}")


class Embeddings:
    def __init__(self, model: str, device: str) -> None:
        self.model = model
        self.device = device
        self.load_lock = Lock()

    @cached_property
    def encoder(self):
        return (
            AutoTokenizer.from_pretrained(self.model),
            AutoModel.from_pretrained(self.model).to(self.device).eval(),
        )

    @torch.inference_mode()
    def embed(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        with self.load_lock:
            tokenizer, model = self.encoder
        if self.model.rsplit('/', 1)[-1].lower().startswith(('e5-', 'multilingual-e5-')):
            prefix = 'query: ' if query else 'passage: '
            texts = [prefix + text for text in texts]
        inputs = tokenizer(
            texts, padding=True, truncation=True, max_length=min(512, tokenizer.model_max_length),
            return_tensors='pt',
        ).to(self.device)
        mask = inputs.attention_mask.unsqueeze(-1).bool()
        hidden = model(**inputs).last_hidden_state.masked_fill(~mask, 0)
        vectors = normalize(hidden.sum(dim=1) / mask.sum(dim=1).clamp(min=1), dim=1)
        if not torch.isfinite(vectors).all() or not vectors.any(dim=1).all():
            raise RuntimeError("Model returned invalid welfare search embeddings")
        return vectors.cpu().tolist()


class Reranker:
    def __init__(self, model: str, device: str, batch_size: int, max_length: int) -> None:
        self.model = model
        self.device = device
        self.load_lock = Lock()
        self.batch_size = batch_size
        self.max_length = max_length

    @cached_property
    def encoder(self):
        return (
            AutoTokenizer.from_pretrained(self.model),
            AutoModelForSequenceClassification.from_pretrained(self.model).to(self.device).eval(),
        )

    @torch.inference_mode()
    def score(self, query: str, documents: list[str]) -> list[float]:
        with self.load_lock:
            tokenizer, model = self.encoder
        scores = []
        for start in range(0, len(documents), self.batch_size):
            batch = documents[start:start + self.batch_size]
            inputs = tokenizer(
                [query] * len(batch), batch, padding=True, truncation=True,
                max_length=min(self.max_length, tokenizer.model_max_length), return_tensors='pt',
            ).to(self.device)
            logits = model(**inputs).logits
            if logits.shape != (len(batch), 1) or not torch.isfinite(logits).all():
                raise RuntimeError("Reranker must return one finite relevance score per document")
            scores.extend(logits[:, 0].cpu().tolist())
        return scores
