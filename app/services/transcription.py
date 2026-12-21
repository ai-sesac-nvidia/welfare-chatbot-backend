"""16 kHz 모노 음성을 Cohere Transcribe 2 Nano로 한국어 전사한다."""
from functools import cache
from threading import Lock
from typing import TYPE_CHECKING

from app.core.settings import load_voice_settings

if TYPE_CHECKING:
    import numpy as np

_inference_lock = Lock()


@cache
def _load_model(model_id: str):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return processor, model


def warm_transcription() -> None:
    model_id = load_voice_settings().stt_model
    with _inference_lock:
        _load_model(model_id)


def transcribe(samples: "np.ndarray") -> str:
    import torch

    model_id = load_voice_settings().stt_model
    with _inference_lock, torch.inference_mode():
        processor, model = _load_model(model_id)
        inputs = processor.apply_transcription_request(samples, language="ko")
        inputs = inputs.to(model.device, dtype=model.dtype)
        tokens = model.generate(**inputs)
        texts = processor.decode(tokens, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])
        return texts[0].strip()
