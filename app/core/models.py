"""Ollama 채팅 모델 팩토리 (`IntentService`·`AckAgent`와 동일한 `num_ctx`·`keep_alive`를 공유해 KV-Cache 재로딩을 방지)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langchain_ollama import ChatOllama

from app.services.errors import ServiceError

if TYPE_CHECKING:
    from app.core.settings import Settings


# Settings 기반으로 LangChain ChatOllama 인스턴스 생성 (용도별 차이는 overrides로 덮어쓴다)
def make_model(settings: Settings, **overrides: Any) -> ChatOllama:
    # 객체를 구성하는 시점과 실제 API 호출 시점은 다르다.
    if not settings.llm_configured:
        raise ServiceError('LLM_UNAVAILABLE', 'not_configured')
    params: dict[str, Any] = {
        "model": settings.llm_model,
        "base_url": settings.ollama_base_url,
        "client_kwargs": {"timeout": settings.llm_timeout_seconds},
        "temperature": 0.25,
        "num_ctx": settings.ollama_num_ctx,
        "num_predict": 1200,
        "keep_alive": settings.ollama_keep_alive,
        "reasoning": False,
    }
    params.update(overrides)
    return ChatOllama(**params)
