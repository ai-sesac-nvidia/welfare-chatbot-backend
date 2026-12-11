"""Ollama 채팅 모델 팩토리 (`IntentService`와 동일한 `num_ctx`를 공유해 KV-Cache 재로딩을 방지)."""

from langchain_ollama import ChatOllama

from app.core.settings import Settings
from app.services.errors import ServiceError


# Settings 기반으로 LangChain ChatOllama 인스턴스 생성
def make_model(settings: Settings) -> ChatOllama:
    # 객체를 구성하는 시점과 실제 API 호출 시점은 다르다.
    if not settings.llm_configured:
        raise ServiceError('LLM_UNAVAILABLE', 'not_configured')
    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        client_kwargs={"timeout": settings.llm_timeout_seconds},
        temperature=0.25,
        num_gpu=settings.ollama_num_gpu,
        num_ctx=settings.ollama_num_ctx,
        num_predict=1200,
        reasoning=False,
    )
