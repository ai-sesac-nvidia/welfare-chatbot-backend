"""환경변수는 서버에서만 읽는다. 실제 키는 출력하지 않는다."""
from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv
from sqlalchemy.engine import make_url
from app.services.errors import ServiceError

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LLM_MODEL = "qwen3.5:9b-q4_K_M"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_NUM_CTX = 4096
DEFAULT_MAX_CONVERSATION_MESSAGES = 200

@dataclass(frozen=True)
class Settings:
    database_url: str = field(repr=False)
    llm_model: str = DEFAULT_LLM_MODEL
    ollama_base_url: str = field(default=DEFAULT_OLLAMA_BASE_URL, repr=False)
    ollama_num_ctx: int = DEFAULT_OLLAMA_NUM_CTX
    enable_fast_classifier: bool = False
    max_conversation_messages: int = DEFAULT_MAX_CONVERSATION_MESSAGES
    max_tool_calls: int = 4
    max_model_calls: int = 14
    llm_timeout_seconds: float = 30
    db_timeout_ms: int = 10000
    device: str = 'auto'
    embedding_model: str = ''
    reranker_model: str = ''
    rag_search_mode: str = 'hybrid'
    rerank_batch_size: int = 2
    rerank_max_length: int = 512

    @property
    def uses_embeddings(self) -> bool:
        return self.rag_search_mode in ('hybrid', 'embedding') and bool(self.embedding_model)

    @property
    def ollama_num_gpu(self) -> int | None:
        return 0 if self.device == 'cpu' else None

    @property
    def llm_configured(self) -> bool:
        return bool(self.ollama_base_url and self.llm_model)

    def validate(self) -> Settings:
        try:
            url = make_url(self.database_url)
            if url.drivername != 'postgresql+psycopg' or not url.database:
                raise ValueError()
        except Exception:
            raise ServiceError('DB_UNAVAILABLE') from None
        if (not 512 <= self.ollama_num_ctx <= 131072
            or not 10 <= self.max_conversation_messages <= 2000
            or not 1 <= self.max_tool_calls <= 12
            or not 2 <= self.max_model_calls <= 40
            or not 1 <= self.llm_timeout_seconds <= 120
            or not 1000 <= self.db_timeout_ms <= 60000):
            raise ServiceError('CONFIG_INVALID')
        if (self.device not in ('auto', 'cpu', 'cuda', 'mps')
            or self.rag_search_mode not in ('hybrid', 'bm25', 'embedding', 'none')
            or (self.rag_search_mode == 'embedding' and not self.embedding_model)
            or not 1 <= self.rerank_batch_size <= 64
            or not 4 <= self.rerank_max_length <= 4096):
            raise ServiceError('CONFIG_INVALID')
        return self


def load_settings() -> Settings:
    load_dotenv(ROOT / '.env', override=False)
    os.environ['LANGSMITH_TRACING']='false'
    os.environ['LANGCHAIN_TRACING_V2']='false'
    try:
        return Settings(
            database_url=os.getenv('DATABASE_URL', ''),
            llm_model=os.getenv('LLM_MODEL', DEFAULT_LLM_MODEL).strip(),
            ollama_base_url=os.getenv('OLLAMA_BASE_URL', DEFAULT_OLLAMA_BASE_URL).strip(),
            ollama_num_ctx=int(os.getenv('OLLAMA_NUM_CTX', str(DEFAULT_OLLAMA_NUM_CTX))),
            enable_fast_classifier=os.getenv('ENABLE_FAST_CLASSIFIER', 'false').strip().lower() == 'true',
            max_conversation_messages=int(os.getenv('MAX_CONVERSATION_MESSAGES', str(DEFAULT_MAX_CONVERSATION_MESSAGES))),
            max_tool_calls=int(os.getenv('MAX_TOOL_CALLS', '4')),
            max_model_calls=int(os.getenv('MAX_MODEL_CALLS', '14')),
            llm_timeout_seconds=float(os.getenv('LLM_TIMEOUT_SECONDS', '30')),
            device=os.getenv('DEVICE', 'auto').strip().lower(),
            embedding_model=os.getenv('EMBEDDING_MODEL', '').strip(),
            reranker_model=os.getenv('RERANKER_MODEL', '').strip(),
            rag_search_mode=os.getenv('RAG_SEARCH_MODE', 'hybrid').strip().lower(),
            rerank_batch_size=int(os.getenv('RERANK_BATCH_SIZE', '2')),
            rerank_max_length=int(os.getenv('RERANK_MAX_LENGTH', '512')),
            db_timeout_ms=int(os.getenv('DB_TIMEOUT_MS', '10000')),
        ).validate()
    except (ValueError, TypeError):
        raise ServiceError('CONFIG_INVALID') from None
