from collections.abc import Callable

from langchain_ollama import ChatOllama

from app.agent import AgentService
from app.core.settings import Settings, load_settings, ROOT
from app.db.connection import Database
from app.db.repository import Repository
from app.core.models import make_model
from app.core.preflight import HealthStatus, preflight
from app.rag.tools.hybrid import HybridWelfareSearch
from app.repositories.welfares import WelfareRepository
from app.services.intent_service import IntentService
from app.services.sessions import SessionService, WriteScope as SessionWriteScope
from app.services.conversations import ConversationService, WriteScope as ConversationWriteScope
from app.repositories.sessions import SessionRepository
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.services.messages import MessageService
from app.services.welfares import WelfareService

# FastAPI가 첫 요청에서 런타임을 생성하고 프로세스 안에서 재사용한다.
class Runtime:
    def __init__(
        self,
        settings: Settings | None = None,
        repo: Repository | None = None,
        model_factory: Callable[[], ChatOllama] | None = None,
        *,
        rag_service: object | None = None,
        intent_service: IntentService | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.db: Database | None = None
        if repo is None:
            self.db = Database(self.settings)
            repo = Repository(self.db)
        self.repo = repo
        self.model_factory: Callable[[], ChatOllama] = model_factory or (
            lambda: make_model(self.settings)
        )
        self.intent_service = intent_service or IntentService(self.settings)
        self.welfares = (
            None
            if self.db is None
            else WelfareService(
                WelfareRepository(self.db),
                self.settings,
                hybrid=(
                    HybridWelfareSearch(self.db, self.settings)
                    if self.settings.rag_search_mode != 'none'
                    else None
                ),
            )
        )

        self.agent = AgentService(
            self.settings,
            self.repo,
            rag_service or self.welfares,
            self.model_factory,
            intent_service=self.intent_service,
        )
        self.sessions = None if self.db is None else SessionService(
            SessionRepository(self.db, SessionWriteScope.load(ROOT / 'outputs' / 'write_scope.txt')),
            self.settings,
        )
        self.conversations = None if self.db is None else ConversationService(
            ConversationRepository(self.db, ConversationWriteScope.load(ROOT / 'outputs' / 'write_scope.txt')),
            self.settings,
        )
        self.messages = None if self.db is None else MessageService(MessageRepository(self.db, self.settings.langgraph_aes_key), self.agent)

    def health(self) -> HealthStatus:
        # Health Check는 실제 모델 로드나 유료 API 호출이 아니다.
        return preflight(self.settings, self.repo)

    def close(self) -> None:
        if self.db:
            self.db.close()
