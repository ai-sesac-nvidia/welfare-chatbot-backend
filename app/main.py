"""python -m app.main 또는 uvicorn app.main:app."""
from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError, ResponseValidationError
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from app.api.conversations import router as conversation_router
from app.api.messages import router as message_router
from app.api.sessions import router as session_router
from app.core.preflight import HealthStatus
from app.services.errors import ServiceError, log_request_error

if TYPE_CHECKING:
    from app.core.runtime import Runtime


class ChatbotApp(FastAPI):
    get_runtime: Callable[[], Runtime]


def _create_runtime() -> Runtime:
    from app.core.runtime import Runtime

    return Runtime()


def create_app(runtime_factory: Callable[[], Runtime] | None = None) -> ChatbotApp:
    factory = _create_runtime if runtime_factory is None else runtime_factory
    holder: dict[str, Runtime] = {}
    lock = Lock()

    def get_runtime() -> Runtime:
        with lock:
            if 'runtime' not in holder:
                holder['runtime'] = factory()
            return holder['runtime']

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            runtime = get_runtime()
            if db := getattr(runtime, 'db', None):
                from app.db.bootstrap import ensure_chat_schema

                ensure_chat_schema(db)
            yield
        finally:
            if 'runtime' in holder:
                runtime = holder.pop('runtime')
                try:
                    if messages := getattr(runtime, 'messages', None):
                        await messages.shutdown()
                finally:
                    runtime.close()

    app = ChatbotApp(title='Chatbot', version='1.3', lifespan=lifespan)
    app.get_runtime = get_runtime
    app.state.get_runtime = get_runtime
    app.include_router(session_router)
    app.include_router(conversation_router)
    app.include_router(message_router)

    @app.exception_handler(ServiceError)
    async def known(request,exc):
        log_request_error(request, exc, exc.http_status)
        return JSONResponse(status_code=exc.http_status,content=exc.envelope())
    @app.exception_handler(RequestValidationError)
    async def invalid(request,exc):
        log_request_error(request, exc, 422)
        return JSONResponse(status_code=422,content=ServiceError('VALIDATION_ERROR').envelope())
    @app.exception_handler(ResponseValidationError)
    async def invalid_response(request,exc):
        log_request_error(request, exc, 500)
        return JSONResponse(status_code=500,content=ServiceError('OUTPUT_CONTRACT_ERROR','response_schema').envelope())
    @app.middleware('http')
    async def safe_unexpected_error(request,call_next):
        # 일반 Exception 처리기만으로는 ASGI 서버가 원본 traceback을 기록할 수 있다.
        # 현재의 비스트리밍 HTTP API에서는 여기에서 예외를 종료하고 안전한 종류만 기록한다.
        try:
            return await call_next(request)
        except Exception as exc:
            log_request_error(request, exc, 500)
            return JSONResponse(status_code=500,content=ServiceError('INTERNAL_ERROR','internal_error').envelope())
    @app.get('/health', response_model=None)
    def health() -> HealthStatus:
        return app.get_runtime().health()
    static_dir = Path(__file__).resolve().parent / 'static'
    if (static_dir / 'index.html').is_file():
        app.mount('/static', StaticFiles(directory=static_dir), name='static')

        @app.get('/', include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(static_dir / 'index.html')

    return app


app = create_app()


def main() -> None:
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000,access_log=False)


if __name__ == '__main__':
    main()
