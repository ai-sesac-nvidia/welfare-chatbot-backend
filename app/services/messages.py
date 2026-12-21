from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from typing import TYPE_CHECKING
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from app.schemas.agent import AskResponse
from app.schemas.call_state import CallState
from app.schemas.intent import extract_slots_rule, merge_slots, starts_new_search_topic
from app.schemas.messages import MessageGenerationResponse, MessageResponse, MessageStatus
from app.services.chat import sse_event
from app.services.errors import ServiceError, llm_error, safe_diagnostic
from app.services.sessions import _hash_token

if TYPE_CHECKING:
    from app.agent import AgentService
    from app.repositories.messages import MessageRepository


logger = logging.getLogger('uvicorn.error')


class MessageService:
    _MAX_CALL_STATES = 500

    def __init__(self, repo: MessageRepository, agent: AgentService) -> None:
        self.repo = repo
        self.agent = agent
        self._tasks: dict[UUID, tuple[UUID, asyncio.Task[MessageResponse]]] = {}
        # 대화 단위 누적 상태(CallState) 캐시
        # TODO(Phase 2 - DB): conversations.metadata(JSONB) 컬럼 추가 합의 후 from_metadata/to_metadata DB 영속화 연결
        self._call_states: dict[UUID, CallState] = {}

    # 대화 ID별 CallState 조회·생성 (재시작 시 DB history의 과거 user 발화에서 프로필 슬롯 자동 복원)
    def _get_or_init_call_state(
        self, conversation_id: UUID, history: list[tuple[str, str]]
    ) -> CallState:
        state = self._call_states.get(conversation_id)
        if state is None:
            if len(self._call_states) >= self._MAX_CALL_STATES:
                self._call_states.pop(next(iter(self._call_states)))
            state = CallState(call_id=str(conversation_id))
            seeded = None
            for role, text in history:
                if role == 'user' and text:
                    current = extract_slots_rule(text)
                    seeded = merge_slots(seeded, current, topic_changed=starts_new_search_topic(text, seeded, current))
            if seeded is not None:
                state.sync_slot_states(seeded, source='inferred')
            self._call_states[conversation_id] = state
        return state

    def list(self, conversation_id: UUID) -> list[MessageResponse]:
        return self.repo.list(conversation_id)

    def get(self, conversation_id: UUID, message_id: UUID) -> MessageResponse | None:
        return self.repo.get(conversation_id, message_id)

    async def generate(
        self, conversation_id: UUID, token: str, *, content: str | None = None,
        regenerate_id: UUID | None = None, call_mode: bool = False,
    ) -> MessageGenerationResponse:
        user, assistant, task = await self._start(conversation_id, token, content, regenerate_id, call_mode=call_mode)
        return await self._result(conversation_id, user, assistant, task)

    async def stream(
        self, conversation_id: UUID, token: str, *, content: str | None = None,
        regenerate_id: UUID | None = None, call_mode: bool = False,
    ) -> AsyncIterator[str]:
        queue: asyncio.Queue[str] = asyncio.Queue()
        connected = True

        def emit(event: str) -> None:
            if connected:
                queue.put_nowait(event)

        user, assistant, task = await self._start(conversation_id, token, content, regenerate_id, emit, call_mode=call_mode)

        async def events() -> AsyncIterator[str]:
            nonlocal connected
            pending: asyncio.Task[str] | None = None
            try:
                started = MessageGenerationResponse(user_message=user, assistant_message=assistant)
                yield sse_event('started', started.model_dump(mode='json'))
                while not task.done() or not queue.empty() or pending is not None:
                    if pending is None:
                        pending = asyncio.create_task(queue.get())
                    ready, _ = await asyncio.wait((pending, task), timeout=15, return_when=asyncio.FIRST_COMPLETED)
                    if pending in ready:
                        event = pending.result()
                        pending = None
                        yield event
                    elif task in ready:
                        if queue.empty():
                            break
                    else:
                        yield ': keep-alive\n\n'
                result = await self._result(conversation_id, user, assistant, task)
                name = 'cancelled' if result.assistant_message.status == MessageStatus.CANCELLED else 'done'
                yield sse_event(name, result.model_dump(mode='json'))
            except ServiceError as exc:
                yield sse_event('error', exc.envelope())
            except Exception as exc:
                logger.warning('메시지 스트림 오류 diagnostic=%s', safe_diagnostic(exc))
                yield sse_event('error', ServiceError('INTERNAL_ERROR').envelope())
            finally:
                connected = False
                if pending is not None:
                    pending.cancel()
                while not queue.empty():
                    queue.get_nowait()

        return events()

    async def _start(
        self, conversation_id: UUID, token: str, content: str | None,
        regenerate_id: UUID | None, emit: Callable[[str], None] | None = None,
        *, call_mode: bool = False,
    ) -> tuple[MessageResponse, MessageResponse, asyncio.Task[MessageResponse]]:
        user, assistant = await run_in_threadpool(
            self.repo.start, conversation_id, _hash_token(token), content, regenerate_id,
        )
        task = asyncio.create_task(self._generate(
            conversation_id, user, assistant, emit, update_topic=regenerate_id is None, call_mode=call_mode,
        ))
        self._tasks[assistant.id] = (conversation_id, task)
        task.add_done_callback(lambda finished: self._forget(assistant.id, finished))
        return user, assistant, task

    async def _result(
        self, conversation_id: UUID, user: MessageResponse,
        assistant: MessageResponse, task: asyncio.Task[MessageResponse],
    ) -> MessageGenerationResponse:
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.cancelled():
                raise
            result = await self._get_required(conversation_id, assistant.id)
        return MessageGenerationResponse(user_message=user, assistant_message=result)

    def _forget(self, message_id: UUID, task: asyncio.Task[MessageResponse]) -> None:
        self._tasks.pop(message_id, None)
        if not task.cancelled():
            task.exception()

    async def _get_required(self, conversation_id: UUID, message_id: UUID) -> MessageResponse:
        message = await run_in_threadpool(self.repo.get, conversation_id, message_id)
        if message is None:
            raise ServiceError('MESSAGE_NOT_FOUND')
        return message

    async def _generate(
        self, conversation_id: UUID, user: MessageResponse, assistant: MessageResponse,
        emit: Callable[[str], None] | None,
        *, update_topic: bool = True, call_mode: bool = False,
    ) -> MessageResponse:
        started = await run_in_threadpool(
            self.repo.transition, conversation_id, assistant.id, MessageStatus.PROCESSING,
        )
        if started is None:
            return await self._get_required(conversation_id, assistant.id)

        try:
            history = await run_in_threadpool(self.repo.history, conversation_id, user.sequence_no)
            call_state = self._get_or_init_call_state(conversation_id, history)
            response = await self._answer(user, assistant, history, call_state, emit, call_mode=call_mode)
            completed = await run_in_threadpool(
                self.repo.transition, conversation_id, assistant.id, MessageStatus.COMPLETED, response.answer,
                conversation_topic=response.conversation_topic if update_topic else None,
            )
        except Exception as exc:
            failed = await run_in_threadpool(
                self.repo.transition, conversation_id, assistant.id, MessageStatus.FAILED,
            )
            if failed is None:
                return await self._get_required(conversation_id, assistant.id)
            raise llm_error(exc) from exc
        return completed or await self._get_required(conversation_id, assistant.id)

    async def _answer(
        self, user: MessageResponse, assistant: MessageResponse, history: list[tuple[str, str]],
        call_state: CallState, emit: Callable[[str], None] | None,
        *, call_mode: bool = False,
    ) -> AskResponse:
        async with aclosing(self.agent.ask(
            user.content or '', request_id=str(assistant.id), history=history, call_state=call_state,
            call_mode=call_mode,
        )) as events:
            async for event in events:
                name, _, payload = event.partition('\ndata: ')
                if name in ('event: ack', 'event: delta') and emit is not None:
                    emit(event)
                if name == 'event: done':
                    response = AskResponse.model_validate_json(payload)
                    if response.status == 'completed':
                        return response
                    break
                if name == 'event: error':
                    break
        raise ServiceError('LLM_UNAVAILABLE', 'generation_failed')

    async def cancel(self, conversation_id: UUID, message_id: UUID) -> None:
        updated = await run_in_threadpool(
            self.repo.transition, conversation_id, message_id, MessageStatus.CANCELLED,
        )
        if updated is None:
            message = await self._get_required(conversation_id, message_id)
            if message.status == MessageStatus.CANCELLED:
                return
            raise ServiceError('MESSAGE_CONFLICT', 'message_not_generating')
        if running := self._tasks.get(message_id):
            running[1].cancel()

    async def shutdown(self) -> None:
        running = list(self._tasks.items())
        await asyncio.gather(
            *(self.cancel(conversation_id, message_id) for message_id, (conversation_id, _) in running),
            return_exceptions=True,
        )
        for _, (_, task) in running:
            task.cancel()
        await asyncio.gather(*(task for _, (_, task) in running), return_exceptions=True)
