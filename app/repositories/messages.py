from __future__ import annotations

from uuid import UUID, uuid4

from sqlalchemy import func, select, update

from app.repositories.checkpoints import load_channels, save_channels
from app.db.connection import Database
from app.models.conversation import Conversation
from app.models.session import ClientSession
from app.schemas.call_state import CallState
from app.schemas.conversations import ConversationStatus
from app.schemas.messages import MessageResponse, MessageRole, MessageStatus
from app.services.errors import ServiceError


_IN_PROGRESS = (MessageStatus.PENDING, MessageStatus.PROCESSING)


def _messages(conn, conversation_id):
    channels = load_channels(conn, conversation_id)
    if 'messages' not in channels:
        raise ServiceError('DB_UNAVAILABLE', 'chat_migration_required')
    return channels['messages']


def _find(messages, message_id):
    return next((m for m in messages if m['id'] == str(message_id) and not m.get('deleted_at')), None)


def _new_message(role, content, sequence, status, parent=None):
    return dict(id=str(uuid4()), role=role.value, content=content, sequence_no=sequence,
                status=status.value, parent_message_id=parent)


class MessageRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def list(self, conversation_id: UUID) -> list[MessageResponse]:
        with self.db.read() as conn:
            return [MessageResponse.model_validate(m) for m in _messages(conn, conversation_id)
                    if not m.get('deleted_at')]

    def get(self, conversation_id: UUID, message_id: UUID) -> MessageResponse | None:
        with self.db.read() as conn:
            message = _find(_messages(conn, conversation_id), message_id)
            return MessageResponse.model_validate(message) if message else None

    def start(self, conversation_id: UUID, token_hash: str, content: str | None,
              regenerate_id: UUID | None) -> tuple[MessageResponse, MessageResponse]:
        query = (select(Conversation.status, Conversation.ended_at)
                 .join(ClientSession, ClientSession.id == Conversation.client_session_id)
                 .where(Conversation.id == conversation_id, Conversation.deleted_at.is_(None),
                        ClientSession.token_hash == token_hash, ClientSession.expires_at > func.now(),
                        ClientSession.revoked_at.is_(None))
                 .with_for_update(of=Conversation))
        with self.db.write() as conn:
            conversation = conn.execute(query).one_or_none()
            if conversation is None:
                raise ServiceError('CONVERSATION_NOT_FOUND')
            if conversation.status != ConversationStatus.ACTIVE or conversation.ended_at is not None:
                raise ServiceError('MESSAGE_CONFLICT', 'conversation_inactive')
            messages = _messages(conn, conversation_id)
            if any(m['status'] in _IN_PROGRESS and not m.get('deleted_at') for m in messages):
                raise ServiceError('MESSAGE_CONFLICT', 'generation_in_progress')

            sequence = messages[-1]['sequence_no'] + 1 if messages else 1
            if regenerate_id is None:
                user = _new_message(MessageRole.USER, content, sequence, MessageStatus.COMPLETED)
                messages.append(user)
                sequence += 1
            else:
                original = _find(messages, regenerate_id)
                user = _find(messages, original['parent_message_id']) if original and original['role'] == MessageRole.ASSISTANT else None
                if not user or user['role'] != MessageRole.USER:
                    raise ServiceError('MESSAGE_NOT_FOUND')

            assistant = _new_message(MessageRole.ASSISTANT, None, sequence, MessageStatus.PENDING, user['id'])
            messages.append(assistant)
            save_channels(conn, conversation_id, messages=messages)
            self._touch(conn, conversation_id)
            return MessageResponse.model_validate(user), MessageResponse.model_validate(assistant)

    @staticmethod
    def _touch(conn, conversation_id):
        conn.execute(update(Conversation).where(Conversation.id == conversation_id).values(updated_at=func.now()))

    def call_state(self, conversation_id: UUID) -> CallState | None:
        with self.db.read() as conn:
            data = load_channels(conn, conversation_id).get('call_state')
            return CallState.model_validate(data) if data is not None else None

    def history(self, conversation_id: UUID, before: int) -> list[tuple[str, str]]:
        with self.db.read() as conn:
            messages = [m for m in _messages(conn, conversation_id) if not m.get('deleted_at')
                        and m['status'] == MessageStatus.COMPLETED]
        answers = {m['parent_message_id']: m['content'] for m in messages if m['role'] == MessageRole.ASSISTANT}
        turns = []
        for m in messages:
            if m['role'] == MessageRole.USER and m['sequence_no'] < before and m['content'] and answers.get(m['id']):
                turns.extend([('user', m['content']), ('assistant', answers[m['id']])])
        return turns

    def transition(self, conversation_id: UUID, message_id: UUID, status: MessageStatus,
                   content: str | None = None, call_state: CallState | None = None) -> MessageResponse | None:
        allowed = {
            MessageStatus.PROCESSING: (MessageStatus.PENDING,),
            MessageStatus.COMPLETED: (MessageStatus.PROCESSING,),
            MessageStatus.FAILED: (MessageStatus.PROCESSING,),
            MessageStatus.CANCELLED: _IN_PROGRESS,
        }[status]
        with self.db.write() as conn:
            conn.execute(select(Conversation.id).where(Conversation.id == conversation_id).with_for_update())
            messages = _messages(conn, conversation_id)
            message = _find(messages, message_id)
            if not message or message['role'] != MessageRole.ASSISTANT or message['status'] not in allowed:
                return None
            message.update(status=status.value, content=content)
            changes = {'messages': messages}
            if status == MessageStatus.COMPLETED:
                self._touch(conn, conversation_id)
                if call_state is not None:
                    changes['call_state'] = call_state.model_dump(mode='json')
            save_channels(conn, conversation_id, **changes)
            return MessageResponse.model_validate(message)
