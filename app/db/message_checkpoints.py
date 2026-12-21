from uuid import UUID

from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from sqlalchemy import Connection

from app.services.errors import ServiceError


class MessageCheckpoints:
    def __init__(self, key: str) -> None:
        self.key = key

    def bind(self, conn: Connection) -> PostgresSaver:
        try:
            key = self.key.encode()
            if len(key) not in (16, 24, 32):
                raise ValueError()
        except ValueError:
            raise ServiceError('CONFIG_INVALID', 'message_checkpoint_key_invalid') from None
        # Use the same transaction as the message metadata.
        return PostgresSaver(
            conn.connection.driver_connection,
            serde=EncryptedSerializer.from_pycryptodome_aes(key=key),
        )

    @staticmethod
    def _config(conversation_id: UUID, message_id: UUID) -> dict:
        return {'configurable': {
            'thread_id': f'messages:{conversation_id}',
            'checkpoint_ns': str(message_id),
        }}

    def save(
        self, saver: PostgresSaver, conversation_id: UUID, message_id: UUID, content: str,
    ) -> None:
        checkpoint = empty_checkpoint()
        # PostgresSaver inlines strings in JSONB. A mapping goes through the encrypted serializer.
        checkpoint['channel_values'] = {'message': {'content': content}}
        checkpoint['channel_versions'] = {'message': checkpoint['id']}
        saver.put(
            self._config(conversation_id, message_id), checkpoint, {},
            checkpoint['channel_versions'],
        )

    def load(self, saver: PostgresSaver, conversation_id: UUID, message_id: UUID) -> str | None:
        try:
            checkpoint = saver.get(self._config(conversation_id, message_id))
        except ValueError:
            raise ServiceError('DB_UNAVAILABLE', 'message_checkpoint_decryption_failed') from None
        if checkpoint is None:
            return None
        return checkpoint['channel_values']['message']['content']
