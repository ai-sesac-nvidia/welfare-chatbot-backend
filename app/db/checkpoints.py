"""대화별 상담 상태를 기존 PostgreSQL 트랜잭션에 함께 저장한다."""
from uuid import UUID

import psycopg
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.postgres import PostgresSaver
from sqlalchemy import Connection
from sqlalchemy.engine import make_url

from app.core.settings import load_settings
from app.db.encryption import encrypted_serializer
from app.services.errors import ServiceError


def _config(conversation_id: UUID):
    return {"configurable": {"thread_id": str(conversation_id), "checkpoint_ns": ""}}


def _saver(conn: Connection) -> PostgresSaver:
    return PostgresSaver(conn.connection.driver_connection, serde=encrypted_serializer())


def load_channels(conn: Connection, conversation_id: UUID) -> dict:
    try:
        checkpoint = _saver(conn).get(_config(conversation_id))
    except psycopg.Error as exc:
        raise ServiceError('DB_UNAVAILABLE', 'checkpoint_read_failed') from exc
    return checkpoint["channel_values"] if checkpoint else {}


def save_channels(conn: Connection, conversation_id: UUID, **changes) -> None:
    """Caller holds the conversation row lock until the checkpoint commits."""
    saver = _saver(conn)
    config = _config(conversation_id)
    try:
        previous = saver.get_tuple(config)
        checkpoint = empty_checkpoint()
        if previous:
            checkpoint["channel_values"].update(previous.checkpoint["channel_values"])
            checkpoint["channel_versions"].update(previous.checkpoint["channel_versions"])
        versions = {name: checkpoint["id"] for name in changes}
        checkpoint["channel_values"].update(changes)
        checkpoint["channel_versions"].update(versions)
        step = previous.metadata.get("step", 0) + 1 if previous else 0
        saver.put(previous.config if previous else config, checkpoint,
                  {"source": "update", "step": step}, versions)
    except psycopg.Error as exc:
        raise ServiceError('DB_UNAVAILABLE', 'checkpoint_write_failed') from exc


def setup() -> None:
    url = make_url(load_settings().database_url).set(drivername="postgresql")
    with PostgresSaver.from_conn_string(url.render_as_string(hide_password=False)) as saver:
        saver.setup()


if __name__ == "__main__":
    setup()
