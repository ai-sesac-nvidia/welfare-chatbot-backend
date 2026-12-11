from sqlalchemy import func, inspect, select, update
from sqlalchemy.orm import Session

from app.repositories.checkpoints import save_channels
from app.schemas.call_state import CallState
from app.models.conversation import Conversation
from app.models.session import ClientSession
from app.schemas.conversations import (
    ConversationDetailItem,
    ConversationListEntry,
    ConversationListItem,
    ConversationListResponse,
    ConversationStatus,
)


def schema_check(db):
    with db.engine.connect() as connection:
        expected = Conversation.__table__
        inspector = inspect(connection)

        if not inspector.has_table(expected.name, schema=expected.schema):
            raise RuntimeError(f"세션 테이블이 없습니다. {expected.fullname}")

        actual_columns = {
            column["name"]: column
            for column in inspector.get_columns(
                expected.name,
                schema=expected.schema,
            )
        }

        errors = []

        for column in expected.columns:
            actual = actual_columns.get(column.name)
            if actual is None:
                errors.append(f"{column.name} 컬럼 누락")
                continue

            if actual["nullable"] != column.nullable:
                errors.append(f"{column.name} NULL 허용 여부 불일치")

        actual_pk = inspector.get_pk_constraint(
            expected.name,
            schema=expected.schema,
        ).get("constrained_columns") or []

        if list(expected.primary_key.columns.keys()) != [
            expected.columns[name].key for name in actual_pk if name in expected.columns
        ] or len(actual_pk) != len(expected.primary_key.columns):
            errors.append("기본 키 컬럼 또는 순서 불일치")

        if errors:
            raise RuntimeError(", ".join(errors))


class ConversationRepository:
    def __init__(self, db, scope):
        self.db = db
        self.scope = scope

    def check_schema(self):
        return schema_check(self.db)

    def create(self, token_hash: str) -> ConversationListItem | None:
        query = select(ClientSession.id).where(
            ClientSession.token_hash == token_hash,
            ClientSession.expires_at > func.now()
        )

        with self.db.write() as conn:
            with Session(bind=conn) as session:
                session_id = session.execute(query).scalar_one_or_none()
                if session_id is None:
                    return None

                conversation = Conversation(client_session_id=session_id)
                session.add(conversation)
                session.flush()
                save_channels(conn, conversation.id, messages=[],
                              call_state=CallState(call_id=str(conversation.id)).model_dump(mode="json"))

                return ConversationListItem(id=conversation.id, title=conversation.title)

    def list_conversations(self, token_hash: str, *, limit: int, offset: int) -> ConversationListResponse:
        matching = (
            select(
                Conversation.id, Conversation.title, Conversation.status,
                Conversation.created_at, Conversation.updated_at,
            )
            .join(ClientSession, Conversation.client_session_id == ClientSession.id)
            .where(
                ClientSession.token_hash == token_hash,
                ClientSession.expires_at > func.now(),
                Conversation.deleted_at.is_(None),
            )
        )
        count_query = select(func.count()).select_from(matching.subquery())
        page_query = (
            matching.order_by(Conversation.updated_at.desc(), Conversation.id.desc())
            .limit(limit)
            .offset(offset)
        )

        with self.db.read() as conn:
            with Session(bind=conn) as session:
                total = session.execute(count_query).scalar_one()
                items = [
                    ConversationListEntry.model_validate(row)
                    for row in session.execute(page_query).mappings()
                ]
                return ConversationListResponse(items=items, total=total, limit=limit, offset=offset)

    def get(self, token_hash: str, conversation_id: str) -> ConversationDetailItem | None:
        query = (
            select(
                Conversation.id, Conversation.title,
                Conversation.channel, Conversation.status,
                Conversation.summary, Conversation.created_at,
                Conversation.updated_at, Conversation.ended_at,
                Conversation.deleted_at
            )
            .join(ClientSession, Conversation.client_session_id == ClientSession.id)
            .where(
                ClientSession.token_hash == token_hash,
                ClientSession.expires_at > func.now(),
                Conversation.id == conversation_id,
                Conversation.deleted_at.is_(None),
            )
        )

        with self.db.read() as conn:
            with Session(bind=conn) as session:
                result = session.execute(query).mappings().one_or_none()
                return ConversationDetailItem.model_validate(result) if result is not None else None

    def update_title(
        self, token_hash: str, conversation_id: str, title: str
    ) -> ConversationListItem | None:
        active_session = select(ClientSession.id).where(
            ClientSession.id == Conversation.client_session_id,
            ClientSession.token_hash == token_hash,
            ClientSession.expires_at > func.now(),
        ).exists()
        query = (
            update(Conversation)
            .where(
                Conversation.id == conversation_id,
                Conversation.deleted_at.is_(None),
                active_session,
            )
            .values(
                title=title,
                updated_at=func.now(),
            )
            .returning(Conversation.id, Conversation.title)
        )

        with self.db.write() as conn:
            with Session(bind=conn) as session:
                result = session.execute(query).mappings().one_or_none()
                if result is None:
                    return None
                return ConversationListItem.model_validate(result)


    def soft_delete(self, token_hash: str, conversation_id: str) -> bool:
        active_session = select(ClientSession.id).where(
            ClientSession.id == Conversation.client_session_id,
            ClientSession.token_hash == token_hash,
            ClientSession.expires_at > func.now(),
        ).exists()
        query = (
            update(Conversation)
            .where(
                Conversation.id == conversation_id,
                Conversation.deleted_at.is_(None),
                active_session,
            )
            .values(
                deleted_at=func.now(),
                updated_at=func.now()
            )
            .returning(Conversation.id)
        )

        with self.db.write() as conn:
            with Session(bind=conn) as session:
                return session.execute(query).scalar_one_or_none() is not None


    def close(self, token_hash: str, conversation_id: str) -> bool:
        active_session = select(ClientSession.id).where(
            ClientSession.id == Conversation.client_session_id,
            ClientSession.token_hash == token_hash,
            ClientSession.expires_at > func.now(),
        ).exists()
        query = (
            update(Conversation)
            .where(
                Conversation.id == conversation_id,
                Conversation.deleted_at.is_(None),
                Conversation.ended_at.is_(None),
                active_session,
            )
            .values(
                ended_at=func.now(),
                updated_at=func.now(),
                status=ConversationStatus.COMPLETED
            )
            .returning(Conversation.id)
        )

        with self.db.write() as conn:
            with Session(bind=conn) as session:
                return session.execute(query).scalar_one_or_none() is not None
