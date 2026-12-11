"""Copy legacy chat messages and retire their table in one PostgreSQL transaction."""
from sqlalchemy import inspect, select, text

from app.core.settings import load_settings
from app.db.checkpoints import setup
from app.repositories.checkpoints import load_channels, save_channels
from app.db.connection import Database
from app.db.encryption import decode_legacy_content
from app.models.conversation import Conversation


def migrate(db: Database) -> tuple[int, int]:
    with db.write() as conn:
        conn.execute(text('LOCK TABLE conversations IN SHARE ROW EXCLUSIVE MODE'))
        if not inspect(conn).has_table('messages'):
            return 0, 0
        conn.execute(text('LOCK TABLE messages IN ACCESS EXCLUSIVE MODE'))
        conversations = conn.scalars(select(Conversation.id).order_by(Conversation.id)).all()
        expected = conn.scalar(text('SELECT count(*) FROM messages'))
        migrated = 0
        for conversation_id in conversations:
            rows = conn.scalars(text("""
                SELECT to_jsonb(m) FROM messages AS m
                WHERE conversation_id = :id ORDER BY sequence_no
            """), {'id': conversation_id}).all()
            for row in rows:
                row['content'] = decode_legacy_content(row['content'])
            channels = load_channels(conn, conversation_id)
            if 'messages' not in channels:
                save_channels(conn, conversation_id, messages=rows)
            if load_channels(conn, conversation_id)['messages'] != rows:
                raise RuntimeError('체크포인트 검증 실패. 이관을 롤백합니다.')
            migrated += len(rows)
        if migrated != expected:
            raise RuntimeError('원본 메시지 수 불일치. 이관을 롤백합니다.')
        conn.execute(text('DROP TABLE messages RESTRICT'))
        return len(conversations), migrated


if __name__ == '__main__':
    setup()
    db = Database(load_settings())
    try:
        conversations, messages = migrate(db)
        print(f'이관된 대화 {conversations}개, 메시지 {messages}개')
    finally:
        db.close()
