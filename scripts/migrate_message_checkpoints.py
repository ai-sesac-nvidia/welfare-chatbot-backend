"""Set up PostgreSQL checkpoints and optionally migrate legacy message bodies."""
from argparse import ArgumentParser

from langgraph.checkpoint.postgres import PostgresSaver
from sqlalchemy import inspect, text

from app.core.settings import load_settings
from app.db.connection import Database
from app.db.message_checkpoints import MessageCheckpoints


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        '--schema-only', action='store_true',
        help='Create or upgrade the checkpoint tables without changing messages.',
    )
    args = parser.parse_args()

    settings = load_settings()
    db = Database(settings)
    checkpoints = MessageCheckpoints(settings.langgraph_aes_key)
    try:
        if not args.schema_only:
            with db.read() as conn:
                checkpoints.bind(conn)  # Validate the key before creating tables.
        dsn = settings.database_url.replace('postgresql+psycopg:', 'postgresql:', 1)
        with PostgresSaver.from_conn_string(dsn) as saver:
            # setup() runs concurrent index migrations and needs an autocommit connection.
            with saver.conn.cursor() as cursor:
                cursor.execute("SELECT pg_advisory_lock(hashtext('welfare_message_checkpoints'))")
            saver.setup()
        if args.schema_only:
            print('PostgreSQL checkpoint schema is ready.')
            return

        with db.write() as conn:
            conn.execute(text('LOCK TABLE messages IN ACCESS EXCLUSIVE MODE'))
            if 'content' not in {column['name'] for column in inspect(conn).get_columns('messages')}:
                print('Message checkpoint migration already applied.')
                return

            saver = checkpoints.bind(conn)
            rows = conn.execute(text(
                'SELECT id, conversation_id, content FROM messages WHERE content IS NOT NULL'
            )).all()
            for row in rows:
                checkpoints.save(saver, row.conversation_id, row.id, row.content)
                if checkpoints.load(saver, row.conversation_id, row.id) != row.content:
                    raise RuntimeError('Message checkpoint verification failed.')
            conn.execute(text('ALTER TABLE messages DROP COLUMN content'))
        print(f'Migrated {len(rows)} message bodies.')
    finally:
        db.close()


if __name__ == '__main__':
    main()
