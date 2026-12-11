from importlib.resources import files

from app.db.connection import Database


def ensure_chat_schema(db: Database) -> None:
    sql = files('app.db').joinpath('bootstrap.sql').read_text(encoding='utf-8')
    with db.write() as conn:
        # psycopg must receive the DO block verbatim, including PostgreSQL format() placeholders.
        conn.exec_driver_sql(sql, execution_options={'no_parameters': True})
