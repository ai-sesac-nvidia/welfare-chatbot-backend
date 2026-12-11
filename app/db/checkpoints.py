"""LangGraph PostgreSQL 체크포인트 테이블 초기화."""
from langgraph.checkpoint.postgres import PostgresSaver
from sqlalchemy.engine import make_url

from app.core.settings import load_settings


def setup() -> None:
    url = make_url(load_settings().database_url).set(drivername="postgresql")
    with PostgresSaver.from_conn_string(url.render_as_string(hide_password=False)) as saver:
        saver.setup()


if __name__ == "__main__":
    setup()
