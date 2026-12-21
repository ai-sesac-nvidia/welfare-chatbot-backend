"""B-03: SQLAlchemy Connection을 짧은 read-only transaction으로 사용."""
from collections.abc import Iterator
from contextlib import contextmanager
from psycopg import Error as PostgresError
from sqlalchemy import Connection, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from app.core.settings import Settings
from app.services.errors import ServiceError


# [DB Process] Python 프로세스와 PostgreSQL은 분리된다. 연결 객체와 트랜잭션의 수명을 관리한다.
class Database:
    def __init__(self, settings: Settings) -> None:
        self.engine = create_engine(settings.database_url, pool_pre_ping=True,
            connect_args={'connect_timeout':5, 'options': f'-c default_transaction_read_only=on -c statement_timeout={settings.db_timeout_ms}'}, hide_parameters=True)
    @contextmanager
    def read(self) -> Iterator[Connection]:
        try:
            with self.engine.connect() as conn, conn.begin():
                # 세션 기본값 외에도 트랜잭션을 명시적으로 읽기 전용으로 강제.
                conn.execute(text('SET TRANSACTION READ ONLY'))
                yield conn
        except (SQLAlchemyError, PostgresError):
            raise ServiceError('DB_UNAVAILABLE') from None
    @contextmanager
    def write(self) -> Iterator[Connection]:
        # Day33: 일반 CRUD 전용 쓰기 트랜잭션. 기존 read()와 session 기본 READ ONLY는 그대로 유지.
        try:
            with self.engine.connect() as conn, conn.begin():
                conn.execute(text('SET TRANSACTION READ WRITE'))
                yield conn  # 정상 종료 commit, 예외 발생 rollback
        except (SQLAlchemyError, PostgresError) as exc:
            # SQL/DB 접속 정보는 노출하지 않고 SQLSTATE와 오류 종류만 기록한다.
            state=getattr(getattr(exc,'orig',exc),'sqlstate',None)
            info={'db_error_type':type(exc).__name__}
            if isinstance(state,str) and len(state)==5 and state.isalnum():info['sqlstate']=state
            raise ServiceError('DB_UNAVAILABLE','report_write_failed',diagnostic=info) from None
    def close(self) -> None:
        self.engine.dispose()
