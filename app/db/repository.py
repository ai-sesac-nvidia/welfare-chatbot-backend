"""B-03/B-05/B-10: 고정 SELECT와 bind parameter만 사용. SQL을 모델에 노출하지 않는다."""
from app.core.preflight import DatabaseStatus
from app.db.connection import Database
from sqlalchemy import text
from app.services.errors import ServiceError


# [Data Access] 읽기 전용 DB 조회. SQL Tool은 LLM이 생성한 SQL이 아니라 고정 쿼리와 bind parameter를 사용한다.
class Repository:
    def __init__(self, db: Database) -> None:
        self.db = db
    def preflight(self) -> DatabaseStatus:
        with self.db.read() as conn:
            db: str = conn.execute(text('SELECT current_database()')).scalar_one()
            if db != 'welfare_chatbot':
                raise ServiceError('DB_UNAVAILABLE')
            return {'db': 'ready', 'database': db}
