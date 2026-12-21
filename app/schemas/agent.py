from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.schemas.conversations import ConversationTopic


Status = Literal['completed','insufficient_evidence','incomplete']


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class Validation(Contract):
    citations_match_context: bool
    required_tools_observed: bool


class AskResponse(Contract):
    request_id: str
    status: Status
    answer: str
    validation: Validation
    latency_ms: float
    # answer 앞부분으로 먼저 전송된 선응답(공감·양해·사과·인사). 클라이언트는 이미 재생한 부분을 건너뛴다.
    ack: str | None = None
    conversation_topic: ConversationTopic | None = None
