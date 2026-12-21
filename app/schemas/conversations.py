from typing import Annotated
from uuid import UUID
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field, StringConstraints


class ConversationChannel(StrEnum):
    TEXT = 'TEXT'
    VOICE = 'VOICE'
    PHONE = 'PHONE'


class ConversationStatus(StrEnum):
    ACTIVE = 'ACTIVE'
    WAITING = 'WAITING'
    TRANSFERRED = 'TRANSFERRED'
    COMPLETED = 'COMPLETED'
    ABANDONED = 'ABANDONED'
    FAILED = 'FAILED'


# Requests #
class ConversationTitleUpdate(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ConversationTopic(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


class ConversationPagination(BaseModel):
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


# Response #
class ConversationListItem(BaseModel):
    id: UUID
    title: str | None


class ConversationListEntry(ConversationListItem):
    status: ConversationStatus
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    items: list[ConversationListEntry]
    total: int
    limit: int
    offset: int


class ConversationDetailItem(BaseModel):
    id: UUID
    title: str | None
    channel: ConversationChannel
    status: ConversationStatus
    summary: str | None
    created_at: datetime
    updated_at: datetime
    ended_at: datetime | None
    deleted_at: datetime | None
