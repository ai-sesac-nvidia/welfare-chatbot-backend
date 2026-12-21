from datetime import datetime
from uuid import UUID

from sqlalchemy import CheckConstraint, UniqueConstraint, DateTime, Uuid, text, VARCHAR, ForeignKey, BigInteger, Index
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        UniqueConstraint("conversation_id", "sequence_no", name="uq_messages_conversation_sequence"),
        CheckConstraint("role IN ('USER', 'ASSISTANT', 'SYSTEM', 'TOOL', 'AGENT')", name="chk_messages_role"),
        CheckConstraint("modality IN ('TEXT', 'VOICE', 'MULTIMODAL')", name="chk_messages_modality"),
        CheckConstraint("status IN ('PENDING', 'PROCESSING', 'COMPLETED', 'FAILED', 'CANCELLED')", name="chk_messages_status"),
        CheckConstraint("sequence_no >= 0", name="chk_messages_sequence_no"),
        CheckConstraint("parent_message_id <> id", name="chk_messages_parent"),
        CheckConstraint("deleted_at >= created_at", name="chk_messages_deleted_at"),
        Index("idx_messages_parent", "parent_message_id")
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=text("gen_random_uuid()"))
    conversation_id: Mapped[UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    parent_message_id: Mapped[UUID | None] = mapped_column(ForeignKey("messages.id", ondelete="SET NULL"))
    role: Mapped[str] = mapped_column(VARCHAR(20), nullable=False)
    modality: Mapped[str] = mapped_column(VARCHAR(20), nullable=False, server_default='TEXT')
    sequence_no: Mapped[int] = mapped_column(BigInteger, nullable=False)
    status: Mapped[str] = mapped_column(VARCHAR(20), nullable=False, server_default='PENDING')
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=text("now()"), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=text("now()"), nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
