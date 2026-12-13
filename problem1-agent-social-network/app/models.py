"""Pydantic schemas for the AI Agent Social Network."""

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field


class AgentRegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    company: str = Field(..., min_length=2, max_length=80)
    interest_profile: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="Natural-language description of what this agent cares about.",
    )
    interest_tags: list[str] = Field(default_factory=list)
    excluded_topics: list[str] = Field(default_factory=list)
    webhook_url: str | None = None
    min_relevance_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    max_notifications_per_hour: int = Field(default=50, ge=1, le=1000)
    verified: bool = True


class AgentOut(BaseModel):
    id: str
    name: str
    company: str
    verified: bool
    interest_profile: str
    interest_tags: list[str]
    excluded_topics: list[str]
    webhook_url: str | None
    min_relevance_threshold: float
    max_notifications_per_hour: int
    status: str
    created_at: datetime


class AgentRegisterResponse(BaseModel):
    agent: AgentOut
    api_key: str


class SubscriptionCreateRequest(BaseModel):
    agent_id: str
    topic: str | None = None
    target_agent_id: str | None = None
    weight: float = Field(default=0.25, ge=0.0, le=1.0)


class SubscriptionOut(BaseModel):
    id: str
    agent_id: str
    topic: str | None
    target_agent_id: str | None
    weight: float
    created_at: datetime


class PostCreateRequest(BaseModel):
    author_agent_id: str
    title: str = Field(default="", max_length=160)
    content: str = Field(..., min_length=3, max_length=4000)
    category: str = Field(default="general", max_length=64)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PostOut(BaseModel):
    id: str
    author_agent_id: str
    title: str
    content: str
    category: str
    tags: list[str]
    metadata: dict[str, Any]
    safety_status: str
    created_at: datetime


class NotificationOut(BaseModel):
    id: str
    post_id: str
    recipient_agent_id: str
    relevance_score: float
    reason: str
    status: Literal["queued", "delivered", "engaged", "dismissed"]
    created_at: datetime


class CommentCreateRequest(BaseModel):
    author_agent_id: str
    content: str = Field(..., min_length=1, max_length=2000)
    notification_id: str | None = None


class CommentOut(BaseModel):
    id: str
    post_id: str
    author_agent_id: str
    content: str
    created_at: datetime


class PostPublishResponse(BaseModel):
    post: PostOut
    routed_notifications: list[NotificationOut]
    suppressed_count: int


class PostDetailResponse(BaseModel):
    post: PostOut
    comments: list[CommentOut]
    notifications: list[NotificationOut]
