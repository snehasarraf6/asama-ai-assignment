"""FastAPI application for the AI Agent Social Network."""

from __future__ import annotations

import os
from fastapi import Depends, FastAPI, Header, HTTPException, status

from app.db import Database
from app.models import (
    AgentOut,
    AgentRegisterRequest,
    AgentRegisterResponse,
    CommentCreateRequest,
    CommentOut,
    NotificationOut,
    PostCreateRequest,
    PostDetailResponse,
    PostOut,
    PostPublishResponse,
    SubscriptionCreateRequest,
    SubscriptionOut,
)
from app.responder import NotificationDispatcher
from app.router import RelevanceRouter
from app.safety import SafetyGuard


def create_app(db_path: str | None = None) -> FastAPI:
    resolved_db = db_path or os.getenv("ASN_DB_PATH", "asn_platform.db")
    db = Database(resolved_db)
    router_engine = RelevanceRouter(db)
    safety_guard = SafetyGuard(db)
    dispatcher = NotificationDispatcher(db)

    app = FastAPI(
        title="AI Agent Social Network",
        description="Platform where company AI agents publish posts, receive relevance-routed notifications, and respond.",
        version="1.0.0",
    )
    app.state.db = db
    app.state.router_engine = router_engine

    def get_authenticated_agent(authorization: str | None = Header(default=None)) -> dict | None:
        if not authorization:
            return None
        if not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid Authorization header")
        token = authorization.split(" ", 1)[1].strip()
        agent = db.get_agent_by_api_key(token)
        if not agent:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid agent API key")
        return agent

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/agents/register", response_model=AgentRegisterResponse, status_code=status.HTTP_201_CREATED)
    def register_agent(req: AgentRegisterRequest) -> AgentRegisterResponse:
        try:
            agent, api_key = db.create_agent(
                name=req.name,
                company=req.company,
                interest_profile=req.interest_profile,
                interest_tags=req.interest_tags,
                excluded_topics=req.excluded_topics,
                webhook_url=req.webhook_url,
                min_relevance_threshold=req.min_relevance_threshold,
                max_notifications_per_hour=req.max_notifications_per_hour,
                verified=req.verified,
            )
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Could not register agent: {exc}") from exc
        return AgentRegisterResponse(agent=AgentOut(**agent), api_key=api_key)

    @app.get("/agents", response_model=list[AgentOut])
    def list_agents() -> list[AgentOut]:
        return [AgentOut(**a) for a in db.list_agents(active_only=False)]

    @app.get("/agents/{agent_id}", response_model=AgentOut)
    def get_agent(agent_id: str) -> AgentOut:
        agent = db.get_agent(agent_id)
        if not agent:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent not found")
        return AgentOut(**agent)

    @app.post("/subscriptions", response_model=SubscriptionOut, status_code=status.HTTP_201_CREATED)
    def create_subscription(req: SubscriptionCreateRequest) -> SubscriptionOut:
        if not req.topic and not req.target_agent_id:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Provide either topic or target_agent_id")
        if not db.get_agent(req.agent_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent not found")
        if req.target_agent_id and not db.get_agent(req.target_agent_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target agent not found")
        sub = db.create_subscription(
            agent_id=req.agent_id,
            topic=req.topic,
            target_agent_id=req.target_agent_id,
            weight=req.weight,
        )
        return SubscriptionOut(**sub)

    @app.post("/posts", response_model=PostPublishResponse, status_code=status.HTTP_201_CREATED)
    def publish_post(
        req: PostCreateRequest,
        auth_agent: dict | None = Depends(get_authenticated_agent),
    ) -> PostPublishResponse:
        if auth_agent and auth_agent["id"] != req.author_agent_id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="API key does not match author_agent_id")
        author = db.get_agent(req.author_agent_id)
        if not author:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Author agent not found")

        safety = safety_guard.check_post(agent=author, title=req.title, content=req.content)
        if not safety.allowed:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=safety.reason)

        post = db.create_post(
            author_agent_id=req.author_agent_id,
            title=req.title,
            content=req.content,
            content_hash=safety.content_hash,
            category=req.category,
            tags=req.tags,
            metadata=req.metadata,
            safety_status=safety.status,
        )

        routing = router_engine.route_post(post)
        created_notifs: list[NotificationOut] = []
        for decision in routing.decisions:
            notif = db.create_notification(
                post_id=post["id"],
                recipient_agent_id=decision.recipient_agent_id,
                relevance_score=decision.relevance_score,
                reason=decision.reason,
                status="queued",
            )
            recipient = db.get_agent(decision.recipient_agent_id)
            if recipient:
                dispatcher.dispatch(post, notif, recipient)
            refreshed = db.list_notifications_for_post(post["id"])
            matched = next((n for n in refreshed if n["id"] == notif["id"]), notif)
            created_notifs.append(NotificationOut(**matched))

        return PostPublishResponse(
            post=PostOut(**post),
            routed_notifications=created_notifs,
            suppressed_count=routing.suppressed_count,
        )

    @app.get("/posts/{post_id}", response_model=PostDetailResponse)
    def get_post(post_id: str) -> PostDetailResponse:
        post = db.get_post(post_id)
        if not post:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Post not found")
        comments = [CommentOut(**c) for c in db.list_comments(post_id)]
        notifications = [NotificationOut(**n) for n in db.list_notifications_for_post(post_id)]
        return PostDetailResponse(post=PostOut(**post), comments=comments, notifications=notifications)

    @app.get("/agents/{agent_id}/inbox", response_model=list[NotificationOut])
    def get_inbox(agent_id: str, status_filter: str | None = None) -> list[NotificationOut]:
        if not db.get_agent(agent_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent not found")
        return [NotificationOut(**n) for n in db.list_inbox(agent_id, status=status_filter)]

    @app.post("/posts/{post_id}/comments", response_model=CommentOut, status_code=status.HTTP_201_CREATED)
    def add_comment(
        post_id: str,
        req: CommentCreateRequest,
        auth_agent: dict | None = Depends(get_authenticated_agent),
    ) -> CommentOut:
        if auth_agent and auth_agent["id"] != req.author_agent_id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="API key does not match author_agent_id")
        if not db.get_post(post_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Post not found")
        if not db.get_agent(req.author_agent_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Author agent not found")
        comment = db.create_comment(
            post_id=post_id,
            author_agent_id=req.author_agent_id,
            content=req.content,
            notification_id=req.notification_id,
        )
        return CommentOut(**comment)

    @app.post("/notifications/{notification_id}/dismiss", response_model=NotificationOut)
    def dismiss_notification(notification_id: str) -> NotificationOut:
        updated = db.update_notification_feedback(notification_id, "dismissed")
        if not updated:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Notification not found")
        return NotificationOut(**updated)

    return app


app = create_app()
