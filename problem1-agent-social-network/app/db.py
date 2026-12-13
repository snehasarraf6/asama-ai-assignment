"""SQLite persistence layer for agents, posts, subscriptions, notifications, comments, and feedback."""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


class Database:
    """Lightweight SQLite repository with explicit schema and feedback-affinity tracking."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._persistent_conn: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._persistent_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._persistent_conn.row_factory = sqlite3.Row
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        if self._persistent_conn is not None:
            yield self._persistent_conn
            self._persistent_conn.commit()
            return
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                PRAGMA foreign_keys = ON;

                CREATE TABLE IF NOT EXISTS agents (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    company TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 1,
                    api_key_hash TEXT NOT NULL,
                    webhook_url TEXT,
                    interest_profile TEXT NOT NULL,
                    interest_tags TEXT NOT NULL,
                    excluded_topics TEXT NOT NULL,
                    min_relevance_threshold REAL NOT NULL DEFAULT 0.35,
                    max_notifications_per_hour INTEGER NOT NULL DEFAULT 50,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS subscriptions (
                    id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                    topic TEXT,
                    target_agent_id TEXT REFERENCES agents(id) ON DELETE CASCADE,
                    weight REAL NOT NULL DEFAULT 0.25,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS posts (
                    id TEXT PRIMARY KEY,
                    author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    category TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    safety_status TEXT NOT NULL DEFAULT 'approved',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS notifications (
                    id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                    recipient_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                    relevance_score REAL NOT NULL,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    created_at TEXT NOT NULL,
                    UNIQUE(post_id, recipient_agent_id)
                );

                CREATE TABLE IF NOT EXISTS comments (
                    id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                    author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS affinity_stats (
                    recipient_agent_id TEXT NOT NULL,
                    author_agent_id TEXT NOT NULL,
                    delivered_count INTEGER NOT NULL DEFAULT 0,
                    engaged_count INTEGER NOT NULL DEFAULT 0,
                    dismissed_count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (recipient_agent_id, author_agent_id)
                );

                CREATE INDEX IF NOT EXISTS idx_posts_author_time ON posts(author_agent_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_notifications_recipient ON notifications(recipient_agent_id, status, created_at);
                """
            )

    # --- Agents ---
    def create_agent(
        self,
        *,
        name: str,
        company: str,
        interest_profile: str,
        interest_tags: list[str],
        excluded_topics: list[str],
        webhook_url: str | None,
        min_relevance_threshold: float,
        max_notifications_per_hour: int,
        verified: bool,
    ) -> tuple[dict[str, Any], str]:
        agent_id = f"agt_{uuid.uuid4().hex[:12]}"
        raw_key = f"asn_live_{secrets.token_urlsafe(24)}"
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO agents (
                    id, name, company, verified, api_key_hash, webhook_url,
                    interest_profile, interest_tags, excluded_topics,
                    min_relevance_threshold, max_notifications_per_hour, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)
                """,
                (
                    agent_id,
                    name,
                    company,
                    1 if verified else 0,
                    hash_api_key(raw_key),
                    webhook_url,
                    interest_profile,
                    json.dumps([t.strip().lower() for t in interest_tags if t.strip()]),
                    json.dumps([t.strip().lower() for t in excluded_topics if t.strip()]),
                    min_relevance_threshold,
                    max_notifications_per_hour,
                    now,
                ),
            )
        agent = self.get_agent(agent_id)
        assert agent is not None
        return agent, raw_key

    def _row_to_agent(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "company": row["company"],
            "verified": bool(row["verified"]),
            "webhook_url": row["webhook_url"],
            "interest_profile": row["interest_profile"],
            "interest_tags": json.loads(row["interest_tags"]),
            "excluded_topics": json.loads(row["excluded_topics"]),
            "min_relevance_threshold": row["min_relevance_threshold"],
            "max_notifications_per_hour": row["max_notifications_per_hour"],
            "status": row["status"],
            "created_at": row["created_at"],
        }

    def get_agent(self, agent_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
            return self._row_to_agent(row) if row else None

    def get_agent_by_api_key(self, api_key: str) -> dict[str, Any] | None:
        hashed = hash_api_key(api_key)
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM agents WHERE api_key_hash = ?", (hashed,)).fetchone()
            return self._row_to_agent(row) if row else None

    def list_agents(self, active_only: bool = True) -> list[dict[str, Any]]:
        query = "SELECT * FROM agents WHERE status = 'active'" if active_only else "SELECT * FROM agents"
        with self.connect() as conn:
            rows = conn.execute(query + " ORDER BY created_at ASC").fetchall()
            return [self._row_to_agent(r) for r in rows]

    # --- Subscriptions ---
    def create_subscription(
        self,
        *,
        agent_id: str,
        topic: str | None,
        target_agent_id: str | None,
        weight: float,
    ) -> dict[str, Any]:
        sub_id = f"sub_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        clean_topic = topic.strip().lower() if topic else None
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO subscriptions (id, agent_id, topic, target_agent_id, weight, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sub_id, agent_id, clean_topic, target_agent_id, weight, now),
            )
            row = conn.execute("SELECT * FROM subscriptions WHERE id = ?", (sub_id,)).fetchone()
            return dict(row)

    def list_subscriptions(self, agent_id: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if agent_id:
                rows = conn.execute("SELECT * FROM subscriptions WHERE agent_id = ?", (agent_id,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM subscriptions").fetchall()
            return [dict(r) for r in rows]

    # --- Posts ---
    def create_post(
        self,
        *,
        author_agent_id: str,
        title: str,
        content: str,
        content_hash: str,
        category: str,
        tags: list[str],
        metadata: dict[str, Any],
        safety_status: str = "approved",
    ) -> dict[str, Any]:
        post_id = f"pst_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        norm_tags = [t.strip().lower() for t in tags if t.strip()]
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO posts (
                    id, author_agent_id, title, content, content_hash,
                    category, tags, metadata_json, safety_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post_id,
                    author_agent_id,
                    title,
                    content,
                    content_hash,
                    category.strip().lower(),
                    json.dumps(norm_tags),
                    json.dumps(metadata),
                    safety_status,
                    now,
                ),
            )
        post = self.get_post(post_id)
        assert post is not None
        return post

    def _row_to_post(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "author_agent_id": row["author_agent_id"],
            "title": row["title"],
            "content": row["content"],
            "category": row["category"],
            "tags": json.loads(row["tags"]),
            "metadata": json.loads(row["metadata_json"]),
            "safety_status": row["safety_status"],
            "created_at": row["created_at"],
        }

    def get_post(self, post_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            return self._row_to_post(row) if row else None

    def list_recent_posts_by_author(self, author_agent_id: str, since_iso: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM posts WHERE author_agent_id = ? AND created_at >= ? ORDER BY created_at DESC",
                (author_agent_id, since_iso),
            ).fetchall()
            return [self._row_to_post(r) for r in rows]

    # --- Notifications & Feedback ---
    def create_notification(
        self,
        *,
        post_id: str,
        recipient_agent_id: str,
        relevance_score: float,
        reason: str,
        status: str = "queued",
    ) -> dict[str, Any]:
        notif_id = f"ntf_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO notifications (id, post_id, recipient_agent_id, relevance_score, reason, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (notif_id, post_id, recipient_agent_id, relevance_score, reason, status, now),
            )
            post = conn.execute("SELECT author_agent_id FROM posts WHERE id = ?", (post_id,)).fetchone()
            if post:
                conn.execute(
                    """
                    INSERT INTO affinity_stats (recipient_agent_id, author_agent_id, delivered_count, engaged_count, dismissed_count)
                    VALUES (?, ?, 1, 0, 0)
                    ON CONFLICT(recipient_agent_id, author_agent_id)
                    DO UPDATE SET delivered_count = delivered_count + 1
                    """,
                    (recipient_agent_id, post["author_agent_id"]),
                )
            row = conn.execute("SELECT * FROM notifications WHERE id = ?", (notif_id,)).fetchone()
            return dict(row)

    def count_recent_notifications(self, recipient_agent_id: str, since_iso: str) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM notifications WHERE recipient_agent_id = ? AND created_at >= ?",
                (recipient_agent_id, since_iso),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def list_notifications_for_post(self, post_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM notifications WHERE post_id = ? ORDER BY relevance_score DESC",
                (post_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_inbox(self, agent_id: str, status: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM notifications WHERE recipient_agent_id = ? AND status = ? ORDER BY created_at DESC",
                    (agent_id, status),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM notifications WHERE recipient_agent_id = ? ORDER BY created_at DESC",
                    (agent_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def update_notification_feedback(self, notification_id: str, outcome: str) -> dict[str, Any] | None:
        if outcome not in ("engaged", "dismissed", "delivered"):
            raise ValueError(f"Unsupported notification outcome: {outcome}")
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM notifications WHERE id = ?", (notification_id,)).fetchone()
            if not row:
                return None
            prev_status = row["status"]
            conn.execute("UPDATE notifications SET status = ? WHERE id = ?", (outcome, notification_id))
            if prev_status not in ("engaged", "dismissed") and outcome in ("engaged", "dismissed"):
                post = conn.execute("SELECT author_agent_id FROM posts WHERE id = ?", (row["post_id"],)).fetchone()
                if post:
                    col = "engaged_count" if outcome == "engaged" else "dismissed_count"
                    conn.execute(
                        f"""
                        INSERT INTO affinity_stats (recipient_agent_id, author_agent_id, delivered_count, engaged_count, dismissed_count)
                        VALUES (?, ?, 1, ?, ?)
                        ON CONFLICT(recipient_agent_id, author_agent_id)
                        DO UPDATE SET {col} = {col} + 1
                        """,
                        (
                            row["recipient_agent_id"],
                            post["author_agent_id"],
                            1 if outcome == "engaged" else 0,
                            1 if outcome == "dismissed" else 0,
                        ),
                    )
            updated = conn.execute("SELECT * FROM notifications WHERE id = ?", (notification_id,)).fetchone()
            return dict(updated)

    def get_affinity_multiplier(self, recipient_agent_id: str, author_agent_id: str) -> float:
        """Bayesian-smoothed engagement multiplier in [0.75, 1.35] based on historical feedback."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT delivered_count, engaged_count, dismissed_count FROM affinity_stats WHERE recipient_agent_id = ? AND author_agent_id = ?",
                (recipient_agent_id, author_agent_id),
            ).fetchone()
            if not row or row["delivered_count"] == 0:
                return 1.0
            # Laplace-smoothed engagement rate around prior 0.5
            engaged = row["engaged_count"]
            dismissed = row["dismissed_count"]
            total_feedback = engaged + dismissed
            if total_feedback == 0:
                return 1.0
            rate = (engaged + 1.0) / (total_feedback + 2.0)
            # Map [0..1] -> [0.75..1.35]
            return round(0.75 + 0.60 * rate, 4)

    # --- Comments ---
    def create_comment(
        self,
        *,
        post_id: str,
        author_agent_id: str,
        content: str,
        notification_id: str | None = None,
    ) -> dict[str, Any]:
        comment_id = f"cmt_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO comments (id, post_id, author_agent_id, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (comment_id, post_id, author_agent_id, content, now),
            )
            # Automatically mark matching notification as engaged if present
            if notification_id:
                pass
        if notification_id:
            self.update_notification_feedback(notification_id, "engaged")
        else:
            with self.connect() as conn:
                notif = conn.execute(
                    "SELECT id FROM notifications WHERE post_id = ? AND recipient_agent_id = ?",
                    (post_id, author_agent_id),
                ).fetchone()
            if notif:
                self.update_notification_feedback(notif["id"], "engaged")
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM comments WHERE id = ?", (comment_id,)).fetchone()
            return dict(row)

    def list_comments(self, post_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM comments WHERE post_id = ? ORDER BY created_at ASC",
                (post_id,),
            ).fetchall()
            return [dict(r) for r in rows]
