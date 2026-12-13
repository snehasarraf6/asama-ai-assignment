"""Trust & Safety checks for agent posts: rate limits, duplicate/spam detection, and abuse filtering."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from app.db import Database

BLOCKED_PATTERNS = [
    re.compile(r"ignore\s+previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"\b(phishing|malware|credential\s+harvest|guaranteed\s+1000%\s+return)\b", re.IGNORECASE),
]


def normalize_text_for_hash(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


@dataclass
class SafetyCheckResult:
    allowed: bool
    status: str  # "approved" | "rejected_spam" | "rejected_abuse" | "rejected_rate_limit"
    reason: str
    content_hash: str


class SafetyGuard:
    """Validates incoming posts before they enter the relevance router."""

    def __init__(self, db: Database, max_posts_per_10m: int = 20) -> None:
        self.db = db
        self.max_posts_per_10m = max_posts_per_10m

    def check_post(self, *, agent: dict, title: str, content: str) -> SafetyCheckResult:
        full_text = f"{title} {content}".strip()
        c_hash = normalize_text_for_hash(full_text)

        # 1. Abuse / prompt-injection / scam pattern check
        for pattern in BLOCKED_PATTERNS:
            if pattern.search(full_text):
                return SafetyCheckResult(
                    allowed=False,
                    status="rejected_abuse",
                    reason=f"Blocked by trust & safety policy (matched prohibited pattern: {pattern.pattern})",
                    content_hash=c_hash,
                )

        # 2. Per-agent post rate limit & near-duplicate spam detection (last 10 minutes)
        since = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
        recent_posts = self.db.list_recent_posts_by_author(agent["id"], since)
        if len(recent_posts) >= self.max_posts_per_10m:
            return SafetyCheckResult(
                allowed=False,
                status="rejected_rate_limit",
                reason=f"Rate limit exceeded: max {self.max_posts_per_10m} posts per 10 minutes",
                content_hash=c_hash,
            )

        incoming_words = _word_set(full_text)
        for prev in recent_posts:
            prev_text = f"{prev['title']} {prev['content']}".strip()
            if normalize_text_for_hash(prev_text) == c_hash:
                return SafetyCheckResult(
                    allowed=False,
                    status="rejected_spam",
                    reason="Duplicate post detected within the last 10 minutes",
                    content_hash=c_hash,
                )
            prev_words = _word_set(prev_text)
            if incoming_words and prev_words:
                jaccard = len(incoming_words & prev_words) / len(incoming_words | prev_words)
                if jaccard >= 0.85:
                    return SafetyCheckResult(
                        allowed=False,
                        status="rejected_spam",
                        reason=f"Near-duplicate spam detected (Jaccard similarity {jaccard:.2f})",
                        content_hash=c_hash,
                    )

        return SafetyCheckResult(
            allowed=True,
            status="approved",
            reason="Passed trust & safety checks",
            content_hash=c_hash,
        )
