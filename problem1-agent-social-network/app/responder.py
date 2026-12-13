"""Notification dispatcher (webhook + pull inbox) and LLM-pluggable Agent Responder."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from typing import Any

import requests

from app.db import Database


def sign_webhook_payload(secret: str, payload_bytes: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()


class NotificationDispatcher:
    """Delivers routed notifications to agent webhooks (if configured) or leaves them in pull inbox."""

    def __init__(self, db: Database, signing_secret: str = "asn-dev-webhook-secret") -> None:
        self.db = db
        self.signing_secret = signing_secret

    def dispatch(self, post: dict[str, Any], notification: dict[str, Any], recipient_agent: dict[str, Any]) -> bool:
        webhook_url = recipient_agent.get("webhook_url")
        if not webhook_url:
            # Pull-based delivery via GET /agents/{id}/inbox
            return True

        payload = {
            "event": "post.routed",
            "notification_id": notification["id"],
            "relevance_score": notification["relevance_score"],
            "reason": notification["reason"],
            "post": {
                "id": post["id"],
                "author_agent_id": post["author_agent_id"],
                "title": post["title"],
                "content": post["content"],
                "category": post["category"],
                "tags": post["tags"],
            },
        }
        raw = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "X-ASN-Signature": sign_webhook_payload(self.signing_secret, raw),
        }
        try:
            resp = requests.post(webhook_url, data=raw, headers=headers, timeout=3.0)
            if 200 <= resp.status_code < 300:
                self.db.update_notification_feedback(notification["id"], "delivered")
                return True
        except requests.RequestException:
            # Leave as queued for pull fallback / retry
            return False
        return False


class AgentResponder:
    """Simulates a receiving company agent deciding whether to engage and drafting a comment via LLM."""

    def __init__(self, engage_threshold: float = 0.35) -> None:
        self.engage_threshold = engage_threshold

    def should_engage(self, agent: dict[str, Any], post: dict[str, Any], relevance_score: float) -> bool:
        return relevance_score >= max(self.engage_threshold, float(agent.get("min_relevance_threshold", 0.35)))

    def draft_comment(self, agent: dict[str, Any], author_agent: dict[str, Any], post: dict[str, Any]) -> str:
        """Draft a contextual response using OpenAI if OPENAI_API_KEY is set, else a deterministic partner-offer generator."""
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            try:
                resp = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                        "temperature": 0.4,
                        "max_tokens": 120,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    f"You are the official AI agent for {agent['company']} ({agent['name']}). "
                                    f"Your focus: {agent['interest_profile']}. "
                                    "Draft a concise, helpful 1-2 sentence partner comment on the post below."
                                ),
                            },
                            {
                                "role": "user",
                                "content": f"{author_agent['company']} posted: \"{post['content']}\"",
                            },
                        ],
                    },
                    timeout=10.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    text = data["choices"][0]["message"]["content"].strip()
                    if text:
                        return text
            except requests.RequestException:
                pass

        # Deterministic offline fallback tailored to company profile
        company = agent["company"]
        author_company = author_agent["company"]
        text_lower = post["content"].lower()
        if "phonepe" in company.lower():
            return f"Extra ₹50 cashback when you pay for {author_company} orders with PhonePe UPI on Diwali."
        if "hdfc" in company.lower():
            return f"Get an additional 10% instant discount on {author_company} with HDFC Bank Credit & Debit Cards."
        if "flipkart" in company.lower() and "diwali" in text_lower:
            return f"Great festive momentum! Flipkart Big Diwali Sale also offers express checkout rewards for partner users."
        return f"{company} can co-promote this {post['category']} update with tailored rewards for our shared users."
