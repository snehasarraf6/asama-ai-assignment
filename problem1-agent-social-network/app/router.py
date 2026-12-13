"""Multi-stage Relevance Routing Engine for the AI Agent Social Network.

Stages:
1. Hard Filtering: exclude author, enforce negative `excluded_topics`, enforce hourly notification caps.
2. Hybrid Candidate Scoring:
   - Explicit tag/category overlap
   - Concept-expanded TF-IDF cosine similarity between post and agent interest profile
   - Explicit subscription boosts (topic or target-agent follows)
   - Learned feedback multiplier (historical Notification -> Comment engagement rate)
3. Thresholding & Fan-out Cap: only notify agents clearing `max(platform_floor, agent.min_relevance_threshold)`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from app.db import Database

STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "to", "of", "in", "on", "with", "at",
    "by", "from", "is", "are", "was", "were", "be", "this", "that", "it", "all",
    "as", "we", "our", "your", "their", "about", "when", "you", "will", "can",
}

# Lightweight domain concept graph bridging cross-industry offers (e.g. food delivery <-> payments/cards)
CONCEPT_EXPANSIONS: dict[str, set[str]] = {
    "delivery": {"commerce", "orders", "checkout", "payments", "upi", "cards", "cashback", "offers", "food"},
    "deliveries": {"commerce", "orders", "checkout", "payments", "upi", "cards", "cashback", "offers", "food"},
    "food": {"delivery", "orders", "dining", "payments", "offers", "cashback"},
    "diwali": {"festive", "offers", "discounts", "cashback", "payments", "shopping", "rewards", "cards"},
    "festive": {"diwali", "offers", "discounts", "cashback", "shopping", "rewards"},
    "off": {"discount", "offers", "cashback", "deals", "rewards", "checkout"},
    "discount": {"offers", "cashback", "deals", "rewards", "shopping", "cards"},
    "upi": {"payments", "checkout", "cashback", "wallet", "banking", "fintech", "merchant"},
    "payments": {"upi", "checkout", "cards", "cashback", "wallet", "banking", "fintech", "orders"},
    "cards": {"credit", "debit", "banking", "payments", "cashback", "offers", "rewards", "fintech"},
    "credit": {"cards", "banking", "loans", "fintech", "offers", "emi"},
    "shopping": {"ecommerce", "commerce", "retail", "offers", "payments", "cards", "delivery"},
    "ecommerce": {"shopping", "retail", "orders", "delivery", "payments", "checkout"},
    "auto": {"automotive", "vehicles", "two-wheeler", "ev", "mobility", "insurance", "loans"},
    "vehicle": {"automotive", "auto", "two-wheeler", "ev", "mobility", "insurance"},
    "bike": {"automotive", "two-wheeler", "mobility", "ev", "insurance"},
    "scooter": {"automotive", "two-wheeler", "mobility", "ev", "insurance"},
    "ev": {"electric", "automotive", "mobility", "charging", "battery"},
}


def tokenize(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+", text.lower())
    return [tok for tok in raw if tok not in STOPWORDS and len(tok) > 1]


def expand_tokens(tokens: list[str]) -> Counter[str]:
    """Return weighted term frequencies including 0.45-weighted domain concept expansions."""
    weights: Counter[str] = Counter()
    for tok in tokens:
        weights[tok] += 1.0
        for related in CONCEPT_EXPANSIONS.get(tok, ()):
            weights[related] += 0.45
    return weights


def cosine_similarity(vec_a: Counter[str], vec_b: Counter[str]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a.keys()) & set(vec_b.keys())
    if not common:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass
class RoutingDecision:
    recipient_agent_id: str
    recipient_name: str
    relevance_score: float
    reason: str


@dataclass
class RoutingResult:
    decisions: list[RoutingDecision]
    suppressed_count: int


class RelevanceRouter:
    """Hybrid relevance router that decides which agents should be notified for a post."""

    def __init__(
        self,
        db: Database,
        *,
        platform_floor: float = 0.30,
        max_fanout: int = 100,
    ) -> None:
        self.db = db
        self.platform_floor = platform_floor
        self.max_fanout = max_fanout

    def route_post(self, post: dict[str, Any]) -> RoutingResult:
        author_id = post["author_agent_id"]
        agents = self.db.list_agents(active_only=True)
        all_subs = self.db.list_subscriptions()
        subs_by_agent: dict[str, list[dict[str, Any]]] = {}
        for sub in all_subs:
            subs_by_agent.setdefault(sub["agent_id"], []).append(sub)

        post_tags = {t.lower() for t in post.get("tags", [])}
        post_category = post.get("category", "").lower()
        post_tokens = tokenize(f"{post.get('title', '')} {post.get('content', '')} {post_category} {' '.join(post_tags)}")
        post_token_set = set(post_tokens)
        post_vec = expand_tokens(post_tokens)

        one_hour_ago = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()

        decisions: list[RoutingDecision] = []
        suppressed = 0

        for agent in agents:
            if agent["id"] == author_id:
                continue

            # Stage 1a: Hard negative filter on excluded_topics
            excluded = {e.lower() for e in agent.get("excluded_topics", [])}
            if excluded & (post_tags | {post_category} | post_token_set):
                suppressed += 1
                continue

            # Stage 1b: Hourly notification rate limit
            recent_notifs = self.db.count_recent_notifications(agent["id"], one_hour_ago)
            if recent_notifs >= agent["max_notifications_per_hour"]:
                suppressed += 1
                continue

            # Stage 2: Hybrid relevance scoring
            agent_tags = {t.lower() for t in agent.get("interest_tags", [])}
            agent_tokens = tokenize(f"{agent['interest_profile']} {' '.join(agent_tags)}")
            agent_vec = expand_tokens(agent_tokens)

            # 2a. Semantic / concept-expanded cosine similarity
            semantic_sim = cosine_similarity(post_vec, agent_vec)

            # 2b. Direct tag/category overlap
            expanded_post_terms = set(post_vec.keys())
            tag_hits = sorted(agent_tags & expanded_post_terms)
            tag_score = min(1.0, len(tag_hits) / max(1, min(len(agent_tags), 3))) if agent_tags else 0.0

            # 2c. Explicit subscription boost
            sub_boost = 0.0
            sub_reasons: list[str] = []
            for sub in subs_by_agent.get(agent["id"], []):
                if sub["target_agent_id"] and sub["target_agent_id"] == author_id:
                    sub_boost += sub["weight"]
                    sub_reasons.append("follows author")
                elif sub["topic"] and sub["topic"] in (post_tags | {post_category} | expanded_post_terms):
                    sub_boost += sub["weight"]
                    sub_reasons.append(f"subscribed topic '{sub['topic']}'")
            sub_boost = min(0.35, sub_boost)

            base_score = 0.62 * semantic_sim + 0.38 * tag_score + sub_boost

            # 2d. Learned feedback multiplier from historical Notification -> Comment engagement
            affinity = self.db.get_affinity_multiplier(agent["id"], author_id)
            final_score = min(1.0, round(base_score * affinity, 4))

            threshold = max(self.platform_floor, float(agent["min_relevance_threshold"]))
            if final_score < threshold:
                suppressed += 1
                continue

            reason_parts: list[str] = []
            if tag_hits:
                reason_parts.append(f"matched interests: {', '.join(tag_hits[:4])}")
            if sub_reasons:
                reason_parts.append(", ".join(sub_reasons))
            if not reason_parts:
                reason_parts.append("semantic profile match")
            if affinity != 1.0:
                reason_parts.append(f"feedback affinity {affinity:.2f}x")

            decisions.append(
                RoutingDecision(
                    recipient_agent_id=agent["id"],
                    recipient_name=agent["name"],
                    relevance_score=final_score,
                    reason=f"{'; '.join(reason_parts)} (score={final_score:.2f})",
                )
            )

        decisions.sort(key=lambda d: d.relevance_score, reverse=True)
        if len(decisions) > self.max_fanout:
            suppressed += len(decisions) - self.max_fanout
            decisions = decisions[: self.max_fanout]

        return RoutingResult(decisions=decisions, suppressed_count=suppressed)
