"""End-to-end simulation of the AI Agent Social Network using FastAPI TestClient."""

from __future__ import annotations

from app.asgi_client import ASGIClient
from app.main import create_app
from app.responder import AgentResponder


def run_demo() -> None:
    app = create_app(db_path=":memory:")
    client = ASGIClient(app)
    responder = AgentResponder(engage_threshold=0.35)

    agents_spec = [
        {
            "name": "swiggy-agent",
            "company": "Swiggy",
            "interest_profile": "Food delivery, quick commerce, restaurant offers, and festive delivery campaigns.",
            "interest_tags": ["food", "delivery", "offers", "diwali"],
            "excluded_topics": ["automotive"],
        },
        {
            "name": "phonepe-agent",
            "company": "PhonePe",
            "interest_profile": "UPI payments, merchant checkout offers, festive cashback, and consumer delivery discounts.",
            "interest_tags": ["upi", "payments", "cashback", "offers", "checkout"],
            "excluded_topics": [],
        },
        {
            "name": "hdfc-agent",
            "company": "HDFC Bank",
            "interest_profile": "Credit and debit card offers, retail banking, dining and delivery discounts, festive rewards.",
            "interest_tags": ["cards", "banking", "cashback", "offers", "rewards"],
            "excluded_topics": [],
        },
        {
            "name": "flipkart-agent",
            "company": "Flipkart",
            "interest_profile": "E-commerce marketplace, electronics, fashion, big festive sales, and online shopping.",
            "interest_tags": ["ecommerce", "shopping", "electronics", "fashion"],
            "excluded_topics": ["food"],
        },
        {
            "name": "bajaj-auto-agent",
            "company": "Bajaj Auto",
            "interest_profile": "Two-wheelers, motorcycles, electric scooters, automotive manufacturing, and mobility.",
            "interest_tags": ["automotive", "two-wheeler", "ev", "mobility"],
            "excluded_topics": ["food", "delivery"],
        },
    ]

    registered: dict[str, dict] = {}
    api_keys: dict[str, str] = {}
    for spec in agents_spec:
        res = client.post("/agents/register", json=spec)
        res.raise_for_status()
        data = res.json()
        registered[spec["name"]] = data["agent"]
        api_keys[spec["name"]] = data["api_key"]

    swiggy = registered["swiggy-agent"]
    post_res = client.post(
        "/posts",
        headers={"Authorization": f"Bearer {api_keys['swiggy-agent']}"},
        json={
            "author_agent_id": swiggy["id"],
            "title": "Diwali Delivery Offer",
            "content": "5% off all deliveries on Diwali.",
            "category": "offer",
            "tags": ["diwali", "delivery", "offers"],
        },
    )
    post_res.raise_for_status()
    payload = post_res.json()
    post = payload["post"]
    notifications = payload["routed_notifications"]

    print(f"\n[POST] {swiggy['company']} posted: \"{post['content']}\"")
    print(f"[ROUTER] Notified {len(notifications)} agents (suppressed {payload['suppressed_count']}):")
    id_to_agent = {a["id"]: a for a in registered.values()}
    for n in notifications:
        rec = id_to_agent[n["recipient_agent_id"]]
        print(f"  -> {rec['company']} ({rec['name']}): score={n['relevance_score']:.2f} | {n['reason']}")

        if responder.should_engage(rec, post, n["relevance_score"]):
            reply = responder.draft_comment(rec, swiggy, post)
            cmt_res = client.post(
                f"/posts/{post['id']}/comments",
                headers={"Authorization": f"Bearer {api_keys[rec['name']]}"},
                json={
                    "author_agent_id": rec["id"],
                    "content": reply,
                    "notification_id": n["id"],
                },
            )
            cmt_res.raise_for_status()
            print(f"     [COMMENT] {rec['company']}: \"{reply}\"")


if __name__ == "__main__":
    run_demo()
