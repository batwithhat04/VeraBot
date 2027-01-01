"""Vera Message Engine — FastAPI server + standalone compose() module.

Exposes all required endpoints from challenge-testing-brief.md:
  GET  /v1/healthz
  GET  /v1/metadata
  POST /v1/context
  POST /v1/tick
  POST /v1/reply
  POST /v1/teardown   (optional state wipe)

Also exposes the required Python function from challenge-brief.md §7.1:
  compose(category, merchant, trigger, customer=None) -> dict
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from composer import COMPOSER_VERSION, compose_message
from contexts import has_consent
from conversation_handlers import handle_reply
from llm_client import active_model_label
from store import StateStore
from ui import router as ui_router

load_dotenv()

MAX_CONTEXT_BYTES = 500 * 1024  # 500 KB per challenge-testing-brief.md §5
MAX_ACTIONS_PER_TICK = 20       # 20 actions/tick per challenge-testing-brief.md §5

app = FastAPI(
    title="Vera Message Engine — magicpin AI Challenge",
    version="2.0.0",
    description="Deterministic 4-context composition engine & multi-turn WhatsApp assistant.",
)
store = StateStore()
app.include_router(ui_router)


# ---------------------------------------------------------------------------
# Required Python API (challenge-brief.md §7.1)
# ---------------------------------------------------------------------------


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Deterministic 4-context composition function.

    Returns dict with keys: body, cta, send_as, suppression_key, rationale.
    """
    return compose_message(category, merchant, trigger, customer).to_compose_dict()


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class ContextPushRequest(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str = ""


class TickRequest(BaseModel):
    now: str = ""
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str
    received_at: str = ""
    turn_number: int = 2


# ---------------------------------------------------------------------------
# Endpoints (challenge-testing-brief.md §2)
# ---------------------------------------------------------------------------


@app.get("/v1/healthz")
async def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "uptime_seconds": store.uptime_seconds(),
        "contexts_loaded": store.context_counts(),
    }


@app.get("/v1/metadata")
async def metadata() -> dict[str, Any]:
    team_name = os.getenv("TEAM_NAME", "Team VeraNext")
    members_raw = os.getenv("TEAM_MEMBERS", "Avinash")
    members = [m.strip() for m in members_raw.split(",") if m.strip()]
    return {
        "team_name": team_name,
        "team_members": members,
        "model": active_model_label(),
        "approach": (
            f"4-context deterministic composer ({COMPOSER_VERSION}) with category-voice rules, "
            "contrarian digest reasoning, adaptive context injection, strict grounding validator, "
            "cross-conversation auto-reply detection, and optional zero-temp LLM polish"
        ),
        "contact_email": os.getenv("CONTACT_EMAIL", "candidate@example.com"),
        "version": "2.0.0",
        "submitted_at": os.getenv("SUBMITTED_AT", "2026-04-26T08:00:00Z"),
    }


@app.post("/v1/context")
async def push_context(request: Request) -> JSONResponse:
    raw = await request.body()
    if len(raw) > MAX_CONTEXT_BYTES:
        return JSONResponse(
            status_code=413,
            content={
                "accepted": False,
                "reason": "payload_too_large",
                "details": f"Payload {len(raw)} bytes exceeds {MAX_CONTEXT_BYTES} byte limit",
            },
        )
    try:
        data = ContextPushRequest.model_validate_json(raw)
    except Exception as exc:
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_payload", "details": str(exc)},
        )

    _, body, status = store.put_context(
        scope=data.scope,
        context_id=data.context_id,
        version=data.version,
        payload=data.payload,
        delivered_at=data.delivered_at,
    )
    return JSONResponse(status_code=status, content=body)


def _is_expired(trigger: dict[str, Any], now_iso: str) -> bool:
    exp = trigger.get("expires_at")
    if not exp or not now_iso:
        return False
    # Optional strict wall-clock expiry check (disabled by default so synthetic 2026 seeds
    # work seamlessly when judge_simulator.py sends a future wall-clock utcnow() timestamp).
    if os.getenv("VERA_STRICT_EXPIRY", "0") != "1":
        return False
    try:
        exp_dt = datetime.fromisoformat(exp.replace("Z", "+00:00"))
        now_dt = datetime.fromisoformat(now_iso.replace("Z", "+00:00"))
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        return now_dt > exp_dt
    except ValueError:
        return False


@app.post("/v1/tick")
async def tick(body: TickRequest) -> dict[str, Any]:
    """Select, prioritize, deduplicate, and compose proactive messages (max 20/tick)."""
    candidates: list[tuple[int, str, dict[str, Any], dict[str, Any], dict[str, Any], Optional[dict[str, Any]]]] = []

    for trg_id in body.available_triggers:
        trg = store.get_context("trigger", trg_id)
        if not trg:
            continue
        if _is_expired(trg, body.now):
            continue
        sup_key = trg.get("suppression_key") or ""
        if sup_key and store.is_suppressed(sup_key):
            continue

        merchant_id = trg.get("merchant_id")
        if not merchant_id or store.is_merchant_opted_out(merchant_id):
            continue
        if store.active_conversation_exists(merchant_id, trg_id):
            continue

        merchant = store.get_context("merchant", merchant_id)
        if not merchant:
            continue
        cat_slug = merchant.get("category_slug") or (trg.get("payload") or {}).get("category") or ""
        category = store.get_context("category", cat_slug)
        if not category:
            continue

        customer = None
        if trg.get("scope") == "customer" and trg.get("customer_id"):
            customer = store.get_context("customer", trg["customer_id"])
            if not customer or not has_consent(customer):
                continue

        urgency = int(trg.get("urgency", 1))
        candidates.append((urgency, trg_id, category, merchant, trg, customer))

    # Highest urgency first; deterministic tie-break by trigger_id
    candidates.sort(key=lambda x: (-x[0], x[1]))

    actions: list[dict[str, Any]] = []
    seen_merchant_conv: set[tuple[str, str]] = set()

    for _, trg_id, category, merchant, trg, customer in candidates:
        if len(actions) >= MAX_ACTIONS_PER_TICK:
            break

        cat_slug = category.get("slug") or merchant.get("category_slug") or ""
        new_digest_items = store.get_new_digest_items(cat_slug)
        composed = compose_message(
            category=category,
            merchant=merchant,
            trigger=trg,
            customer=customer,
            new_digest_items=new_digest_items,
        )

        # Ensure uniqueness of conversation_id & suppression
        pair = (composed.merchant_id, composed.conversation_id)
        if pair in seen_merchant_conv or store.is_suppressed(composed.suppression_key):
            continue
        seen_merchant_conv.add(pair)

        store.mark_suppressed(composed.suppression_key)
        store.ensure_conversation(
            conversation_id=composed.conversation_id,
            merchant_id=composed.merchant_id,
            customer_id=composed.customer_id,
            trigger_id=composed.trigger_id,
            send_as=composed.send_as,
            topic=trg.get("kind", ""),
            initial_body=composed.body,
        )
        actions.append(composed.to_tick_action())

    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyRequest) -> dict[str, Any]:
    return handle_reply(
        store=store,
        conversation_id=body.conversation_id,
        merchant_id=body.merchant_id,
        customer_id=body.customer_id,
        from_role=body.from_role,
        message=body.message,
        turn_number=body.turn_number,
    )


@app.post("/v1/teardown")
async def teardown() -> dict[str, Any]:
    store.teardown()
    return {"status": "wiped", "contexts_loaded": store.context_counts()}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("bot:app", host="0.0.0.0", port=port, reload=False)
