"""Thread-safe in-memory state store for Vera's HTTP API."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional

VALID_SCOPES = {"category", "merchant", "customer", "trigger"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def normalize_text(text: str) -> str:
    return " ".join((text or "").lower().strip().split())


class StateStore:
    """Stores versioned contexts, conversations, suppression keys, and merchant reply history."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.started_at = time.time()
        self._contexts: dict[tuple[str, str], dict[str, Any]] = {}
        self._suppression_keys: set[str] = set()
        self._conversations: dict[str, dict[str, Any]] = {}
        self._merchant_opted_out: set[str] = set()
        self._merchant_auto_replies: dict[str, dict[str, int]] = {}  # merchant_id -> {norm_msg: count}
        self._merchant_auto_total: dict[str, int] = {}  # merchant_id -> total auto-replies seen
        self._digest_baseline_ids: dict[str, set[str]] = {}  # category_slug -> initial digest ids
        self._pushed_history: list[dict[str, Any]] = []

    def teardown(self) -> None:
        """Wipe all stored context and conversation state (per POST /v1/teardown)."""
        with self._lock:
            self._contexts.clear()
            self._suppression_keys.clear()
            self._conversations.clear()
            self._merchant_opted_out.clear()
            self._merchant_auto_replies.clear()
            self._merchant_auto_total.clear()
            self._digest_baseline_ids.clear()
            self._pushed_history.clear()

    def uptime_seconds(self) -> int:
        return int(time.time() - self.started_at)

    def context_counts(self) -> dict[str, int]:
        counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
        with self._lock:
            for (scope, _), _ in self._contexts.items():
                if scope in counts:
                    counts[scope] += 1
        return counts

    def put_context(
        self,
        scope: str,
        context_id: str,
        version: int,
        payload: dict[str, Any],
        delivered_at: str = "",
    ) -> tuple[bool, dict[str, Any], int]:
        """Atomically store a versioned context.

        Returns (accepted, response_dict, http_status).
        Re-posting same or lower version returns HTTP 409 stale_version.
        """
        if scope not in VALID_SCOPES:
            return (
                False,
                {
                    "accepted": False,
                    "reason": "invalid_scope",
                    "details": f"scope must be one of {sorted(VALID_SCOPES)}, got '{scope}'",
                },
                400,
            )

        with self._lock:
            key = (scope, context_id)
            cur = self._contexts.get(key)
            if cur is not None and cur["version"] >= version:
                return (
                    False,
                    {
                        "accepted": False,
                        "reason": "stale_version",
                        "current_version": cur["version"],
                    },
                    409,
                )

            # Track initial digest IDs for category contexts so later versions highlight fresh items
            if scope == "category":
                digest_ids = {d.get("id") for d in (payload.get("digest") or []) if d.get("id")}
                if context_id not in self._digest_baseline_ids:
                    self._digest_baseline_ids[context_id] = set(digest_ids)

            stored_at = utc_now_iso()
            self._contexts[key] = {
                "version": version,
                "payload": payload,
                "delivered_at": delivered_at,
                "stored_at": stored_at,
                "previous_payload": cur["payload"] if cur else None,
            }
            self._pushed_history.append(
                {"scope": scope, "context_id": context_id, "version": version, "stored_at": stored_at}
            )
            return (
                True,
                {
                    "accepted": True,
                    "ack_id": f"ack_{context_id}_v{version}",
                    "stored_at": stored_at,
                },
                200,
            )

    def get_context(self, scope: str, context_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            entry = self._contexts.get((scope, context_id))
            return entry["payload"] if entry else None

    def get_context_meta(self, scope: str, context_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            return self._contexts.get((scope, context_id))

    def get_new_digest_items(self, category_slug: str) -> list[dict[str, Any]]:
        """Return digest items added AFTER version 1 of this category context."""
        with self._lock:
            entry = self._contexts.get(("category", category_slug))
            if not entry or entry["version"] <= 1:
                return []
            baseline = self._digest_baseline_ids.get(category_slug, set())
            return [
                item
                for item in (entry["payload"].get("digest") or [])
                if item.get("id") and item.get("id") not in baseline
            ]

    def is_suppressed(self, key: str) -> bool:
        if not key:
            return False
        with self._lock:
            return key in self._suppression_keys

    def mark_suppressed(self, key: str) -> None:
        if key:
            with self._lock:
                self._suppression_keys.add(key)

    def is_merchant_opted_out(self, merchant_id: Optional[str]) -> bool:
        if not merchant_id:
            return False
        with self._lock:
            return merchant_id in self._merchant_opted_out

    def opt_out_merchant(self, merchant_id: Optional[str]) -> None:
        if merchant_id:
            with self._lock:
                self._merchant_opted_out.add(merchant_id)

    def ensure_conversation(
        self,
        conversation_id: str,
        merchant_id: Optional[str] = None,
        customer_id: Optional[str] = None,
        trigger_id: Optional[str] = None,
        send_as: str = "vera",
        topic: str = "",
        initial_body: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv is None:
                conv = {
                    "conversation_id": conversation_id,
                    "merchant_id": merchant_id,
                    "customer_id": customer_id,
                    "trigger_id": trigger_id,
                    "send_as": send_as,
                    "topic": topic,
                    "status": "active",
                    "turns": [],
                    "sent_bodies_norm": set(),
                    "auto_reply_count": 0,
                    "unanswered_count": 0,
                    "last_intent": "initial",
                    "language": "en",
                    "stage": "opened",  # opened | qualifying | action | waiting | ended
                }
                self._conversations[conversation_id] = conv
            if initial_body:
                conv["turns"].append({"from": send_as, "body": initial_body, "ts": utc_now_iso()})
                conv["sent_bodies_norm"].add(normalize_text(initial_body))
            return conv

    def get_conversation(self, conversation_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            return self._conversations.get(conversation_id)

    def record_auto_reply(self, merchant_id: Optional[str], conv_id: str, message: str) -> tuple[int, int]:
        """Increment both per-conversation and per-merchant auto-reply counts.

        Returns (conv_count, merchant_count_for_this_msg).
        """
        norm = normalize_text(message)
        with self._lock:
            conv = self._conversations.get(conv_id)
            conv_count = 0
            if conv is not None:
                conv["auto_reply_count"] = conv.get("auto_reply_count", 0) + 1
                conv_count = conv["auto_reply_count"]

            mid = merchant_id or "__unknown__"
            msg_map = self._merchant_auto_replies.setdefault(mid, {})
            msg_map[norm] = msg_map.get(norm, 0) + 1
            self._merchant_auto_total[mid] = self._merchant_auto_total.get(mid, 0) + 1
            return conv_count, msg_map[norm]

    def reset_auto_reply_count(self, merchant_id: Optional[str], conv_id: str) -> None:
        with self._lock:
            conv = self._conversations.get(conv_id)
            if conv is not None:
                conv["auto_reply_count"] = 0
            mid = merchant_id or "__unknown__"
            self._merchant_auto_replies.pop(mid, None)
            self._merchant_auto_total.pop(mid, None)

    def has_sent_body(self, conversation_id: str, body: str) -> bool:
        norm = normalize_text(body)
        with self._lock:
            conv = self._conversations.get(conversation_id)
            return bool(conv and norm in conv.get("sent_bodies_norm", set()))

    def record_turn(
        self,
        conversation_id: str,
        speaker: str,
        body: str,
        intent: Optional[str] = None,
        stage: Optional[str] = None,
        status: Optional[str] = None,
        language: Optional[str] = None,
    ) -> None:
        with self._lock:
            conv = self.ensure_conversation(conversation_id)
            conv["turns"].append({"from": speaker, "body": body, "ts": utc_now_iso()})
            if speaker in ("vera", "merchant_on_behalf", "bot"):
                conv["sent_bodies_norm"].add(normalize_text(body))
            if intent:
                conv["last_intent"] = intent
            if stage:
                conv["stage"] = stage
            if status:
                conv["status"] = status
            if language:
                conv["language"] = language

    def active_conversation_exists(self, merchant_id: str, trigger_id: str) -> bool:
        with self._lock:
            for conv in self._conversations.values():
                if conv.get("merchant_id") == merchant_id and conv.get("trigger_id") == trigger_id:
                    return True
            return False
