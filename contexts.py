"""Typed dataclasses and safe context-extraction helpers for Vera's 4-context framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ComposedMessage:
    body: str
    cta: str  # binary_yes_no | binary_confirm_cancel | multi_choice_slot | open_ended | none
    send_as: str  # "vera" | "merchant_on_behalf"
    suppression_key: str
    rationale: str
    template_name: str = "vera_contextual_v1"
    template_params: list[str] = field(default_factory=list)
    conversation_id: str = ""
    merchant_id: str = ""
    customer_id: Optional[str] = None
    trigger_id: str = ""

    def to_compose_dict(self) -> dict[str, Any]:
        """Minimal 5-key contract required by bot.compose()."""
        return {
            "body": self.body,
            "cta": self.cta,
            "send_as": self.send_as,
            "suppression_key": self.suppression_key,
            "rationale": self.rationale,
        }

    def to_tick_action(self) -> dict[str, Any]:
        """Full action dict required by POST /v1/tick."""
        return {
            "conversation_id": self.conversation_id,
            "merchant_id": self.merchant_id,
            "customer_id": self.customer_id,
            "send_as": self.send_as,
            "trigger_id": self.trigger_id,
            "template_name": self.template_name,
            "template_params": self.template_params,
            "body": self.body,
            "cta": self.cta,
            "suppression_key": self.suppression_key,
            "rationale": self.rationale,
        }


def clean_first_name(merchant: dict[str, Any]) -> str:
    """Return merchant owner's first name without duplicate honorifics."""
    identity = merchant.get("identity") or {}
    slug = (merchant.get("category_slug") or "").lower()
    raw = (identity.get("owner_first_name") or "").strip()
    if raw:
        stripped = raw
        for prefix in ("Dr. ", "Dr ", "dr. ", "dr "):
            if stripped.startswith(prefix):
                stripped = stripped[len(prefix):].strip()
                break
        first = stripped.split()[0] if stripped else raw
        if slug == "dentists":
            return f"Dr. {first}"
        return first
    name = (identity.get("name") or "team").strip()
    if slug == "dentists" and name.lower().startswith("dr."):
        parts = name.split()
        if len(parts) >= 2:
            cleaned = parts[1].replace("'s", "").rstrip(",.")
            return f"Dr. {cleaned}"
    return name


def plain_first_name(merchant: dict[str, Any]) -> str:
    """Return owner first name without 'Dr.' prefix for phrases like 'Dr. Meera'."""
    name = clean_first_name(merchant)
    for prefix in ("Dr. ", "Dr "):
        if name.startswith(prefix):
            return name[len(prefix):].strip()
    return name


def business_name(merchant: dict[str, Any]) -> str:
    return ((merchant.get("identity") or {}).get("name") or "your business").strip()


def locality_name(merchant: dict[str, Any]) -> str:
    identity = merchant.get("identity") or {}
    return (identity.get("locality") or identity.get("city") or "your area").strip()


def city_name(merchant: dict[str, Any]) -> str:
    return ((merchant.get("identity") or {}).get("city") or "").strip()


def prefers_hinglish(merchant: dict[str, Any], customer: Optional[dict[str, Any]] = None) -> bool:
    """Detect whether Hindi-English code-mix fits the recipient."""
    if customer is not None:
        pref = ((customer.get("identity") or {}).get("language_pref") or "").lower()
        return any(tok in pref for tok in ("hi", "hindi", "hinglish", "mix"))
    langs = [str(x).lower() for x in ((merchant.get("identity") or {}).get("languages") or [])]
    # Use light, natural Hinglish only when Hindi is explicitly listed and customer isn't English-only
    return "hi" in langs


def customer_lang_mode(customer: dict[str, Any]) -> str:
    pref = ((customer.get("identity") or {}).get("language_pref") or "en").lower()
    if pref in ("hi", "hindi"):
        return "hi"
    if "hi" in pref:
        return "hi-en"
    if "te" in pref:
        return "te-en"
    if "kn" in pref:
        return "kn-en"
    if "ta" in pref:
        return "ta-en"
    return "en"


def is_senior_customer(customer: dict[str, Any]) -> bool:
    identity = customer.get("identity") or {}
    if identity.get("senior_citizen"):
        return True
    age_band = str(identity.get("age_band") or "")
    return any(b in age_band for b in ("65", "70", "75", "60-"))


def find_digest_item(category: dict[str, Any], item_id: Optional[str] = None, kind: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Find a digest item by exact ID, then by kind (preferring newest/last), else latest overall."""
    digest = category.get("digest") or []
    if not digest:
        return None
    if item_id:
        for item in digest:
            if item.get("id") == item_id:
                return item
    if kind:
        matches = [item for item in digest if item.get("kind") == kind]
        if matches:
            return matches[-1]
    return digest[-1]


def find_newest_digest_item(category: dict[str, Any], known_ids: Optional[set[str]] = None) -> Optional[dict[str, Any]]:
    """Return a newly injected digest item if present, useful for adaptive context injection."""
    digest = category.get("digest") or []
    if not digest:
        return None
    if known_ids is not None:
        fresh = [d for d in digest if d.get("id") not in known_ids]
        if fresh:
            return fresh[-1]
    return digest[-1]


def active_offers(merchant: dict[str, Any]) -> list[dict[str, Any]]:
    return [o for o in (merchant.get("offers") or []) if o.get("status") == "active" and o.get("title")]


def expired_offers(merchant: dict[str, Any]) -> list[dict[str, Any]]:
    return [o for o in (merchant.get("offers") or []) if o.get("status") == "expired" and o.get("title")]


def catalog_offers(category: dict[str, Any]) -> list[dict[str, Any]]:
    """Prefer service_at_price or free_service/free_addon over raw percentage discounts."""
    offers = category.get("offer_catalog") or []
    preferred = [o for o in offers if o.get("type") in ("service_at_price", "free_service", "free_trial", "free_addon", "bogo")]
    return preferred if preferred else offers


def pct_str(val: Optional[float], signed: bool = True) -> str:
    if val is None:
        return ""
    pct = round(val * 100)
    if signed and pct > 0:
        return f"+{pct}%"
    return f"{pct}%"


def format_inr(amount: Any) -> str:
    try:
        n = int(float(amount))
        s = str(abs(n))
        if len(s) > 3:
            head, tail = s[:-3], s[-3:]
            groups = []
            while len(head) > 2:
                groups.insert(0, head[-2:])
                head = head[:-2]
            if head:
                groups.insert(0, head)
            formatted = ",".join(groups) + "," + tail
        else:
            formatted = s
        return f"-₹{formatted}" if n < 0 else f"₹{formatted}"
    except (TypeError, ValueError):
        return f"₹{amount}"


def has_consent(customer: Optional[dict[str, Any]]) -> bool:
    if not customer:
        return True
    prefs = customer.get("preferences") or {}
    consent = customer.get("consent") or {}
    if prefs.get("reminder_opt_in") is False and not consent.get("scope"):
        return False
    return True


def humanize_signal(signal: str) -> str:
    """Convert raw signal flags like 'stale_posts:22d' into natural language."""
    if ":" in signal:
        key, val = signal.split(":", 1)
    else:
        key, val = signal, ""
    mapping = {
        "stale_posts": f"no Google post in {val}" if val else "no recent Google posts",
        "ctr_below_peer_median": "click-through rate below nearby peers",
        "unverified_gbp": "Google profile still unverified",
        "renewal_due_soon": f"plan renewal coming up in {val}" if val else "plan renewal coming up soon",
        "trial_ending_soon": "trial wrapping up soon",
        "no_active_offers": "no live offer pinned on your profile",
        "perf_dip_severe": "sharp dip in profile calls this week",
        "above_peer_ctr": "click-through rate ahead of local peers",
        "above_peer_calls": "call volume ahead of local peers",
        "high_risk_adult_cohort": "high-risk adult patient group",
        "seasonal_dip_apr_may": "normal April–June seasonal slowdown",
        "delivery_not_set_up": "home delivery not switched on yet",
        "no_recent_post": "no recent Google update",
    }
    return mapping.get(key, key.replace("_", " "))
