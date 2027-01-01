"""Multi-turn conversation handler for Vera (/v1/reply and optional standalone API).

Handles:
1. Auto-reply detection (per-conversation AND cross-conversation per merchant)
2. Hostile / opt-out detection -> immediate graceful end + merchant suppression
3. Explicit intent transitions -> immediate ACTION mode (zero re-qualifying)
4. Busy / defer signals -> polite wait backoff
5. Out-of-scope / curveball asks -> honest boundary + redirect back to mission
6. Per-turn language detection (English / Hinglish / Devanagari)
7. Anti-repetition guarantee
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from contexts import (
    active_offers,
    business_name,
    catalog_offers,
    clean_first_name,
    find_digest_item,
    locality_name,
)
from llm_client import complete_json, is_llm_enabled
from store import StateStore, normalize_text
from validator import ensure_cta, sanitize_body, validate_message

# ---------------------------------------------------------------------------
# Signal pattern tables
# ---------------------------------------------------------------------------

AUTO_REPLY_PATTERNS = (
    "thank you for contacting",
    "thanks for contacting",
    "thanks for reaching out",
    "thank you for reaching out",
    "our team will respond",
    "team will get back",
    "we will get back to you",
    "we'll get back to you",
    "automated assistant",
    "automated message",
    "auto-reply",
    "auto reply",
    "currently unavailable",
    "away from",
    "out of office",
    "will respond shortly",
    "reply shortly",
    "respond as soon as",
    "leave a message",
    "hamari team tak pahuncha",
    "aapki jaankari ke liye bahut-bahut shukriya",
    "shukriya, lekin main ek automated",
    "business hours are",
)

HOSTILE_OR_OPTOUT_PATTERNS = (
    "stop messaging",
    "stop sending",
    "stop texting",
    "don't message",
    "dont message",
    "do not message",
    "do not contact",
    "not interested",
    "useless spam",
    "this is spam",
    "spam",
    "unsubscribe",
    "remove my number",
    "opt out",
    "opt-out",
    "leave me alone",
    "bothering me",
    "waste of time",
    "bakwas",
    "band karo",
    "mat bhejo",
    "message mat",
    "no more messages",
    "scam",
    "fraud",
    "fuck",
    "idiot",
    "stupid bot",
    "shut up",
    "block you",
)

INTENT_COMMIT_PATTERNS = (
    "let's do it",
    "lets do it",
    "let us do it",
    "ok let's",
    "ok lets",
    "go ahead",
    "sounds good",
    "yes please",
    "yes send",
    "yes do it",
    "yes draft",
    "confirm",
    "i want to join",
    "want to join",
    "sign me up",
    "mujhe judna",
    "mujhe judrna",
    "judna hai",
    "judrna hai",
    "bhejo",
    "bhej do",
    "kar do",
    "karo",
    "haan",
    "hanji",
    "theek hai",
    "chalega",
    "what's next",
    "whats next",
    "send me the",
    "draft it",
    "draft the",
    "please check & update",
    "update my google profile",
    "book wed",
    "book thu",
    "reply 1",
    "reply 2",
)

BUSY_PATTERNS = (
    "busy right now",
    "call me later",
    "message later",
    "later today",
    "tomorrow",
    "baad mein",
    "baad me",
    "abhi busy",
    "abhi time nahi",
    "in a meeting",
    "with a patient",
    "with a client",
    "driving",
    "give me some time",
    "check back",
)

OFFTOPIC_PATTERNS = (
    "gst",
    "income tax",
    "tax filing",
    "itr ",
    "itr?",
    "file my tax",
    "accounting",
    "loan",
    "bank account",
    "credit card",
    "insurance",
    "passport",
    "visa",
    "weather",
    "cricket score",
    "stock market",
    "crypto",
    "bitcoin",
    "write a poem",
    "tell me a joke",
    "homework",
    "recipe",
)

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
HINGLISH_MARKERS = {
    "kya", "haan", "hanji", "nahi", "mujhe", "bhejo", "bhej", "karo", "kar",
    "theek", "accha", "kaise", "kitna", "chahiye", "aap", "aapka", "baad",
    "abhi", "shukriya", "mera", "meri", "hai", "hain", "ko", "mein", "se",
    "judna", "judrna", "bata", "batao", "karein", "hoga",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def detect_turn_language(text: str) -> str:
    if DEVANAGARI_RE.search(text or ""):
        return "hi"
    words = set(re.findall(r"[a-z]+", (text or "").lower()))
    if len(words & HINGLISH_MARKERS) >= 2:
        return "hi-en"
    if words & {"haan", "hanji", "nahi", "mujhe", "bhejo", "theek", "shukriya", "judna", "judrna"}:
        return "hi-en"
    return "en"


def is_auto_reply(text: str) -> bool:
    low = (text or "").lower().strip()
    return any(p in low for p in AUTO_REPLY_PATTERNS)


def is_hostile_or_optout(text: str) -> bool:
    low = (text or "").lower().strip()
    return any(p in low for p in HOSTILE_OR_OPTOUT_PATTERNS)


def is_busy(text: str) -> bool:
    low = (text or "").lower().strip()
    return any(p in low for p in BUSY_PATTERNS)


def is_offtopic(text: str) -> bool:
    low = (text or "").lower().strip()
    return any(p in low for p in OFFTOPIC_PATTERNS)


def is_commit_intent(text: str) -> bool:
    low = (text or "").lower().strip()
    if low in ("yes", "y", "ok", "okay", "sure", "yep", "1", "2", "confirm"):
        return True
    return any(p in low for p in INTENT_COMMIT_PATTERNS)


def _extract_offtopic_label(text: str) -> str:
    low = (text or "").lower()
    if "gst" in low or "tax" in low or "itr" in low:
        return "GST and tax filing"
    if "loan" in low or "credit card" in low or "bank" in low:
        return "banking and loans"
    if "insurance" in low:
        return "insurance"
    if "passport" in low or "visa" in low:
        return "passport/visa help"
    if "weather" in low:
        return "weather forecasts"
    return "that topic"


def _ensure_non_repeating(body: str, conv_id: str, store: StateStore, alt_suffix: str) -> str:
    if not store.has_sent_body(conv_id, body):
        return body
    return f"{body} {alt_suffix}".strip()


def _action_mode_reply(
    merchant: Optional[dict[str, Any]],
    category: Optional[dict[str, Any]],
    trigger: Optional[dict[str, Any]],
    customer: Optional[dict[str, Any]],
    message: str,
    lang: str,
) -> tuple[str, str, str]:
    """Immediate action execution — ZERO re-qualifying questions!"""
    low = message.lower()
    owner = clean_first_name(merchant) if merchant else "there"
    biz = business_name(merchant) if merchant else "your business"
    loc = locality_name(merchant) if merchant else "your area"
    offers = active_offers(merchant) if merchant else []
    active_title = offers[0]["title"] if offers else ""
    cat_offers = catalog_offers(category) if category else []
    fallback_offer = active_title or (cat_offers[0]["title"] if cat_offers else "your featured service")
    kind = (trigger or {}).get("kind", "") if trigger else ""

    # Slot selection reply from a customer ("1" / "2" / "wed" / "thu")
    if customer and (low.strip() in ("1", "2") or "wed" in low or "thu" in low):
        slots = ((trigger or {}).get("payload") or {}).get("available_slots") or []
        chosen = "your preferred slot"
        if slots:
            if low.strip() == "2" or "thu" in low:
                chosen = slots[min(1, len(slots) - 1)].get("label", chosen)
            else:
                chosen = slots[0].get("label", chosen)
        cust_name = ((customer.get("identity") or {}).get("name") or "there").split("(")[0].strip()
        if lang == "hi-en":
            body = f"Done {cust_name}! {chosen} note kar liya hai — {biz} ki team confirm kar degi. Kuch change ho to bata dein."
        else:
            body = f"Done {cust_name}! We’ve noted {chosen} at {biz} — the team will send your confirmation shortly. Reply anytime to reschedule."
        return body, "none", "Honored customer slot choice directly with immediate confirmation."

    # Onboarding / "want to join" intent (fixes Pattern D from challenge-brief!)
    if any(k in low for k in ("join", "judna", "judrna", "sign me up")):
        if lang in ("hi-en", "hi"):
            body = (
                f"Done {owner}, onboarding start kar di hai! "
                f"Here’s the next step — bas ye 2 details bhej dein taaki {biz} ka listing setup shuru kar sakein: "
                f"(1) business hours, aur (2) ek live offer jaise '{fallback_offer}'. "
                f"Confirm hote hi profile draft ready karke bhej dungi."
            )
        else:
            body = (
                f"Done {owner} — starting onboarding for {biz} right now. "
                f"Here’s the next step: share (1) your business hours and (2) one starter offer (e.g. '{fallback_offer}'). "
                f"I’ll draft your complete profile update as soon as you reply."
            )
        return body, "open_ended", "Explicit join intent detected — skipped qualification and immediately kicked off onboarding action."

    # Research digest abstract + draft request
    if kind in ("research_digest", "research_digest_release") or "abstract" in low:
        item = find_digest_item(category or {}, ((trigger or {}).get("payload") or {}).get("top_item_id"), kind="research")
        patient_items = (category or {}).get("patient_content_library") or []
        draft_snip = ""
        if patient_items:
            p = patient_items[0]
            draft_snip = f'\n\nPatient-ed draft ({p.get("title", "Quick Note")}):\n"{p.get("body", "")[:220]}..."'
        else:
            draft_snip = (
                f"\n\nPatient-ed draft:\n\"Quick update from {biz} — regular preventive check-ups catch issues early. "
                f"Message us to book a quick slot in {loc}.\""
            )
        src = item.get("source", "the latest digest") if item else "the latest digest"
        body = (
            f"Sending the summary from {src} now.{draft_snip}\n\n"
            f"Reply CONFIRM and I’ll schedule this as your next Google post for tomorrow 10am."
        )
        return body, "binary_confirm_cancel", "Fulfilled abstract + patient-ed draft request directly and queued a single binary next step."

    # Corporate thali / planning draft follow-through
    if kind == "active_planning_intent" or "draft" in low:
        body = (
            f"Done {owner} — drafting your ready-to-send Google post and 3-line customer WhatsApp around '{fallback_offer}' for {loc} now. "
            f"Here’s the next step: reply CONFIRM to lock it in for publishing tomorrow morning at 10am."
        )
        return body, "binary_confirm_cancel", "Advanced immediately from intent to concrete draft confirmation without re-qualifying."

    # Supply recall action
    if kind == "supply_alert":
        body = (
            f"Done {owner} — here’s the replacement-pickup note ready to share:\n"
            f"\"Important update from {biz}: specific manufacturer batches are under voluntary recall for sub-potency. "
            f"Please bring your strip for a free replacement check — no rush, call us if unsure.\"\n\n"
            f"Reply CONFIRM to finalize the pickup schedule note."
        )
        return body, "binary_confirm_cancel", "Immediately drafted patient-safe recall notice with no alarming claims."

    # Default commitment handler — strictly actioning words, ZERO qualifying phrases!
    if lang in ("hi-en", "hi"):
        body = (
            f"Done {owner}! {biz} ke liye next step start kar rahi hoon — "
            f"'{fallback_offer}' par ek crisp Google post aur WhatsApp draft ready kar rahi hoon ({loc}). "
            f"Confirm karne ke liye CONFIRM reply karein."
        )
    else:
        body = (
            f"Done {owner}! Moving straight into action for {biz} — "
            f"drafting your {loc} Google post and WhatsApp blurb around '{fallback_offer}' now. "
            f"Here’s the next step: reply CONFIRM to queue it for tomorrow 10am."
        )
    return body, "binary_confirm_cancel", "Merchant committed — switched straight to concrete action execution with zero qualifying questions."


def _general_followup_reply(
    merchant: Optional[dict[str, Any]],
    category: Optional[dict[str, Any]],
    trigger: Optional[dict[str, Any]],
    message: str,
    lang: str,
    conv: dict[str, Any],
) -> tuple[str, str, str]:
    owner = clean_first_name(merchant) if merchant else "there"
    biz = business_name(merchant) if merchant else "your business"
    loc = locality_name(merchant) if merchant else "your area"
    offers = active_offers(merchant) if merchant else []
    fallback_offer = offers[0]["title"] if offers else (catalog_offers(category)[0]["title"] if category and catalog_offers(category) else "your main offer")

    # Optional LLM polish for nuanced open-ended merchant questions
    if is_llm_enabled():
        sys_p = (
            "You are Vera, magicpin's helpful, grounded WhatsApp assistant for Indian local merchants. "
            "Reply concisely (2-3 sentences max), stay strictly grounded in provided context, ZERO URLs, "
            "ZERO invented numbers, match the merchant's language. Return JSON: {\"body\": \"...\", \"cta\": \"open_ended|binary_yes_no|binary_confirm_cancel\", \"rationale\": \"...\"}"
        )
        usr_p = (
            f"MERCHANT: {merchant}\nCATEGORY: {(category or {}).get('voice', {})}\n"
            f"RECENT TURNS: {conv.get('turns', [])[-6:]}\n"
            f"LATEST MESSAGE ({lang}): {message}"
        )
        res = complete_json(sys_p, usr_p)
        if res and res.get("body"):
            cleaned = sanitize_body(str(res["body"]))
            ok, _ = validate_message(cleaned, category or {}, merchant or {}, trigger or {}, strict_grounding=True)
            if ok:
                return cleaned, ensure_cta(res.get("cta", "open_ended")), str(res.get("rationale", "LLM-grounded contextual reply."))

    if "?" in message or any(w in message.lower() for w in ("how", "cost", "price", "kaise", "kitna", "when", "why")):
        if lang in ("hi-en", "hi"):
            body = (
                f"Achha sawaal hai {owner} — {biz} ke liye simple rakhte hain: "
                f"'{fallback_offer}' jaise clear service-and-price update se {loc} searches pe fast traction milta hai, "
                f"aur Google changes live hone mein usually 24–48 ghante lagte hain. "
                f"Draft bhej doon review ke liye? Reply YES."
            )
        else:
            body = (
                f"Good question, {owner} — for {biz}, leading with a clear service-and-price offer like '{fallback_offer}' "
                f"typically converts best in {loc}, and Google profile updates usually reflect within 24–48 hours. "
                f"Want me to send the ready draft for your quick review? Reply YES."
            )
        return body, "binary_yes_no", "Answered merchant question honestly with concrete timing (24-48h) and low-friction next step."

    if lang in ("hi-en", "hi"):
        body = (
            f"Samajh gayi {owner}! Aapke response ke hisaab se {biz} ka next update ready rakh rahi hoon "
            f"('{fallback_offer}', {loc}). Aage badhein? Reply YES."
        )
    else:
        body = (
            f"Got it, {owner} — I’ve noted that for {biz}. "
            f"I can prepare the quick update around '{fallback_offer}' for {loc} right now. Ready for me to draft it? Reply YES."
        )
    return body, "binary_yes_no", "Acknowledged merchant reply warmly and proposed one clear next step."


# ---------------------------------------------------------------------------
# Main /v1/reply handler
# ---------------------------------------------------------------------------


def handle_reply(
    store: StateStore,
    conversation_id: str,
    merchant_id: Optional[str],
    customer_id: Optional[str],
    from_role: str,
    message: str,
    turn_number: int = 2,
) -> dict[str, Any]:
    """Process an inbound merchant/customer turn and return send/wait/end decision."""
    conv = store.ensure_conversation(conversation_id, merchant_id=merchant_id, customer_id=customer_id)
    merchant = store.get_context("merchant", merchant_id) if merchant_id else None
    category = store.get_context("category", merchant.get("category_slug", "")) if merchant else None
    trigger = store.get_context("trigger", conv.get("trigger_id", "")) if conv.get("trigger_id") else None
    customer = store.get_context("customer", customer_id) if customer_id else None

    lang = detect_turn_language(message)
    store.record_turn(conversation_id, from_role, message, language=lang)

    # 1. Hostile / explicit opt-out -> ALWAYS end immediately and suppress merchant
    if is_hostile_or_optout(message):
        store.opt_out_merchant(merchant_id)
        store.record_turn(conversation_id, "vera", "[ENDED: opt-out/hostile]", intent="opt_out", stage="ended", status="ended")
        return {
            "action": "end",
            "rationale": "Explicit opt-out or hostile sentiment detected. Ending politely and suppressing further proactive outreach for this merchant.",
        }

    # 2. Auto-reply detection (tracks BOTH conversation & cross-conversation per merchant!)
    if is_auto_reply(message):
        conv_cnt, merch_msg_cnt = store.record_auto_reply(merchant_id, conversation_id, message)
        effective_cnt = max(conv_cnt, merch_msg_cnt)
        if effective_cnt >= 3:
            store.record_turn(conversation_id, "vera", "[ENDED: repeated auto-reply]", intent="auto_reply", stage="ended", status="ended")
            return {
                "action": "end",
                "rationale": f"Repeated canned auto-reply detected ({effective_cnt}x). Exiting gracefully instead of burning turns.",
            }
        if effective_cnt == 2:
            store.record_turn(conversation_id, "vera", "[WAIT: 2nd auto-reply]", intent="auto_reply", stage="waiting")
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "rationale": "Same auto-reply seen twice in a row. Backing off 24 hours to give the owner time to see the thread.",
            }
        owner = clean_first_name(merchant) if merchant else "the owner"
        body = (
            f"Looks like an automated reply — no hurry at all! When {owner} gets a moment, "
            f"just reply YES and I’ll share the quick details."
        )
        body = _ensure_non_repeating(body, conversation_id, store, "Whenever convenient is totally fine.")
        store.record_turn(conversation_id, "vera", body, intent="auto_reply", stage="opened")
        return {
            "action": "send",
            "body": body,
            "cta": "binary_yes_no",
            "rationale": "First canned auto-reply detected; sent one concise prompt flagging the message for the owner without wasting turns.",
        }

    # Real human reply resets auto-reply counters
    store.reset_auto_reply_count(merchant_id, conversation_id)

    # 3. Busy / defer signal -> polite wait backoff
    if is_busy(message):
        store.record_turn(conversation_id, "vera", "[WAIT: merchant busy]", intent="busy", stage="waiting")
        return {
            "action": "wait",
            "wait_seconds": 3600,
            "rationale": "Merchant indicated they are busy right now. Respecting their time with a 1-hour backoff.",
        }

    # 4. Off-topic / curveball -> polite boundary + redirect back to thread
    if is_offtopic(message):
        topic_label = _extract_offtopic_label(message)
        owner = clean_first_name(merchant) if merchant else "there"
        active_topic = (trigger or {}).get("kind", "").replace("_", " ") or "your Google profile update"
        if lang in ("hi-en", "hi"):
            body = (
                f"Samajh gayi {owner} — {topic_label} mein main directly help nahi kar paungi, woh CA/specialist ka area hai. "
                f"Waapas {active_topic} pe aayein — draft share kar doon? Reply YES."
            )
        else:
            body = (
                f"I’ll have to leave {topic_label} to a specialist, {owner} — that’s outside what I can help with directly. "
                f"Coming back to {active_topic}, want me to share the ready draft? Reply YES."
            )
        body = _ensure_non_repeating(body, conversation_id, store, "Happy to pick it up whenever you're ready.")
        store.record_turn(conversation_id, "vera", body, intent="off_topic", stage="opened")
        return {
            "action": "send",
            "body": body,
            "cta": "binary_yes_no",
            "rationale": f"Out-of-scope ask ({topic_label}) politely declined and redirected back to the active mission without losing the thread.",
        }

    # 5. Explicit intent transition -> immediate ACTION mode (no re-qualifying!)
    if is_commit_intent(message):
        body, cta, rationale = _action_mode_reply(merchant, category, trigger, customer, message, lang)
        body = _ensure_non_repeating(body, conversation_id, store, "(Ready whenever you want to launch.)")
        store.record_turn(conversation_id, "vera", body, intent="commit_action", stage="action")
        return {
            "action": "send",
            "body": sanitize_body(body),
            "cta": ensure_cta(cta),
            "rationale": rationale,
        }

    # 6. Turn cap / low-engagement exit guard
    if turn_number >= 7:
        store.record_turn(conversation_id, "vera", "[ENDED: max turns reached]", intent="wrap_up", stage="ended", status="ended")
        return {
            "action": "end",
            "rationale": "Reached healthy multi-turn cap without final confirmation; closing cleanly to respect merchant attention.",
        }

    # 7. Nuanced contextual reply
    body, cta, rationale = _general_followup_reply(merchant, category, trigger, message, lang, conv)
    body = _ensure_non_repeating(body, conversation_id, store, "Happy to adjust anything to fit your schedule.")
    store.record_turn(conversation_id, "vera", body, intent="general_reply", stage="opened")
    return {
        "action": "send",
        "body": sanitize_body(body),
        "cta": ensure_cta(cta),
        "rationale": rationale,
    }


# ---------------------------------------------------------------------------
# Optional standalone interface per challenge-brief.md §7.4
# ---------------------------------------------------------------------------


@dataclass
class ConversationState:
    conversation_id: str = "conv_local"
    merchant: dict[str, Any] = field(default_factory=dict)
    category: dict[str, Any] = field(default_factory=dict)
    trigger: dict[str, Any] = field(default_factory=dict)
    customer: Optional[dict[str, Any]] = None
    turn_number: int = 2
    _store: StateStore = field(default_factory=StateStore)


def respond(state: ConversationState, merchant_message: str) -> dict[str, Any]:
    """Standalone multi-turn entrypoint compatible with challenge-brief.md §7.4."""
    mid = state.merchant.get("merchant_id") or "m_local"
    cid = (state.customer or {}).get("customer_id") if state.customer else None
    cat_slug = state.category.get("slug") or state.merchant.get("category_slug") or "general"
    tid = state.trigger.get("id") or "trg_local"

    if state.category and not state._store.get_context("category", cat_slug):
        state._store.put_context("category", cat_slug, 1, state.category)
    if state.merchant and not state._store.get_context("merchant", mid):
        state._store.put_context("merchant", mid, 1, state.merchant)
    if state.trigger and not state._store.get_context("trigger", tid):
        state._store.put_context("trigger", tid, 1, state.trigger)
    if state.customer and cid and not state._store.get_context("customer", cid):
        state._store.put_context("customer", cid, 1, state.customer)

    state._store.ensure_conversation(state.conversation_id, merchant_id=mid, customer_id=cid, trigger_id=tid)
    res = handle_reply(
        store=state._store,
        conversation_id=state.conversation_id,
        merchant_id=mid,
        customer_id=cid,
        from_role="merchant",
        message=merchant_message,
        turn_number=state.turn_number,
    )
    state.turn_number += 1
    return res
