"""Post-composition quality, policy, and grounding validator."""

from __future__ import annotations

import re
from typing import Any, Optional

from store import normalize_text

# Raw URL pattern (Meta WhatsApp templates reject inline URLs; api-call-examples F.4 penalizes -3)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

# Internal snake_case tokens that should never leak to a merchant or customer
INTERNAL_JARGON = (
    "stale_posts",
    "ctr_below_peer_median",
    "high_risk_adult_cohort",
    "perf_dip_severe",
    "renewal_due_soon",
    "dormant_with_vera",
    "winback_eligible",
    "trial_ending_soon",
    "ipl_eligible_locality",
    "seasonal_dip_apr_may",
    "above_peer_ctr",
    "above_peer_calls",
    "no_active_offers",
    "delivery_not_set_up",
    "lapsed_soft",
    "lapsed_hard",
    "merchant_on_behalf",
    "suppression_key",
    "active_planning_intent",
    "review_theme_emerged",
    "curious_ask_due",
    "category_seasonal",
    "placeholder",
    "m_00",
    "c_00",
    "trg_0",
)

# Valid CTA enum values
VALID_CTAS = {"binary_yes_no", "binary_confirm_cancel", "multi_choice_slot", "open_ended", "none"}

# Common overclaim / taboo defaults if category omits them
DEFAULT_TABOOS = ("guaranteed", "miracle", "100% safe", "completely cure", "best in city")

# Numbers regex for grounding check against LLM outputs
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def sanitize_body(body: str) -> str:
    """Clean whitespace, strip accidental inline URLs, and normalize typography."""
    text = (body or "").strip()
    text = URL_RE.sub("", text)
    # Remove wrapping quotes if LLM returned quoted message
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].strip()
    # Collapse excessive spaces while preserving intentional line breaks
    lines = [" ".join(line.split()) for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def validate_message(
    body: str,
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    previous_bodies: Optional[set[str]] = None,
    strict_grounding: bool = False,
) -> tuple[bool, list[str]]:
    """Validate a composed message against challenge rubric and safety constraints.

    Returns (is_valid, list_of_issues).
    """
    issues: list[str] = []
    text = (body or "").strip()
    lower = text.lower()

    if not text:
        issues.append("empty_body")
        return False, issues

    if len(text) < 25:
        issues.append("body_too_short")

    if URL_RE.search(text):
        issues.append("contains_url")

    # Taboo vocabulary check
    cat_taboos = (category.get("voice") or {}).get("vocab_taboo") or (category.get("voice") or {}).get("taboos") or []
    for taboo in list(cat_taboos) + list(DEFAULT_TABOOS):
        clean_taboo = taboo.split("(")[0].strip().lower()
        if clean_taboo and len(clean_taboo) >= 4 and clean_taboo in lower:
            # Allow honest negation like "no guaranteed" or "without guaranteed"
            if f"no {clean_taboo}" in lower or f"not {clean_taboo}" in lower:
                continue
            issues.append(f"taboo_word:{clean_taboo}")

    # Internal jargon leak check
    for jargon in INTERNAL_JARGON:
        if jargon in lower:
            issues.append(f"internal_jargon:{jargon}")

    # Double doctor prefix
    if "dr. dr." in lower or "dr dr " in lower:
        issues.append("duplicate_dr_prefix")

    # Anti-repetition check
    if previous_bodies and normalize_text(text) in previous_bodies:
        issues.append("duplicate_body")

    # Generic preamble anti-pattern
    if any(p in lower for p in ("i hope you're doing well", "hope this message finds you", "i am reaching out today")):
        issues.append("generic_preamble")

    # Grounding check (primarily for optional LLM-generated outputs)
    if strict_grounding:
        context_blob = f"{category} {merchant} {trigger} {customer or ''}"
        allowed_nums = set(NUMBER_RE.findall(context_blob.replace(",", "")))
        # Always allow harmless small conversational time/step anchors
        allowed_nums.update({"1", "2", "3", "4", "5", "6", "7", "10", "15", "20", "30", "45", "48", "60", "90", "24"})
        for num in NUMBER_RE.findall(text.replace(",", "")):
            if num not in allowed_nums and not num.startswith("0"):
                # Allow rounded percentages derived from decimals like 0.62 -> 62 or 0.021 -> 2.1
                derived_ok = False
                for raw in allowed_nums:
                    try:
                        val = float(raw)
                        if abs(val * 100 - float(num)) <= 0.6 or abs(val * 1000 - float(num)) <= 1:
                            derived_ok = True
                            break
                    except ValueError:
                        continue
                if not derived_ok:
                    issues.append(f"ungrounded_number:{num}")

    return len(issues) == 0, issues


def ensure_cta(cta: str) -> str:
    return cta if cta in VALID_CTAS else "open_ended"
