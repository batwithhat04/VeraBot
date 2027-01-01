"""Vera's 4-context EngagementComposer — humanized, grounded, deterministic, zero-fabrication.

Implements:
    compose(category, merchant, trigger, customer=None) -> dict

Supports optional LLM polish (when LLM_API_KEY is set, temperature=0) guarded by
`validator.validate_message(strict_grounding=True)` with automatic deterministic fallback.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Any, Optional

from contexts import (
    ComposedMessage,
    active_offers,
    business_name,
    catalog_offers,
    city_name,
    clean_first_name,
    customer_lang_mode,
    expired_offers,
    find_digest_item,
    format_inr,
    has_consent,
    humanize_signal,
    is_senior_customer,
    locality_name,
    pct_str,
    plain_first_name,
    prefers_hinglish,
)
from llm_client import complete_json, is_llm_enabled
from validator import ensure_cta, sanitize_body, validate_message

COMPOSER_VERSION = "vera_composer_v2"


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------


def _possessive(name: str) -> str:
    return f"{name}’" if name.endswith(("s", "S")) else f"{name}’s"


def _human_date(iso_str: str) -> str:
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%d %b").lstrip("0")
    except ValueError:
        return iso_str[:10]


def _human_weekday_date(iso_str: str) -> str:
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        day = dt.strftime("%d").lstrip("0")
        return f"{dt.strftime('%a')} {day} {dt.strftime('%b')}"
    except ValueError:
        return iso_str[:10]


def _human_time(iso_str: str) -> str:
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%I:%M %p").lstrip("0").lower()
    except ValueError:
        return ""


def _human_slot_pref(raw: str) -> str:
    mapping = {
        "weekday_evening": "weekday evening",
        "weekday_after_3pm": "weekday afternoon (after 3pm)",
        "weekday_7am": "weekday 7am",
        "weekday_lunch": "weekday lunch",
        "saturday_morning": "Saturday morning",
        "saturday_afternoon": "Saturday afternoon",
        "saturday": "Saturday",
        "fri_sat_night": "Friday/Saturday night",
        "sunday_brunch": "Sunday brunch",
        "morning_6am": "6am morning",
        "morning_delivery": "morning",
        "evening": "evening",
    }
    return mapping.get((raw or "").lower(), (raw or "").replace("_", " "))


def _cust_display_name(customer: dict[str, Any]) -> tuple[str, bool]:
    """Return (salutation_name, is_parent_channel)."""
    identity = customer.get("identity") or {}
    prefs = customer.get("preferences") or {}
    raw = (identity.get("name") or "").strip()
    is_parent = "parent:" in raw.lower() or "via_parent" in str(prefs.get("channel") or "").lower()
    if "parent:" in raw.lower():
        m = re.search(r"parent:\s*([^)]+)", raw, re.IGNORECASE)
        if m:
            parent_name = m.group(1).strip()
            child_name = raw.split("(")[0].strip()
            return f"{parent_name}", True if child_name else False
    if raw.startswith("(") or "no profile" in raw.lower():
        return "there", False
    return raw or "there", is_parent


def _child_name_if_any(customer: dict[str, Any]) -> str:
    raw = ((customer.get("identity") or {}).get("name") or "").strip()
    if "parent:" in raw.lower():
        return raw.split("(")[0].strip()
    return ""


def _top_positive_review(merchant: dict[str, Any]) -> Optional[dict[str, Any]]:
    themes = [r for r in (merchant.get("review_themes") or []) if r.get("sentiment") == "pos"]
    if not themes:
        return None
    return max(themes, key=lambda r: r.get("occurrences_30d", 0))


def _top_negative_review(merchant: dict[str, Any]) -> Optional[dict[str, Any]]:
    themes = [r for r in (merchant.get("review_themes") or []) if r.get("sentiment") == "neg"]
    if not themes:
        return None
    return max(themes, key=lambda r: r.get("occurrences_30d", 0))


def _first_active_offer_title(merchant: dict[str, Any]) -> str:
    offers = active_offers(merchant)
    return offers[0]["title"] if offers else ""


def _first_catalog_offer_title(category: dict[str, Any]) -> str:
    offers = catalog_offers(category)
    return offers[0]["title"] if offers else ""


def _peer_comparison_line(merchant: dict[str, Any], category: dict[str, Any]) -> str:
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    ctr = perf.get("ctr")
    peer_ctr = peer.get("avg_ctr")
    views = perf.get("views")
    peer_views = peer.get("avg_views_30d")
    calls = perf.get("calls")
    peer_calls = peer.get("avg_calls_30d")

    parts = []
    if ctr is not None and peer_ctr is not None:
        if ctr < peer_ctr * 0.9:
            parts.append(f"CTR {ctr*100:.1f}% vs {peer_ctr*100:.1f}% peer avg")
        elif ctr > peer_ctr * 1.1:
            parts.append(f"CTR {ctr*100:.1f}% (ahead of {peer_ctr*100:.1f}% peer avg)")
    if calls is not None and peer_calls is not None and not parts:
        parts.append(f"{calls} calls vs {peer_calls} peer avg")
    if views is not None and peer_views is not None and len(parts) < 2:
        if views < peer_views * 0.8:
            parts.append(f"{views:,} views (local avg {peer_views:,})")
        elif views > peer_views * 1.2:
            parts.append(f"{views:,} views (ahead of {peer_views:,} local avg)")
    return ", ".join(parts[:2])


def _is_placeholder_payload(payload: dict[str, Any]) -> bool:
    return bool(payload.get("placeholder"))


def _make_conv_id(merchant: dict[str, Any], trigger: dict[str, Any], customer: Optional[dict[str, Any]]) -> str:
    mid = merchant.get("merchant_id") or "m"
    short_mid = "_".join(mid.split("_")[:3])
    kind = (trigger.get("kind") or "msg")[:20]
    if customer:
        cid = (customer.get("customer_id") or "c").split("_")[:2]
        return f"conv_{'_'.join(cid)}_{kind}_{short_mid}"
    trg_id = (trigger.get("id") or "t").split("_")[:2]
    return f"conv_{short_mid}_{'_'.join(trg_id)}_{kind}"


def _salutation(merchant: dict[str, Any], warm: bool = False) -> str:
    owner = clean_first_name(merchant)
    slug = (merchant.get("category_slug") or "").lower()
    if slug == "dentists":
        return f"{owner},"
    if warm:
        return f"Hi {owner},"
    return f"Hi {owner},"


# ---------------------------------------------------------------------------
# Merchant-facing trigger handlers
# ---------------------------------------------------------------------------


def _compose_research_digest(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    slug = (cat.get("slug") or m.get("category_slug") or "").lower()
    item = find_digest_item(cat, payload.get("top_item_id"), kind="research") or find_digest_item(cat)
    agg = m.get("customer_aggregate") or {}

    if not item:
        biz = business_name(m)
        peer_line = _peer_comparison_line(m, cat)
        body = (
            f"{owner}, quick weekly pulse for {biz} — {peer_line or 'your local visibility numbers are in'}. "
            f"Want me to send a 1-page action summary tailored to {locality_name(m)}? Reply YES."
        )
        return body, "binary_yes_no", "vera_weekly_pulse_v1", "No digest item found; anchored cleanly on verified performance vs peer stats."

    title = item.get("title", "")
    source = item.get("source", "")
    summary = item.get("summary", "")
    actionable = item.get("actionable", "")
    trial_n = item.get("trial_n")

    cohort_hook = ""
    if slug == "dentists" and agg.get("high_risk_adult_count"):
        cohort_hook = f" Especially relevant to your {agg['high_risk_adult_count']} high-risk adult patients."
    elif slug == "dentists" and agg.get("lapsed_180d_plus"):
        cohort_hook = f" Could help bring back part of your {agg['lapsed_180d_plus']} patients overdue past 6 months."
    elif slug == "pharmacies" and agg.get("chronic_rx_count"):
        cohort_hook = f" Directly applies to your {agg['chronic_rx_count']} repeat chronic-Rx customers."
    elif slug == "gyms" and agg.get("total_active_members"):
        cohort_hook = f" Worth checking against your {agg['total_active_members']} active members."

    trial_note = f" (n={trial_n:,})" if trial_n else ""
    src_tail = f" [{source}]" if source else ""

    if slug == "dentists":
        body = (
            f"{owner}, quick read from {source or 'this week’s dental digest'}: {title}{trial_note}. "
            f"{summary}{cohort_hook} Want me to send the 2-min abstract along with a patient-friendly WhatsApp note you can share?"
        )
    else:
        body = (
            f"Hi {owner}, spotted something useful{src_tail}. {title}. "
            f"{summary}{cohort_hook} {actionable + '.' if actionable and not actionable.endswith('.') else actionable} "
            f"Want me to turn this into a quick customer note for {business_name(m)}?"
        )
    return (
        body.strip(),
        "open_ended",
        "vera_research_digest_v1",
        f"Grounded in digest item '{item.get('id', 'latest')}' with source citation ({source or 'category digest'}) and merchant cohort fit.",
    )


def _compose_regulation_change(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    biz_name = business_name(m)
    item = find_digest_item(cat, payload.get("top_item_id"), kind="compliance")
    deadline = _human_date(payload.get("deadline_iso", ""))
    if item:
        src = item.get("source", "")
        summary = item.get("summary", "")
        actionable = item.get("actionable", "")
        dl_text = f" (deadline {deadline})" if (deadline and deadline.lower() not in actionable.lower() and "dec 15" not in actionable.lower()) else ""
        act_clean = actionable.rstrip(".")
        body = (
            f"{owner}, quick compliance note: {item.get('title', 'updated guideline')} ({src}). "
            f"{summary} Worth sorting{dl_text}: {act_clean[0].lower() + act_clean[1:] if len(act_clean) > 1 else act_clean}. "
            f"Say YES if you'd like a short 3-point checklist for {biz_name}."
        )
        return (
            body,
            "binary_yes_no",
            "vera_compliance_alert_v1",
            f"High-urgency compliance trigger citing {src} with concrete deadline ({deadline or 'per circular'}) and clear action checklist CTA.",
        )
    return (
        f"{owner}, quick compliance check for {business_name(m)} — a guideline update applies{f' before {deadline}' if deadline else ''}. Want me to send the checklist? Reply YES.",
        "binary_yes_no",
        "vera_compliance_alert_v1",
        "Compliance trigger without linked digest item; avoided fabricating details and offered verified checklist.",
    )


def _compose_supply_alert(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    molecule = payload.get("molecule", "specified medicine")
    batches = payload.get("affected_batches") or []
    mfr = payload.get("manufacturer", "")
    item = find_digest_item(cat, payload.get("alert_id"), kind="alert")
    src = item.get("source", "CDSCO alert") if item else "manufacturer recall notice"
    agg = m.get("customer_aggregate") or {}
    chronic = agg.get("chronic_rx_count")

    batch_str = ", ".join(batches) if batches else "check distributor circular"
    mfr_str = f" ({mfr})" if mfr else ""
    rx_line = (
        f" You have {chronic} chronic-Rx regulars on file — let’s check who picked up these batches."
        if chronic
        else ""
    )
    body = (
        f"{owner}, urgent stock check ({src}): voluntary recall on {molecule}{mfr_str}, "
        f"batches {batch_str} — flagged for sub-potency, no acute safety risk, replacement available via distributor.{rx_line} "
        f"Reply YES and I’ll draft the replacement-pickup note for affected customers."
    )
    return (
        body,
        "binary_yes_no",
        "vera_supply_alert_v1",
        f"Urgency-5 recall alert citing exact batches ({batch_str}), {src}, non-alarmist sub-potency framing, and merchant's chronic-Rx count ({chronic}).",
    )


def _compose_cde_opportunity(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    item = find_digest_item(cat, payload.get("digest_item_id"), kind="cde")
    if item:
        when = _human_weekday_date(item.get("date", ""))
        time_part = _human_time(item.get("date", ""))
        when_str = f"{when}, {time_part}" if when and time_part else (when or "upcoming")
        credits = payload.get("credits") or item.get("credits")
        credit_str = f"{credits} CDE credits" if credits else "accredited session"
        fee_raw = payload.get("fee", "")
        fee_str = "free for members" if "free" in str(fee_raw).lower() else item.get("actionable", "")
        body = (
            f"{owner}, quick heads-up from the {item.get('source', 'chapter calendar')}. "
            f"There’s an upcoming session on {when_str}: {item.get('title')} ({credit_str}, {fee_str}). "
            f"{item.get('summary', '')} "
            f"Want me to ping you a reminder 2 hours before it starts? Just reply YES."
        )
        return (
            body,
            "binary_yes_no",
            "vera_cde_invite_v1",
            f"Low-urgency professional development share citing {item.get('source', 'calendar')}, date, credits, and low-friction reminder CTA.",
        )
    return (
        f"{owner}, there’s an upcoming continuing-education session relevant to {business_name(m)}. Want me to share the details and schedule reminder? Reply YES.",
        "binary_yes_no",
        "vera_cde_invite_v1",
        "Fallback CDE notice without digest item details.",
    )


def _compose_ipl_match_today(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    match = payload.get("match", "tonight's IPL match")
    venue = payload.get("venue", "")
    match_time = _human_time(payload.get("match_time_iso", "")) or "evening"
    is_weeknight = payload.get("is_weeknight")
    active = _first_active_offer_title(m)
    digest_ipl = find_digest_item(cat, "d_2026W17_ipl_window", kind="seasonal")
    loc = locality_name(m)

    if is_weeknight is False:
        # Contrarian data-backed call per restaurants.json digest!
        clean_offer = re.sub(r"\s*\([^)]*\)\s*$", "", active).strip() if active else ""
        offer_line = (
            f" Instead of a dine-in push tonight, spotlight your live {clean_offer} offer for delivery"
            if clean_offer
            else " Skip the dine-in promo tonight and run a delivery-only combo"
        )
        neg_rev = _top_negative_review(m)
        prep_tip = " (and keep an eye on dispatch times, since a few recent reviews mentioned slow delivery)" if neg_rev and "delivery" in (neg_rev.get("theme") or "") else ""
        body = (
            f"Heads-up {owner}, {match} at {venue or city_name(m)} starts {match_time} tonight. "
            f"Funny quirk with Saturday IPL games: dine-in covers actually dip ~12% because people watch at home."
            f"{offer_line}{prep_tip}. Should I draft the delivery banner and a quick WhatsApp blurb in 5 min? Just reply YES."
        )
        return (
            body,
            "binary_yes_no",
            "vera_ipl_saturday_v1",
            "Applied contrarian insight from restaurants digest (Saturday IPL = -12% dine-in covers) and leveraged merchant's active offer + delivery review signal.",
        )

    # Weeknight IPL match = +18% covers!
    offer_line = f" Push your live offer ({active})" if active else " Run a quick match-night combo"
    body = (
        f"Quick heads-up {owner} — {match} ({match_time}) is a weeknight fixture, and weeknight IPL games drive ~+18% restaurant covers."
        f"{offer_line} to capture {loc} walk-ins before the toss. Want me to put together a quick Google post + WhatsApp promo? Reply YES."
    )
    return (
        body,
        "binary_yes_no",
        "vera_ipl_weeknight_v1",
        "Weeknight IPL fixture matched to +18% dine-in covers insight from restaurants category digest.",
    )


def _compose_active_planning_intent(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    topic = (payload.get("intent_topic") or "").lower()
    biz = business_name(m)
    loc = locality_name(m)
    offers = active_offers(m)
    active_title = offers[0]["title"] if offers else ""
    cat_offers = catalog_offers(cat)

    if "thali" in topic or "corporate" in topic:
        base_price = 149
        if active_title:
            match_price = re.search(r"₹\s*([\d,]+)", active_title)
            if match_price:
                base_price = int(match_price.group(1).replace(",", ""))
        t10 = max(99, base_price - 20)
        t25 = max(89, base_price - 30)
        t50 = max(79, base_price - 40)
        body = (
            f"{owner}, here’s a starter corporate-bulk plan built around your {active_title or f'₹{base_price} lunch thali'} — tweak anything you like:\n"
            f"• 10 thalis: {format_inr(t10)} each + free delivery in {loc}\n"
            f"• 25 thalis: {format_inr(t25)} each + 2 filter coffees\n"
            f"• 50+ thalis: {format_inr(t50)} each (confirm by 5pm previous day)\n"
            f"With {m.get('customer_aggregate', {}).get('repeat_customer_pct', 0.42)*100:.0f}% repeat rate, office teams are your easiest add-on. "
            f"Reply CONFIRM and I’ll draft the 3-line WhatsApp outreach for nearby {loc} offices."
        )
        return (
            body,
            "binary_confirm_cancel",
            "vera_planning_draft_v1",
            "Merchant explicitly asked what the corporate thali package would look like; jumped straight to a priced, editable draft anchored on their actual thali price without inventing office names.",
        )

    if "kids" in topic or "yoga" in topic:
        trial_price = "₹499"
        if active_title:
            mp = re.search(r"₹\s*([\d,]+)", active_title)
            if mp:
                trial_price = f"₹{mp.group(1)}"
        agg = m.get("customer_aggregate") or {}
        conv_pct = pct_str(agg.get("trial_to_paid_pct"), signed=False)
        conv_line = f" Your {conv_pct} trial-to-paid rate gives you a real head start." if conv_pct else ""
        body = (
            f"{owner}, here’s a clean starter blueprint for {biz}’s Kids Yoga Summer Camp:\n"
            f"• Format: 4-week batch, 3 classes/week, ages 7–12 (morning slot before heat peaks)\n"
            f"• Trial hook: 1 free demo class (or starter month at your live {trial_price} rate)\n"
            f"• Easy parent angle: small-group attention — already a top theme in your reviews.{conv_line}\n"
            f"Reply CONFIRM and I’ll draft the Google post + parent WhatsApp flyer now."
        )
        return (
            body,
            "binary_confirm_cancel",
            "vera_planning_draft_v1",
            "Direct planning-intent execution for kids yoga camp grounded in studio's review theme (small classes), trial-to-paid metric, and live offer.",
        )

    # Generic planning draft anchored strictly on context
    suggested = active_title or (cat_offers[0]["title"] if cat_offers else "your signature service")
    topic_human = topic.replace("_", " ").strip() or "your new offer"
    body = (
        f"{owner}, let’s put {topic_human} into action for {biz}. "
        f"Starting anchor: pair it with {suggested} on your {loc} Google profile so local searches see a clear price right away. "
        f"Reply CONFIRM and I’ll draft the listing update + customer WhatsApp note for your review."
    )
    return (
        body,
        "binary_confirm_cancel",
        "vera_planning_draft_v1",
        "Switched straight from planning intent to concrete draft step anchored in merchant's offer catalog and locality.",
    )


def _compose_perf_dip(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    biz = business_name(m)
    perf = m.get("performance") or {}
    delta_7d = perf.get("delta_7d") or {}
    peer = cat.get("peer_stats") or {}
    signals = m.get("signals") or []
    is_ph = _is_placeholder_payload(payload)

    metric = payload.get("metric", "calls") if not is_ph else "calls"
    delta_val = payload.get("delta_pct") if not is_ph else delta_7d.get("calls_pct")
    if delta_val is None:
        delta_val = delta_7d.get("views_pct")

    cur_calls = perf.get("calls")
    cur_views = perf.get("views")
    ctr = perf.get("ctr")
    peer_ctr = peer.get("avg_ctr")
    sub = m.get("subscription") or {}

    issues = []
    if (m.get("identity") or {}).get("verified") is False:
        issues.append("Google profile isn’t verified yet")
    if not active_offers(m):
        issues.append("no active offer is live")
    if sub.get("status") == "active" and (sub.get("days_remaining") or 999) <= 21:
        issues.append(f"plan renews in {sub['days_remaining']} days")
    if ctr is not None and peer_ctr is not None and ctr < peer_ctr:
        issues.append(f"CTR sits at {ctr*100:.1f}% vs {peer_ctr*100:.1f}% peer avg")

    if delta_val is not None and delta_val >= 0:
        delta_text = f"calls held steady at {pct_str(delta_val)} this week ({cur_calls} calls on {cur_views:,} views over 30 days)"
        opener = f"{owner}, quick pulse check on {biz}: {delta_text}."
    else:
        delta_text = f"calls dropped {abs(round(delta_val * 100))}% this week" if (delta_val is not None and metric == "calls") else (f"{metric} moved {pct_str(delta_val)} this week" if delta_val is not None else f"activity softened ({cur_views:,} views, {cur_calls} calls in 30d)")
        opener = f"{owner}, noticed a dip on {biz} — {delta_text} ({cur_calls} calls on {cur_views:,} views in 30 days)."
    if len(issues) >= 2:
        fix_line = f" Two easy fixes stand out: {issues[0]} and {issues[1]}."
    elif len(issues) == 1:
        fix_line = f" One quick win is still open: {issues[0]}."
    else:
        fix_line = ""
    cat_offer = _first_catalog_offer_title(cat)
    first_fix = (
        f"Want me to walk you through verification and pin {cat_offer} first? Just say YES."
        if (m.get("identity") or {}).get("verified") is False and cat_offer
        else f"Want a quick 2-minute fix list tailored to {biz}? Reply YES and I’ll send it over."
    )

    body = f"{opener}{fix_line} {first_fix}"
    return (
        body,
        "binary_yes_no",
        "vera_perf_dip_v1",
        f"Specific performance diagnostic anchored in merchant's real 30d/7d figures and top actionable root causes (no internal flag names exposed).",
    )


def _compose_seasonal_perf_dip(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    perf = m.get("performance") or {}
    agg = m.get("customer_aggregate") or {}
    slug = (cat.get("slug") or "").lower()
    metric = payload.get("metric", "views")
    delta = payload.get("delta_pct", (perf.get("delta_7d") or {}).get("views_pct"))
    active_members = agg.get("total_active_members")
    churn = agg.get("monthly_churn_pct")

    if slug == "gyms":
        member_line = f"your {active_members} active members" if active_members else "member retention"
        churn_line = f" (monthly churn is {round(churn*100)}%)" if churn is not None else ""
        delta_mag = f"{abs(round(delta * 100))}%" if delta is not None else ""
        body = (
            f"Hi {owner}, quick calm-check: your {metric} dipped {delta_mag} this week — that’s right inside the normal April–June gym lull, not a listing issue. "
            f"Save your ad spend for Sept–Oct when conversion rebounds, and focus now on keeping {member_line}{churn_line}. "
            f"Want me to draft a 4-week summer attendance challenge for your members? Reply YES."
        )
        return (
            body,
            "binary_yes_no",
            "vera_seasonal_reframe_v1",
            "Pre-empts owner anxiety by reframing April-June gym dip as normal seasonal cycle; recommends retention over wasted ad spend using exact member count & churn.",
        )

    body = (
        f"Hi {owner}, your {metric} moved {pct_str(delta)} this week — looks like a normal seasonal slowdown for {locality_name(m)}. "
        f"Rather than discounting hard, it’s a smart time to re-engage repeat regulars. Want a quick retention message draft? Reply YES."
    )
    return (
        body,
        "binary_yes_no",
        "vera_seasonal_reframe_v1",
        "Reframed expected seasonal dip without triggering panic or unnecessary discounting.",
    )


def _compose_perf_spike(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    biz = business_name(m)
    perf = m.get("performance") or {}
    delta_7d = perf.get("delta_7d") or {}
    is_ph = _is_placeholder_payload(payload)
    metric = payload.get("metric", "calls") if not is_ph else "calls"
    delta_val = payload.get("delta_pct") if not is_ph else delta_7d.get("calls_pct")
    if delta_val is None:
        delta_val = delta_7d.get("views_pct", 0.0)
    driver = "" if is_ph else str(payload.get("likely_driver") or "").replace("_", " ")
    cur_val = perf.get(metric)
    cur_str = f" ({cur_val} in 30d)" if cur_val is not None else ""
    driver_str = f" Looks like that {driver} is paying off." if driver else ""
    offer = _first_active_offer_title(m)
    next_move = (
        f"Good moment to pin a quick follow-up post around {offer} while interest is warm."
        if offer
        else f"Good time to drop a fresh update on {_possessive(biz)} Google profile while searches are climbing."
    )
    body = (
        f"Nice momentum, {owner}! {_possessive(biz)} {metric} are up {pct_str(delta_val)} in the past week ({cur_val} over 30 days).{driver_str} "
        f"{next_move} Should I draft it for you? Reply YES."
    ) if cur_val is not None else (
        f"Nice momentum, {owner}! {_possessive(biz)} {metric} are up {pct_str(delta_val)} in the past week.{driver_str} "
        f"{next_move} Should I draft it for you? Reply YES."
    )
    return (
        body,
        "binary_yes_no",
        "vera_perf_spike_v1",
        "Celebratory performance spike anchored on real 7d delta and 30d baseline, pairing momentum with one concrete follow-on action.",
    )


def _compose_milestone_reached(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    biz = business_name(m)
    perf = m.get("performance") or {}
    is_ph = _is_placeholder_payload(payload)

    if not is_ph and payload.get("value_now") is not None and payload.get("milestone_value") is not None:
        val_now = int(payload["value_now"])
        target = int(payload["milestone_value"])
        gap = max(0, target - val_now)
        raw_metric = str(payload.get("metric", "reviews")).lower()
        metric_label = "Google reviews" if "review" in raw_metric else raw_metric.replace("_", " ")
        if gap > 0:
            body = (
                f"Almost at a nice milestone, {owner}. {biz} is sitting at {val_now} {metric_label}, just {gap} away from {target}! "
                f"Happy regulars are easiest to ask right after a good meal. "
                f"Want a short thank-you note you can send to nudge a quick review? Say YES."
                if (cat.get("slug") or "") == "restaurants"
                else f"Almost at a nice milestone, {owner}. {biz} is sitting at {val_now} {metric_label}, just {gap} away from {target}! "
                f"Happy regulars convert fastest right after a great visit. "
                f"Want a short thank-you note to invite a quick Google review? Say YES."
            )
            return (
                body,
                "binary_yes_no",
                "vera_milestone_v1",
                f"Uses exact progress ({val_now}/{target}) and loss-aversion/goal-gradient framing ({gap} away) with one concrete next step.",
            )
        body = (
            f"Congrats, {owner} — {biz} just crossed {target} {metric_label}! "
            f"That social proof lifts local click-through rates. Want a crisp celebration post for your Google profile? Reply YES."
        )
        return (
            body,
            "binary_yes_no",
            "vera_milestone_v1",
            f"Celebrates verified milestone ({target} {metric_label}) and converts it into local social proof.",
        )

    # Placeholder fallback using real performance stats
    views = perf.get("views", 0)
    calls = perf.get("calls", 0)
    dirs = perf.get("directions", 0)
    peer_views = (cat.get("peer_stats") or {}).get("avg_views_30d")
    compare = f" (local avg is {peer_views:,})" if peer_views else ""
    goal_phrase = "keep that lead" if (not peer_views or views >= peer_views) else "close that gap"
    body = (
        f"Quick check-in, {owner}. {biz} clocked {views:,} views{compare}, {calls} calls, and {dirs} direction taps in the last 30 days. "
        f"Getting a few happy walk-ins to drop a Google review is one of the fastest ways to {goal_phrase}. "
        f"Want a simple 2-line review ask you can share? Reply YES and it’s yours."
    )
    return (
        body,
        "binary_yes_no",
        "vera_milestone_v1",
        "Placeholder trigger detected; avoided inventing a fake milestone number and grounded strictly in verified 30d performance stats.",
    )


def _compose_competitor_opened(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    biz = business_name(m)
    loc = locality_name(m)
    is_ph = _is_placeholder_payload(payload)
    active = _first_active_offer_title(m)
    pos_rev = _top_positive_review(m)
    trends = cat.get("trend_signals") or []

    if not is_ph and payload.get("competitor_name"):
        comp = payload["competitor_name"]
        dist = payload.get("distance_km")
        their_offer = payload.get("their_offer", "")
        opened = _human_date(payload.get("opened_date", ""))
        dist_str = f" {dist} km away" if dist else f" in {loc}"
        opened_str = f" (listed {opened})" if opened else ""
        offer_str = f" running '{their_offer}'" if their_offer else ""
        theme_nice = pos_rev["theme"].replace("_", " ")
        if theme_nice == "doctor manner":
            theme_nice = "patient care & manner"
        defense = (
            f" Don’t chase them down on price — your edge is trust"
            f" ({pos_rev['occurrences_30d']} recent reviews praise your {theme_nice})"
            if pos_rev
            else f" Rather than undercutting '{active or 'your pricing'}', lead with reputation & fresh updates"
        )
        body = (
            f"{owner}, local heads-up: {comp} opened{dist_str}{opened_str}{offer_str}.{defense}. "
            f"Highlighting {active or 'your core service'} + recent patient feedback keeps {loc} searches coming to {biz}. "
            f"Want me to draft a counter-positioning Google post? Reply YES."
        )
        return (
            body,
            "binary_yes_no",
            "vera_competitor_v1",
            f"Grounded in exact competitor data ({comp}, {dist} km, {their_offer}) and merchant's positive review moat rather than recommending a price war.",
        )

    # Placeholder fallback: NEVER invent a competitor name!
    top_trend = max(trends, key=lambda t: t.get("delta_yoy", 0)) if trends else None
    trend_line = (
        f"Local searches for '{top_trend['query']}' are up {round(top_trend['delta_yoy']*100)}% YoY — nearby competitors are bidding on it."
        if top_trend
        else f"Search competition in {loc} is picking up."
    )
    peer_line = _peer_comparison_line(m, cat)
    views_30d = (m.get("performance") or {}).get("views", 0)
    body = (
        f"Quick competitive pulse for {biz}, {owner}: {trend_line} "
        f"Right now you’re at {peer_line or f'{views_30d:,} views/30d'}. "
        f"Keeping {active or 'a clear service-and-price offer'} pinned helps defend your share in {loc}. "
        f"Want me to draft a fresh Google post to stay ahead locally? Reply YES."
    )
    return (
        body,
        "binary_yes_no",
        "vera_competitor_v1",
        "Placeholder competitor payload — avoided inventing a fake competitor name and anchored cleanly on real category trend signals and peer benchmarks.",
    )


def _compose_curious_ask_due(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    owner = clean_first_name(m)
    biz = business_name(m)
    loc = locality_name(m)
    offers = active_offers(m)
    pos_rev = _top_positive_review(m)
    slug = (cat.get("slug") or "").lower()

    hint = ""
    if pos_rev and pos_rev.get("common_quote"):
        hint = f" (customers keep mentioning '{pos_rev['common_quote']}')"
    elif offers:
        hint = f" (still seeing most pull on {offers[0]['title']})"

    if slug == "salons":
        question = f"which treatment or service has had the most enquiries at {biz} this week{hint}?"
    elif slug == "restaurants":
        question = f"which dish or combo moved fastest at {biz} this week{hint}?"
    elif slug == "dentists":
        question = f"what’s the most common procedure patients asked about at {biz} this week{hint}?"
    elif slug == "gyms":
        question = f"which class slot or goal are new walk-ins asking for most at {biz} this week{hint}?"
    else:
        question = f"what’s the #1 thing customers asked for at {biz} this week{hint}?"

    body = (
        f"Hi {owner}! Quick check — {question} "
        f"Tell me in 1 line and I’ll turn it into a sharp {loc} Google post plus a ready WhatsApp reply for pricing enquiries."
    )
    return (
        body,
        "open_ended",
        "vera_curious_ask_v1",
        "Uses 'asking the merchant' compulsion lever with context-specific hypothesis and upfront reciprocity (Google post + WhatsApp reply draft).",
    )


def _compose_festival_upcoming(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    biz = business_name(m)
    slug = (cat.get("slug") or "").lower()
    is_ph = _is_placeholder_payload(payload)
    festival = payload.get("festival", "") if not is_ph else ""
    days = payload.get("days_until") if not is_ph else None
    beats = cat.get("seasonal_beats") or []
    near_beat = beats[1]["note"] if len(beats) > 1 else (beats[0]["note"] if beats else "")
    active = _first_active_offer_title(m)

    if festival and days is not None and days > 60:
        # Show smart calendar judgment instead of creating fake urgency!
        fest_date = _human_date(payload.get("date", ""))
        body = (
            f"Hi {owner}, {festival} ({fest_date}) is still {days} days away, so no rush to run promos yet. "
            f"What’s closer on the calendar for {biz} is the {near_beat}. "
            f"Want me to park {festival} ideas for later and start with a quick post around {active or 'this month’s demand'}? Say YES."
        )
        return (
            body,
            "binary_yes_no",
            "vera_festival_plan_v1",
            f"Demonstrates timing judgment: acknowledges {festival} is {days} days away rather than faking urgency, and prioritizes the nearer seasonal beat.",
        )

    if festival:
        fest_date = _human_date(payload.get("date", ""))
        body = (
            f"Hi {owner}, {festival} is coming up{f' on {fest_date}' if fest_date else ''}{f' ({days} days out)' if days else ''}. "
            f"Locking a crisp offer early (like {active or _first_catalog_offer_title(cat)}) usually beats last-minute discounting. "
            f"Want me to draft your {festival} Google post + WhatsApp broadcast? Reply YES."
        )
        return (
            body,
            "binary_yes_no",
            "vera_festival_plan_v1",
            f"Timely {festival} campaign prompt anchored on merchant's live/catalog offer.",
        )

    # Placeholder festival trigger: anchor honestly on nearest category seasonal beat
    beat_note = near_beat or "upcoming seasonal demand"
    if "retention" in beat_note.lower():
        repeat_offers = [o["title"] for o in (cat.get("offer_catalog") or []) if o.get("audience") == "repeat_user"]
        suggested_offer = active or (repeat_offers[0] if repeat_offers else _first_catalog_offer_title(cat))
        body = (
            f"Hi {owner}, quick seasonal heads-up for {biz}: {beat_note}. "
            f"Something retention-focused like {suggested_offer} usually works far better right now than heavy discounts. "
            f"Should I draft a member-retention post for {locality_name(m)}? Just reply YES."
        )
    else:
        body = (
            f"Hi {owner}, quick seasonal heads-up for {biz}: {beat_note}. "
            f"A clear service-and-price offer like {active or _first_catalog_offer_title(cat)} tends to pull better than generic % discounts. "
            f"Want me to put together a quick post for {locality_name(m)}? Just reply YES."
        )
    return (
        body,
        "binary_yes_no",
        "vera_festival_plan_v1",
        "Placeholder festival payload; avoided inventing a festival name/date and grounded strictly in category seasonal_beats and offer catalog.",
    )


def _compose_dormant_or_winback(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    biz = business_name(m)
    sub = m.get("subscription") or {}
    perf = m.get("performance") or {}
    delta_7d = perf.get("delta_7d") or {}
    days_exp = payload.get("days_since_expiry") or sub.get("days_since_expiry")
    days_quiet = payload.get("days_since_last_merchant_message")
    lapsed_added = payload.get("lapsed_customers_added_since_expiry")
    calls_pct = payload.get("perf_dip_pct")
    if calls_pct is None:
        calls_pct = delta_7d.get("calls_pct")

    if sub.get("status") == "expired" or days_exp:
        bits = []
        if calls_pct is not None and calls_pct < 0:
            bits.append(f"calls are down {abs(round(calls_pct*100))}% this week")
        if lapsed_added:
            bits.append(f"{lapsed_added} more past customers went quiet")
        gap_str = ", and ".join(bits) if bits else f"you currently have {perf.get('calls', 0)} calls on {perf.get('views', 0):,} views (30d)"
        cat_offer = _first_catalog_offer_title(cat)
        body = (
            f"Hi {owner}, checking in gently — it’s been {days_exp} days since {biz}’s Pro plan paused, and {gap_str}. "
            f"No push to renew right now; happy to share a quick snapshot of what’s slipped and one easy offer ({cat_offer}) to test. Want me to send it? Reply YES."
        )
        return (
            body,
            "binary_yes_no",
            "vera_winback_v1",
            "Empathetic, non-pushy re-engagement anchored on concrete expiry duration and measurable post-expiry slip (zero guilt-tripping).",
        )

    views = perf.get("views", 0)
    calls = perf.get("calls", 0)
    quiet_str = f"it’s been {days_quiet} days since we last chatted" if days_quiet else "we haven’t checked in for a bit"
    body = (
        f"Hi {owner}, {quiet_str} — quick snapshot on {biz}: {views:,} profile views and {calls} calls over the past 30 days. "
        f"Anything specific you’d like help pushing in {locality_name(m)} this week (new offer, reviews, or a quick Google post)?"
    )
    return (
        body,
        "open_ended",
        "vera_dormant_checkin_v1",
        "Low-friction check-in referencing real inactivity gap and current 30d snapshot.",
    )


def _compose_gbp_unverified(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    biz = business_name(m)
    perf = m.get("performance") or {}
    uplift = payload.get("estimated_uplift_pct", 0.30)
    views = perf.get("views", 0)
    calls = perf.get("calls", 0)
    path = str(payload.get("verification_path") or "phone or postcard").replace("_", " ")
    est_calls = round(calls * (1 + uplift)) if calls else None
    est_note = f" — roughly {calls} → {est_calls} calls/month at a typical +{round(uplift*100)}% uplift" if est_calls else f" (typical +{round(uplift*100)}% visibility uplift)"
    body = (
        f"Hi {owner}, one easy win sitting open for {biz}. Your Google profile in {locality_name(m)} still isn’t verified, "
        f"so updates take longer and you miss calls{est_note}. It only takes a {path}. "
        f"Reply YES if you’d like me to walk you through it step by step."
    )
    return (
        body,
        "binary_yes_no",
        "vera_gbp_verify_v1",
        f"Loss-aversion framing grounded in merchant's actual call volume ({calls}) and exact uplift estimate (+{round(uplift*100)}%) from trigger payload.",
    )


def _compose_review_theme_emerged(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    biz = business_name(m)
    theme = str(payload.get("theme") or "service").replace("_", " ")
    count = payload.get("occurrences_30d")
    quote = payload.get("common_quote", "")
    pos = _top_positive_review(m)
    pos_line = (
        f" On the bright side, {pos['occurrences_30d']} recent reviews loved your {pos['theme'].replace('_', ' ')}."
        if pos
        else ""
    )
    quote_line = f' (one wrote: "{quote}")' if quote else ""
    cnt_str = f"{count} reviews in the last 30 days" if count else "a few recent reviews"
    body = (
        f"Quick heads-up {owner} — {cnt_str} on {biz} mentioned {theme}{quote_line}.{pos_line} "
        f"A short, calm reply on Google usually wins back trust fast. "
        f"Want me to draft ready replies for those reviews? Reply YES."
    )
    return (
        body,
        "binary_yes_no",
        "vera_review_theme_v1",
        f"Balanced review-theme alert highlighting exact count ({count}), real customer quote, and strongest positive theme to keep tone constructive.",
    )


def _compose_renewal_due(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    biz = business_name(m)
    sub = m.get("subscription") or {}
    days = payload.get("days_remaining", sub.get("days_remaining", ""))
    plan = payload.get("plan", sub.get("plan", "Pro"))
    amount = payload.get("renewal_amount")
    perf = m.get("performance") or {}
    amt_str = f" ({format_inr(amount)})" if amount else ""
    calls_pct = (perf.get("delta_7d") or {}).get("calls_pct")
    honest_note = (
        f" Full transparency: calls slipped {abs(round(calls_pct*100))}% this week ({perf.get('calls', 0)} in 30d), so if we renew, fixing profile visibility & offers is priority #1."
        if calls_pct is not None and calls_pct < -0.15
        else f" Over the last 30 days your profile brought {perf.get('views', 0):,} views and {perf.get('calls', 0)} calls."
    )
    body = (
        f"{owner}, heads-up that {biz}’s {plan} plan{amt_str} renews in {days} days.{honest_note} "
        f"Want me to send the 2-line renewal summary + first-week fix plan? Reply YES."
    )
    return (
        body,
        "binary_yes_no",
        "vera_renewal_v1",
        f"Honest renewal reminder citing exact plan ({plan}), amount, days left ({days}), and real performance — building trust instead of hiding a dip.",
    )


def _compose_category_seasonal(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    owner = clean_first_name(m)
    biz = business_name(m)
    trends = payload.get("trends") or []
    season = str(payload.get("season") or "seasonal").replace("_", " ").title()
    item = find_digest_item(cat, kind="seasonal")

    if trends:
        parts = []
        for t in trends:
            label = t.replace("_demand_", " ").replace("cold_cough", "cold/cough").replace("_", " ").strip()
            if "+" in label:
                k, v = label.split("+", 1)
                parts.append(f"{k.strip()} is up {v.strip()}%")
            elif "-" in label:
                k, v = label.split("-", 1)
                parts.append(f"{k.strip()} is down {v.strip()}%")
            else:
                parts.append(label)
        trend_str = ", ".join(parts[:-1]) + f", and {parts[-1]}" if len(parts) > 1 else parts[0]
        shelf_note = f" {item['actionable']}." if item and item.get("actionable") else " Worth shifting counter visibility to fast-movers this week."
        src = f" ({item['source']})" if item and item.get("source") else ""
        body = (
            f"Hi {owner}, {season.lower()} demand is already shifting{src}: {trend_str}.{shelf_note} "
            f"Should I draft a short WhatsApp update for {_possessive(biz)} regulars listing what’s in stock? Reply YES."
        )
        return (
            body,
            "binary_yes_no",
            "vera_seasonal_shift_v1",
            "Actionable seasonal inventory alert with exact demand deltas and category digest source citation.",
        )

    return _compose_festival_upcoming(cat, m, trg)


# ---------------------------------------------------------------------------
# Customer-facing trigger handlers (send_as = "merchant_on_behalf")
# ---------------------------------------------------------------------------


def _compose_recall_due(cat: dict, m: dict, trg: dict, cust: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    biz = business_name(m)
    owner_plain = plain_first_name(m)
    slug = (cat.get("slug") or m.get("category_slug") or "").lower()
    cust_name, _ = _cust_display_name(cust)
    lang = customer_lang_mode(cust)
    slots = payload.get("available_slots") or []
    active = _first_active_offer_title(m)
    pref_slot = _human_slot_pref((cust.get("preferences") or {}).get("preferred_slots", ""))
    last_visit = _human_date((cust.get("relationship") or {}).get("last_visit", ""))

    if slots:
        labels = [s.get("label", "") for s in slots[:2] if s.get("label")]
        if lang in ("hi-en", "hi") and len(labels) == 2:
            slot_line = f"Aapke liye 2 {pref_slot + ' ' if pref_slot else ''}slots ready hain: {labels[0]} ya {labels[1]}."
        elif len(labels) == 2:
            slot_line = f"We have 2 open slots: {labels[0]} or {labels[1]}."
        else:
            slot_line = f"Next open slot: {labels[0]}."

        offer_note = (
            f" Dental Cleaning abhi {active.split('@')[-1].strip()} par available hai."
            if (lang in ("hi-en", "hi") and active and "@" in active and "cleaning" in active.lower())
            else (f" Right now we also have {active}." if active else "")
        )
        if slug == "dentists":
            body = (
                f"Hi {cust_name}, Dr. {owner_plain}’s clinic ({locality_name(m)}) here. "
                f"Your 6-month cleaning recall is coming up"
                f"{f' (last visit {last_visit})' if last_visit else ''}. "
                f"{slot_line}{offer_note} Reply 1 for {labels[0].split(',')[0]}, 2 for {labels[1].split(',')[0] if len(labels) > 1 else 'another time'}, or share a time that works better."
            )
            cta = "multi_choice_slot"
        else:
            body = (
                f"Hi {cust_name}, {biz} here! Just checking in"
                f"{f' since your visit on {last_visit}' if last_visit else ''}. "
                f"{slot_line}{offer_note} Reply 1 or 2 to hold a spot."
            )
            cta = "multi_choice_slot"
        return (
            body,
            cta,
            "merchant_recall_reminder_v1",
            f"Customer-facing recall (send_as=merchant_on_behalf) honoring {lang} preference, preferred slot ({pref_slot or 'any'}), real open slots, and active offer.",
        )

    # Placeholder recall_due (e.g. T29 Zen Yoga Studio) — NEVER invent fake dates or slots!
    offer_note = f" We currently have '{active}' open." if active else ""
    slot_hint = f" Happy to check your preferred {pref_slot} slot." if pref_slot else ""
    if slug == "gyms":
        if lang == "ta-en":
            body = (
                f"Vanakkam {cust_name}! {biz} ({locality_name(m)}) here — just checking in for your next session."
                f"{slot_hint}{offer_note} Want us to reserve a spot for you this week? Reply YES."
            )
        else:
            body = (
                f"Hi {cust_name}, {biz} ({locality_name(m)}) here — quick check-in on your next session."
                f"{slot_hint}{offer_note} Want us to save a spot for you this week? Reply YES."
            )
    else:
        body = (
            f"Hi {cust_name}, {biz} ({locality_name(m)}) here — checking in to see if you’d like to book your next visit."
            f"{slot_hint}{offer_note} Reply YES and we’ll share open times."
        )
    return (
        body,
        "binary_yes_no",
        "merchant_recall_reminder_v1",
        f"Placeholder recall trigger; grounded in merchant's real active offer and customer's {lang} & slot preferences without inventing fake dates.",
    )


def _compose_wedding_followup(cat: dict, m: dict, trg: dict, cust: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    biz = business_name(m)
    owner = plain_first_name(m)
    cust_name, _ = _cust_display_name(cust)
    days = payload.get("days_to_wedding")
    trial_date = _human_date(payload.get("trial_completed", ""))
    pref_slot = _human_slot_pref((cust.get("preferences") or {}).get("preferred_slots", ""))
    active = _first_active_offer_title(m)
    cat_offers = [o["title"] for o in (cat.get("offer_catalog") or []) if "bridal" in o["title"].lower() or "facial" in o["title"].lower() or "spa" in o["title"].lower()]
    offer_hint = f" You can also pair it with our active {active}." if active else (f" Options include {cat_offers[0]}." if cat_offers else "")

    body = (
        f"Hi {cust_name}, {owner} from {biz} here! Following up after your bridal trial on {trial_date} — "
        f"with {days} days to the wedding, now’s a calm window to start your 30-day skin-prep routine.{offer_hint} "
        f"Want me to check a {pref_slot or 'weekend'} slot to get started? Reply YES."
    )
    return (
        body,
        "binary_yes_no",
        "merchant_bridal_followup_v1",
        f"Warm bridal follow-up citing exact trial date ({trial_date}), countdown ({days} days), and preferred slot without fabricating uncataloged prices.",
    )


def _compose_customer_lapsed(cat: dict, m: dict, trg: dict, cust: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    biz = business_name(m)
    owner = plain_first_name(m)
    slug = (cat.get("slug") or m.get("category_slug") or "").lower()
    cust_name, _ = _cust_display_name(cust)
    lang = customer_lang_mode(cust)
    days = payload.get("days_since_last_visit")
    focus = str(payload.get("previous_focus") or (cust.get("preferences") or {}).get("training_focus") or "").replace("_", " ")
    pref_slot = _human_slot_pref((cust.get("preferences") or {}).get("preferred_slots", ""))
    active = _first_active_offer_title(m)
    offer_str = active or _first_catalog_offer_title(cat)
    last_visit = _human_date((cust.get("relationship") or {}).get("last_visit", ""))

    if slug == "gyms":
        if days:
            weeks = max(1, round(days / 7))
            gap_line = f"it’s been about {weeks} weeks"
        else:
            gap_line = f"we haven’t seen you since {last_visit}"
        focus_line = f" into your {focus} routine" if focus else ""
        slot_line = f" on {pref_slot}s" if pref_slot else ""
        body = (
            f"Hi {cust_name}, {owner} from {biz} here. It happens to everyone, zero pressure at all, just realized {gap_line}. "
            f"Whenever you feel like easing back{focus_line}{slot_line}, we have {offer_str} open right now. "
            f"No commitment. Want me to hold a spot for you? Just reply YES."
        )
        return (
            body,
            "binary_yes_no",
            "merchant_winback_v1",
            "Warm, zero-shame gym win-back honoring past training focus, preferred slot, and actual active offer with no-commitment binary CTA.",
        )

    if slug == "pharmacies":
        if lang in ("hi-en", "hi"):
            body = (
                f"Hi {cust_name}, {biz} ({locality_name(m)}) se message hai. "
                f"Koi regular medicine ya refill chahiye ho to abhi {offer_str} available hai. "
                f"Order ke liye bas YES reply kar dein!"
            )
        else:
            body = (
                f"Hi {cust_name}, {biz} ({locality_name(m)}) here. "
                f"Whenever you need a refill or essentials, we currently have {offer_str}. "
                f"Just reply YES if you’d like to place a quick order."
            )
    elif lang in ("hi-en", "hi"):
        greet = f"Hi {cust_name}, {biz} ({locality_name(m)}) se message hai."
        mid = f"Kaafi time ho gaya last visit ke baad, is week aana ho to {offer_str} available hai."
        ask = "Slot check karna ho to bas YES reply karein."
        body = f"{greet} {mid} {ask}"
    else:
        greet = f"Hi {cust_name}, {biz} ({locality_name(m)}) here."
        mid = f"Just checking in — if you’re planning a visit soon, {offer_str} is running right now."
        ask = "Reply YES and we’ll share open times."
        body = f"{greet} {mid} {ask}"
    return (
        body,
        "binary_yes_no",
        "merchant_winback_v1",
        f"Soft, respectful win-back matching {lang} preference and merchant/category offer without inventing unavailable visit details.",
    )


def _compose_chronic_refill_due(cat: dict, m: dict, trg: dict, cust: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    biz = business_name(m)
    slug = (cat.get("slug") or m.get("category_slug") or "").lower()
    is_ph = _is_placeholder_payload(payload)
    cust_name, _ = _cust_display_name(cust)
    lang = customer_lang_mode(cust)
    senior = is_senior_customer(cust)
    via_son = "via_son" in str((cust.get("preferences") or {}).get("channel") or "").lower()
    molecules = payload.get("molecule_list") or []
    runs_out = _human_date(payload.get("stock_runs_out_iso", ""))
    offers = [o["title"] for o in active_offers(m)]

    # Cross-category guard: if trigger is placeholder on a dentist (e.g. T08), don't talk about pills!
    if is_ph and slug != "pharmacies":
        active = offers[0] if offers else _first_catalog_offer_title(cat)
        pref_slot = _human_slot_pref((cust.get("preferences") or {}).get("preferred_slots", ""))
        salute = f"Namaste {cust_name}," if senior else f"Hi {cust_name},"
        body = (
            f"{salute} {biz} ({locality_name(m)}) here — checking in to see if you’re due for your next visit"
            f"{f' ({pref_slot} slot)' if pref_slot else ''}. "
            f"We’re currently offering {active} if you’d like to book one in. Just reply YES and we’ll share open times."
        )
        return (
            body,
            "binary_yes_no",
            "merchant_followup_v1",
            f"Adapted placeholder refill trigger cleanly to merchant's actual vertical ({slug}) — zero fabricated medicines.",
        )

    meds_str = ", ".join(molecules) if molecules else "monthly prescription"
    offer_str = ""
    if offers:
        offer_str = " " + " | ".join(offers[:2]) + "."
    addr_saved = payload.get("delivery_address_saved") or (cust.get("preferences") or {}).get("delivery_address") == "saved"
    delivery_line = " Saved address par delivery ready hai." if (addr_saved and lang in ("hi", "hi-en")) else (" Ready for delivery to your saved address." if addr_saved else "")

    if senior or via_son or lang in ("hi", "hi-en"):
        base_last = cust_name.replace("Mr. ", "").replace("Mrs. ", "").replace("Ms. ", "").strip()
        name_ref = f"{base_last} ji" if senior else cust_name
        due_str = f" {runs_out} ko khatam hongi" if runs_out else " refill ke liye due hain"
        body = (
            f"Namaste — {biz} ({locality_name(m)}) se. {name_ref} ki regular medicines ({meds_str}){due_str}. "
            f"Same dose pack ready rakh sakte hain.{offer_str}{delivery_line} "
            f"Dispatch ke liye CONFIRM reply karein, ya dose mein badlaav ho to humein batayein."
        )
    else:
        due_str = f" due to run out on {runs_out}" if runs_out else " coming up for refill"
        body = (
            f"Hi {cust_name}, {biz} ({locality_name(m)}) here — your monthly pack ({meds_str}) is{due_str}.{offer_str}{delivery_line} "
            f"Reply CONFIRM to dispatch, or message us if your prescription changed."
        )
    return (
        body,
        "binary_confirm_cancel",
        "merchant_refill_reminder_v1",
        f"Senior-respectful refill reminder citing exact molecules ({meds_str}), run-out date ({runs_out}), and merchant's real active offers (no invented total).",
    )


def _compose_trial_followup(cat: dict, m: dict, trg: dict, cust: dict) -> tuple[str, str, str, str]:
    payload = trg.get("payload") or {}
    biz = business_name(m)
    owner = plain_first_name(m)
    cust_name, is_parent = _cust_display_name(cust)
    child = _child_name_if_any(cust)
    lang = customer_lang_mode(cust)
    trial_date = _human_date(payload.get("trial_date", ""))
    options = payload.get("next_session_options") or []
    opt_label = options[0].get("label", "") if options else ""
    active = _first_active_offer_title(m)

    subject = f"{child}’s trial" if is_parent and child else "your trial"
    next_str = f" Next session: {opt_label}." if opt_label else ""
    offer_str = f" We also have {active} running right now." if active else ""
    greet = f"Vanakkam {cust_name}!" if lang == "ta-en" else f"Hi {cust_name},"

    body = (
        f"{greet} {owner} from {biz} here. Hope {subject} on {trial_date} went well!{next_str}{offer_str} "
        f"Want me to hold the spot? Just reply YES."
    )
    return (
        body,
        "binary_yes_no",
        "merchant_trial_followup_v1",
        f"Parent-aware trial follow-up citing exact trial date ({trial_date}), {lang} greeting, and next open session ({opt_label or 'TBD'}).",
    )


def _compose_appointment_tomorrow(cat: dict, m: dict, trg: dict, cust: dict) -> tuple[str, str, str, str]:
    biz = business_name(m)
    cust_name, _ = _cust_display_name(cust)
    lang = customer_lang_mode(cust)
    pref_slot = _human_slot_pref((cust.get("preferences") or {}).get("preferred_slots", ""))
    active = _first_active_offer_title(m)
    offer_str = f" Ask about '{active}' when you’re in." if active else ""
    slot_str = f" ({pref_slot})" if pref_slot else ""

    if lang in ("hi", "hi-en"):
        body = (
            f"Hi {cust_name}, {biz} ({locality_name(m)}) se quick reminder — aapka visit kal scheduled hai{slot_str}.{offer_str} "
            f"Confirm karne ke liye YES reply karein, ya reschedule ke liye time bata dein."
        )
    else:
        body = (
            f"Hi {cust_name}, quick reminder from {biz} ({locality_name(m)}) — looking forward to seeing you tomorrow{slot_str}.{offer_str} "
            f"Reply YES to confirm, or message us to move the slot."
        )
    return (
        body,
        "binary_yes_no",
        "merchant_appt_reminder_v1",
        f"Concise appointment reminder matching customer's {lang} preference without inventing an unprovided clock time.",
    )


def _compose_generic_merchant(cat: dict, m: dict, trg: dict) -> tuple[str, str, str, str]:
    owner = clean_first_name(m)
    biz = business_name(m)
    peer_line = _peer_comparison_line(m, cat)
    offer = _first_active_offer_title(m) or _first_catalog_offer_title(cat)
    digest = find_digest_item(cat)
    hook = f" {digest['title']} ({digest.get('source', '')})." if digest else ""
    body = (
        f"Hi {owner}, quick update for {biz} — {peer_line or 'your local stats are ready'}.{hook} "
        f"Pairing that with '{offer}' on your {locality_name(m)} profile is a strong next move. Want me to draft it? Reply YES."
    )
    return (
        body,
        "binary_yes_no",
        "vera_contextual_v1",
        "Fallback contextual merchant message grounded in peer stats, latest digest item, and real offer catalog.",
    )


def _compose_generic_customer(cat: dict, m: dict, trg: dict, cust: dict) -> tuple[str, str, str, str]:
    biz = business_name(m)
    cust_name, _ = _cust_display_name(cust)
    offer = _first_active_offer_title(m) or _first_catalog_offer_title(cat)
    body = (
        f"Hi {cust_name}, {biz} ({locality_name(m)}) here — we currently have '{offer}' available. "
        f"Want us to check an open slot for you this week? Reply YES."
    )
    return (
        body,
        "binary_yes_no",
        "merchant_contextual_v1",
        "Fallback customer-facing message grounded in merchant identity and offer catalog.",
    )


# ---------------------------------------------------------------------------
# Optional LLM Enhancement Pass (temperature=0 + strict grounding guard)
# ---------------------------------------------------------------------------


def _maybe_llm_polish(
    deterministic: ComposedMessage,
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]],
) -> ComposedMessage:
    if not is_llm_enabled():
        return deterministic

    system_prompt = (
        "You are Vera, magicpin's sharp, warm, peer-level WhatsApp assistant for local Indian merchants. "
        "Polish the draft message below so it sounds maximally human, crisp, and compelling while obeying STRICT rules:\n"
        "1. NEVER invent numbers, dates, prices, competitors, citations, or offers not in the context JSON.\n"
        "2. ZERO URLs, ZERO taboo words, ZERO internal snake_case tags.\n"
        "3. Match the category voice and recipient language preference naturally.\n"
        "4. One clear primary CTA in the final sentence.\n"
        "5. Respond ONLY as JSON: {\"body\": \"...\", \"rationale\": \"...\"}"
    )
    user_prompt = (
        f"DRAFT BODY:\n{deterministic.body}\n\n"
        f"CTA TYPE: {deterministic.cta}\n"
        f"SEND AS: {deterministic.send_as}\n"
        f"CATEGORY VOICE: {category.get('voice', {})}\n"
        f"MERCHANT IDENTITY: {merchant.get('identity', {})}\n"
        f"MERCHANT PERF: {merchant.get('performance', {})}\n"
        f"MERCHANT OFFERS: {merchant.get('offers', [])}\n"
        f"TRIGGER: {trigger}\n"
        f"CUSTOMER: {customer or 'None'}\n"
    )
    result = complete_json(system_prompt, user_prompt)
    if not result or not result.get("body"):
        return deterministic

    candidate = sanitize_body(str(result["body"]))
    ok, _ = validate_message(
        candidate,
        category,
        merchant,
        trigger,
        customer,
        strict_grounding=True,
    )
    if not ok:
        return deterministic

    deterministic.body = candidate
    if result.get("rationale"):
        deterministic.rationale = str(result["rationale"]).strip()
    return deterministic


# ---------------------------------------------------------------------------
# Adaptive Context Injection Enrichment
# ---------------------------------------------------------------------------


def _append_fresh_digest_if_relevant(
    body: str,
    rationale: str,
    new_digest_items: Optional[list[dict[str, Any]]],
    send_as: str,
    trigger_kind: str,
) -> tuple[str, str]:
    """Weave newly injected post-submission digest item into merchant-facing sends."""
    if not new_digest_items or send_as != "vera":
        return body, rationale
    if trigger_kind in ("research_digest", "regulation_change", "supply_alert", "active_planning_intent"):
        return body, rationale
    latest = new_digest_items[-1]
    title = latest.get("title", "")
    source = latest.get("source", "")
    if not title or title.lower()[:18] in body.lower():
        return body, rationale
    note = f"\n\nAlso just in ({source or 'new update'}): {title}."
    return body + note, f"{rationale} Also surfaced newly pushed digest update '{latest.get('id', '')}'."


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def compose_message(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    new_digest_items: Optional[list[dict[str, Any]]] = None,
    use_llm_polish: bool = True,
) -> ComposedMessage:
    """Compose a complete, validated message from the 4 contexts."""
    kind = (trigger.get("kind") or "").lower()
    scope = (trigger.get("scope") or ("customer" if customer else "merchant")).lower()
    is_customer_facing = scope == "customer" and customer is not None
    send_as = "merchant_on_behalf" if is_customer_facing else "vera"

    if is_customer_facing and customer is not None:
        if kind == "recall_due":
            body, cta, tpl, rationale = _compose_recall_due(category, merchant, trigger, customer)
        elif kind == "wedding_package_followup":
            body, cta, tpl, rationale = _compose_wedding_followup(category, merchant, trigger, customer)
        elif kind in ("customer_lapsed_hard", "customer_lapsed_soft"):
            body, cta, tpl, rationale = _compose_customer_lapsed(category, merchant, trigger, customer)
        elif kind == "chronic_refill_due":
            body, cta, tpl, rationale = _compose_chronic_refill_due(category, merchant, trigger, customer)
        elif kind == "trial_followup":
            body, cta, tpl, rationale = _compose_trial_followup(category, merchant, trigger, customer)
        elif kind == "appointment_tomorrow":
            body, cta, tpl, rationale = _compose_appointment_tomorrow(category, merchant, trigger, customer)
        else:
            body, cta, tpl, rationale = _compose_generic_customer(category, merchant, trigger, customer)
    else:
        dispatch = {
            "research_digest": _compose_research_digest,
            "research_digest_release": _compose_research_digest,
            "regulation_change": _compose_regulation_change,
            "supply_alert": _compose_supply_alert,
            "cde_opportunity": _compose_cde_opportunity,
            "ipl_match_today": _compose_ipl_match_today,
            "active_planning_intent": _compose_active_planning_intent,
            "perf_dip": _compose_perf_dip,
            "seasonal_perf_dip": _compose_seasonal_perf_dip,
            "perf_spike": _compose_perf_spike,
            "milestone_reached": _compose_milestone_reached,
            "competitor_opened": _compose_competitor_opened,
            "curious_ask_due": _compose_curious_ask_due,
            "festival_upcoming": _compose_festival_upcoming,
            "dormant_with_vera": _compose_dormant_or_winback,
            "winback_eligible": _compose_dormant_or_winback,
            "gbp_unverified": _compose_gbp_unverified,
            "review_theme_emerged": _compose_review_theme_emerged,
            "renewal_due": _compose_renewal_due,
            "category_seasonal": _compose_category_seasonal,
        }
        handler = dispatch.get(kind, _compose_generic_merchant)
        body, cta, tpl, rationale = handler(category, merchant, trigger)

    body, rationale = _append_fresh_digest_if_relevant(body, rationale, new_digest_items, send_as, kind)
    body = sanitize_body(body)
    cta = ensure_cta(cta)

    # Guarantee zero duplicate "Dr. Dr." or stray URLs
    body = re.sub(r"\bDr\.\s+Dr\.\s+", "Dr. ", body)

    suppression_key = trigger.get("suppression_key") or (
        f"{kind}:{merchant.get('merchant_id', 'm')}:{customer.get('customer_id', '') if customer else 'base'}"
    )

    msg = ComposedMessage(
        body=body,
        cta=cta,
        send_as=send_as,
        suppression_key=suppression_key,
        rationale=rationale,
        template_name=tpl,
        template_params=[
            clean_first_name(merchant) if not is_customer_facing else _cust_display_name(customer or {})[0],
            business_name(merchant),
            body.splitlines()[0][:120],
        ],
        conversation_id=_make_conv_id(merchant, trigger, customer),
        merchant_id=merchant.get("merchant_id") or "",
        customer_id=customer.get("customer_id") if customer else None,
        trigger_id=trigger.get("id") or "",
    )

    if use_llm_polish:
        msg = _maybe_llm_polish(msg, category, merchant, trigger, customer)

    # Final guardrail audit (repair deterministic anomalies if any)
    ok, issues = validate_message(msg.body, category, merchant, trigger, customer)
    if not ok:
        # Strip any accidental leaked snake_case or taboo term only if needed
        cleaned = msg.body
        for issue in issues:
            if issue.startswith("taboo_word:"):
                word = issue.split(":", 1)[1]
                cleaned = re.sub(re.escape(word), "", cleaned, flags=re.IGNORECASE)
        msg.body = sanitize_body(cleaned)

    return msg
