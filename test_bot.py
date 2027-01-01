"""Comprehensive pytest suite for Vera Message Engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import bot
from conversation_handlers import ConversationState, detect_turn_language, respond
from validator import validate_message

EXPANDED = Path(__file__).parent / "expanded"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def reset_store():
    bot.store.teardown()
    yield
    bot.store.teardown()


@pytest.fixture
def client():
    return TestClient(bot.app)


def test_healthz_and_metadata(client):
    r = client.get("/v1/healthz")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}

    m = client.get("/v1/metadata")
    assert m.status_code == 200
    md = m.json()
    for k in ("team_name", "team_members", "model", "approach", "contact_email", "version", "submitted_at"):
        assert k in md


def test_context_idempotency_and_version_bump(client):
    cat = load_json(EXPANDED / "categories" / "dentists.json")
    payload = {"scope": "category", "context_id": "dentists", "version": 1, "payload": cat, "delivered_at": "2026-04-26T10:00:00Z"}

    r1 = client.post("/v1/context", json=payload)
    assert r1.status_code == 200
    assert r1.json()["accepted"] is True

    # Re-post same version -> 409 stale_version
    r2 = client.post("/v1/context", json=payload)
    assert r2.status_code == 409
    assert r2.json()["accepted"] is False
    assert r2.json()["reason"] == "stale_version"
    assert r2.json()["current_version"] == 1

    # Bump version -> 200 accepted
    payload_v2 = {**payload, "version": 2}
    r3 = client.post("/v1/context", json=payload_v2)
    assert r3.status_code == 200
    assert r3.json()["accepted"] is True

    # Lower version -> 409 stale_version
    payload_old = {**payload, "version": 1}
    r4 = client.post("/v1/context", json=payload_old)
    assert r4.status_code == 409
    assert r4.json()["current_version"] == 2

    # Invalid scope -> 400
    bad = {**payload, "scope": "invalid_scope", "version": 3}
    r5 = client.post("/v1/context", json=bad)
    assert r5.status_code == 400
    assert r5.json()["reason"] == "invalid_scope"


def test_payload_size_limit(client):
    huge = {"scope": "category", "context_id": "big", "version": 1, "payload": {"blob": "x" * (510 * 1024)}}
    r = client.post("/v1/context", json=huge)
    assert r.status_code == 413


def test_compose_all_30_pairs_deterministic_and_valid():
    pairs = load_json(EXPANDED / "test_pairs.json")["pairs"]
    assert len(pairs) == 30
    for pair in pairs:
        trg = load_json(EXPANDED / "triggers" / f"{pair['trigger_id']}.json")
        m = load_json(EXPANDED / "merchants" / f"{pair['merchant_id']}.json")
        cat = load_json(EXPANDED / "categories" / f"{m['category_slug']}.json")
        cust = load_json(EXPANDED / "customers" / f"{pair['customer_id']}.json") if pair.get("customer_id") else None

        out1 = bot.compose(cat, m, trg, cust)
        out2 = bot.compose(cat, m, trg, cust)
        assert out1 == out2, f"Non-deterministic output on {pair['test_id']}"
        ok, issues = validate_message(out1["body"], cat, m, trg, cust)
        assert ok, f"Validation failed on {pair['test_id']}: {issues}\nBODY: {out1['body']}"


def test_contrarian_ipl_saturday_insight():
    cat = load_json(EXPANDED / "categories" / "restaurants.json")
    m = load_json(EXPANDED / "merchants" / "m_005_pizzajunction_restaurant_delhi.json")
    trg = load_json(EXPANDED / "triggers" / "trg_010_ipl_match_delhi.json")
    out = bot.compose(cat, m, trg)
    low = out["body"].lower()
    assert "12%" in low
    assert "delivery" in low
    assert "buy 1 pizza get 1 free" in low


def test_dci_compliance_and_research_digest():
    cat = load_json(EXPANDED / "categories" / "dentists.json")
    m = load_json(EXPANDED / "merchants" / "m_001_drmeera_dentist_delhi.json")
    t_res = load_json(EXPANDED / "triggers" / "trg_001_research_digest_dentists.json")
    t_comp = load_json(EXPANDED / "triggers" / "trg_002_compliance_dci_radiograph.json")

    o_res = bot.compose(cat, m, t_res)
    assert "2,100" in o_res["body"] or "2100" in o_res["body"]
    assert "38%" in o_res["body"]
    assert "124" in o_res["body"]
    assert "JIDA" in o_res["body"]

    o_comp = bot.compose(cat, m, t_comp)
    assert "1.5" in o_comp["body"] and "1.0" in o_comp["body"]
    assert "E-speed" in o_comp["body"]


def test_adaptive_context_injection(client):
    cat = load_json(EXPANDED / "categories" / "salons.json")
    m = load_json(EXPANDED / "merchants" / "m_003_studio11_salon_hyderabad.json")
    trg = load_json(EXPANDED / "triggers" / "trg_008_curious_ask_studio11.json")

    client.post("/v1/context", json={"scope": "category", "context_id": "salons", "version": 1, "payload": cat})
    client.post("/v1/context", json={"scope": "merchant", "context_id": m["merchant_id"], "version": 1, "payload": m})
    client.post("/v1/context", json={"scope": "trigger", "context_id": trg["id"], "version": 1, "payload": trg})

    # Push version 2 of category with a brand-new digest item
    cat_v2 = {**cat, "digest": list(cat["digest"]) + [{
        "id": "d_new_2026_test",
        "kind": "trend",
        "title": "Monsoon scalp detox searches jumped 55% in Hyderabad",
        "source": "Google Trends May 2026",
        "summary": "High humidity driving demand.",
        "actionable": "Add scalp detox combo",
    }]}
    r = client.post("/v1/context", json={"scope": "category", "context_id": "salons", "version": 2, "payload": cat_v2})
    assert r.status_code == 200

    tick = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": [trg["id"]]})
    assert tick.status_code == 200
    actions = tick.json()["actions"]
    assert len(actions) == 1
    assert "Monsoon scalp detox" in actions[0]["body"]

    # Re-tick same trigger -> suppressed (no duplicate spam!)
    tick2 = client.post("/v1/tick", json={"now": "2026-04-26T10:40:00Z", "available_triggers": [trg["id"]]})
    assert tick2.json()["actions"] == []


def test_auto_reply_hell_cross_conversation(client):
    """Matches judge_simulator.py behavior: different conv_ids for same merchant."""
    m = load_json(EXPANDED / "merchants" / "m_001_drmeera_dentist_delhi.json")
    client.post("/v1/context", json={"scope": "merchant", "context_id": m["merchant_id"], "version": 1, "payload": m})
    msg = "Thank you for contacting us! Our team will respond shortly."

    actions = []
    for i in range(1, 5):
        r = client.post("/v1/reply", json={
            "conversation_id": f"conv_auto_{i}",
            "merchant_id": m["merchant_id"],
            "from_role": "merchant",
            "message": msg,
            "turn_number": i + 1,
        })
        assert r.status_code == 200
        actions.append(r.json()["action"])

    assert actions[0] == "send"
    assert actions[1] == "wait"
    assert actions[2] == "end"


def test_intent_transition_action_mode(client):
    cat = load_json(EXPANDED / "categories" / "dentists.json")
    m = load_json(EXPANDED / "merchants" / "m_001_drmeera_dentist_delhi.json")
    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": cat})
    client.post("/v1/context", json={"scope": "merchant", "context_id": m["merchant_id"], "version": 1, "payload": m})

    r = client.post("/v1/reply", json={
        "conversation_id": "conv_intent_1",
        "merchant_id": m["merchant_id"],
        "from_role": "merchant",
        "message": "Ok lets do it. Whats next?",
        "turn_number": 2,
    })
    assert r.status_code == 200
    body_low = r.json()["body"].lower()
    assert any(w in body_low for w in ("done", "sending", "draft", "here", "confirm", "next"))
    assert not any(w in body_low for w in ("would you", "do you", "can you tell", "what if", "how about"))


def test_hostile_optout_and_future_suppression(client):
    cat = load_json(EXPANDED / "categories" / "dentists.json")
    m = load_json(EXPANDED / "merchants" / "m_002_bharat_dentist_mumbai.json")
    trg = load_json(EXPANDED / "triggers" / "trg_004_perf_dip_bharat.json")
    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": cat})
    client.post("/v1/context", json={"scope": "merchant", "context_id": m["merchant_id"], "version": 1, "payload": m})
    client.post("/v1/context", json={"scope": "trigger", "context_id": trg["id"], "version": 1, "payload": trg})

    r = client.post("/v1/reply", json={
        "conversation_id": "conv_hostile",
        "merchant_id": m["merchant_id"],
        "from_role": "merchant",
        "message": "Stop messaging me. This is useless spam.",
        "turn_number": 2,
    })
    assert r.status_code == 200
    assert r.json()["action"] == "end"

    # Subsequent tick must NOT spam opted-out merchant
    tick = client.post("/v1/tick", json={"now": "2026-04-26T12:00:00Z", "available_triggers": [trg["id"]]})
    assert tick.json()["actions"] == []


def test_offtopic_gst_redirect_and_language_switch(client):
    m = load_json(EXPANDED / "merchants" / "m_001_drmeera_dentist_delhi.json")
    cat = load_json(EXPANDED / "categories" / "dentists.json")
    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": cat})
    client.post("/v1/context", json={"scope": "merchant", "context_id": m["merchant_id"], "version": 1, "payload": m})

    r = client.post("/v1/reply", json={
        "conversation_id": "conv_curveball",
        "merchant_id": m["merchant_id"],
        "from_role": "merchant",
        "message": "Btw can you also help me with my GST filing this month?",
        "turn_number": 2,
    })
    assert r.status_code == 200
    assert r.json()["action"] == "send"
    assert "gst" in r.json()["body"].lower()
    assert "specialist" in r.json()["body"].lower()

    assert detect_turn_language("Mujhe magicpin judna hai") == "hi-en"
    assert detect_turn_language("हाँ मुझे भेज दो") == "hi"
    assert detect_turn_language("Please share the abstract") == "en"


def test_standalone_respond_interface():
    cat = load_json(EXPANDED / "categories" / "dentists.json")
    m = load_json(EXPANDED / "merchants" / "m_001_drmeera_dentist_delhi.json")
    trg = load_json(EXPANDED / "triggers" / "trg_001_research_digest_dentists.json")
    st = ConversationState(conversation_id="conv_standalone", merchant=m, category=cat, trigger=trg)
    r = respond(st, "Mujhe magicpin judna hai")
    assert r["action"] == "send"
    assert "onboarding" in r["body"].lower()


def test_teardown_clears_state(client):
    cat = load_json(EXPANDED / "categories" / "dentists.json")
    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": cat})
    assert client.get("/v1/healthz").json()["contexts_loaded"]["category"] == 1
    r = client.post("/v1/teardown")
    assert r.status_code == 200
    assert client.get("/v1/healthz").json()["contexts_loaded"]["category"] == 0
