"""Interactive Vera Studio UI + isolated /demo/* endpoints (never touches /v1/* judge state)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from composer import compose_message
from conversation_handlers import handle_reply
from store import StateStore

BASE_DIR = Path(__file__).parent
EXPANDED_DIR = BASE_DIR / "expanded"
SUBMISSION_PATH = BASE_DIR / "submission.jsonl"

router = APIRouter()
_demo_store = StateStore()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_dataset_cache() -> dict[str, Any]:
    categories: dict[str, Any] = {}
    merchants: dict[str, Any] = {}
    customers: dict[str, Any] = {}
    triggers: dict[str, Any] = {}

    if (EXPANDED_DIR / "categories").exists():
        for fp in sorted((EXPANDED_DIR / "categories").glob("*.json")):
            d = _load_json(fp)
            categories[d["slug"]] = d
    if (EXPANDED_DIR / "merchants").exists():
        for fp in sorted((EXPANDED_DIR / "merchants").glob("*.json")):
            d = _load_json(fp)
            merchants[d["merchant_id"]] = d
    if (EXPANDED_DIR / "customers").exists():
        for fp in sorted((EXPANDED_DIR / "customers").glob("*.json")):
            d = _load_json(fp)
            customers[d["customer_id"]] = d
    if (EXPANDED_DIR / "triggers").exists():
        for fp in sorted((EXPANDED_DIR / "triggers").glob("*.json")):
            d = _load_json(fp)
            triggers[d["id"]] = d

    submissions = []
    if SUBMISSION_PATH.exists():
        for line in SUBMISSION_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                submissions.append(json.loads(line))

    pairs = []
    tp = EXPANDED_DIR / "test_pairs.json"
    if tp.exists():
        pairs = _load_json(tp).get("pairs", [])

    return {
        "categories": categories,
        "merchants": merchants,
        "customers": customers,
        "triggers": triggers,
        "submissions": submissions,
        "pairs": pairs,
    }


def _ensure_demo_loaded() -> dict[str, Any]:
    data = _load_dataset_cache()
    if _demo_store.context_counts()["category"] == 0:
        for slug, c in data["categories"].items():
            _demo_store.put_context("category", slug, 1, c)
        for mid, m in data["merchants"].items():
            _demo_store.put_context("merchant", mid, 1, m)
        for cid, cu in data["customers"].items():
            _demo_store.put_context("customer", cid, 1, cu)
        for tid, t in data["triggers"].items():
            _demo_store.put_context("trigger", tid, 1, t)
    return data


@router.get("/demo/data")
async def demo_data() -> dict[str, Any]:
    data = _ensure_demo_loaded()
    merchants_summary = [
        {
            "id": mid,
            "name": (m.get("identity") or {}).get("name", mid),
            "owner": (m.get("identity") or {}).get("owner_first_name", ""),
            "city": (m.get("identity") or {}).get("city", ""),
            "locality": (m.get("identity") or {}).get("locality", ""),
            "category": m.get("category_slug", ""),
        }
        for mid, m in list(data["merchants"].items())
    ]
    triggers_summary = [
        {
            "id": tid,
            "kind": t.get("kind", ""),
            "scope": t.get("scope", "merchant"),
            "source": t.get("source", ""),
            "urgency": t.get("urgency", 1),
            "merchant_id": t.get("merchant_id", ""),
            "customer_id": t.get("customer_id"),
            "placeholder": bool((t.get("payload") or {}).get("placeholder")),
        }
        for tid, t in list(data["triggers"].items())
    ]
    pair_map = {p["test_id"]: p for p in data["pairs"]}
    enriched_subs = []
    for s in data["submissions"]:
        p = pair_map.get(s["test_id"], {})
        m = data["merchants"].get(p.get("merchant_id", ""), {})
        t = data["triggers"].get(p.get("trigger_id", ""), {})
        enriched_subs.append({
            **s,
            "merchant_name": (m.get("identity") or {}).get("name", p.get("merchant_id", "")),
            "category": m.get("category_slug", ""),
            "trigger_kind": t.get("kind", ""),
            "merchant_id": p.get("merchant_id", ""),
            "trigger_id": p.get("trigger_id", ""),
            "customer_id": p.get("customer_id"),
        })
    return {
        "counts": {
            "categories": len(data["categories"]),
            "merchants": len(data["merchants"]),
            "customers": len(data["customers"]),
            "triggers": len(data["triggers"]),
            "submissions": len(data["submissions"]),
        },
        "merchants": merchants_summary,
        "triggers": triggers_summary,
        "submissions": enriched_subs,
    }


class DemoComposeReq(BaseModel):
    merchant_id: str
    trigger_id: str
    customer_id: Optional[str] = None


@router.post("/demo/compose")
async def demo_compose(req: DemoComposeReq) -> dict[str, Any]:
    data = _ensure_demo_loaded()
    m = data["merchants"].get(req.merchant_id)
    t = data["triggers"].get(req.trigger_id)
    if not (m and t):
        return {"error": "Merchant or trigger not found"}
    cat = data["categories"].get(m.get("category_slug", ""), {})
    cust = data["customers"].get(req.customer_id) if req.customer_id else None
    msg = compose_message(cat, m, t, cust, use_llm_polish=False)
    return {
        **msg.to_compose_dict(),
        "conversation_id": msg.conversation_id,
        "template_name": msg.template_name,
        "category": m.get("category_slug", ""),
        "merchant_name": (m.get("identity") or {}).get("name", ""),
        "locality": (m.get("identity") or {}).get("locality", ""),
        "customer_name": ((cust or {}).get("identity") or {}).get("name") if cust else None,
        "trigger_kind": t.get("kind", ""),
        "trigger_payload": t.get("payload", {}),
        "merchant_perf": m.get("performance", {}),
        "merchant_offers": m.get("offers", []),
    }


class DemoReplyReq(BaseModel):
    conversation_id: str
    merchant_id: str
    customer_id: Optional[str] = None
    message: str
    turn_number: int = 2
    reset: bool = False


@router.post("/demo/reply")
async def demo_reply(req: DemoReplyReq) -> dict[str, Any]:
    _ensure_demo_loaded()
    if req.reset:
        _demo_store.reset_auto_reply_count(req.merchant_id, req.conversation_id)
        _demo_store._merchant_opted_out.discard(req.merchant_id)
    return handle_reply(
        store=_demo_store,
        conversation_id=req.conversation_id,
        merchant_id=req.merchant_id,
        customer_id=req.customer_id,
        from_role="merchant",
        message=req.message,
        turn_number=req.turn_number,
    )


@router.post("/demo/reset_chat")
async def demo_reset_chat(req: dict[str, Any]) -> dict[str, Any]:
    mid = req.get("merchant_id")
    cid = req.get("conversation_id", "")
    _demo_store.reset_auto_reply_count(mid, cid)
    if mid:
        _demo_store._merchant_opted_out.discard(mid)
    return {"ok": True}


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Vera Message Engine — magicpin AI Challenge</title>
<style>
  :root {
    --forest: #1e4d40;
    --forest-dark: #15382f;
    --sage: #e8f1ee;
    --pink: #e61e64;
    --bg: #f8f7f3;
    --card: #ffffff;
    --border: #e5e2d9;
    --text: #1c2420;
    --muted: #626d68;
    --wa-bg: #efeae2;
    --wa-out: #d9fdd3;
    --wa-in: #ffffff;
    --warn: #d97706;
    --bad: #dc2626;
    --ok: #16a34a;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
  }
  header {
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 14px 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 10;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo {
    background: var(--forest);
    color: #fff;
    font-weight: 800;
    letter-spacing: 0.5px;
    padding: 8px 12px;
    border-radius: 10px;
    font-size: 14px;
  }
  .brand small { color: var(--muted); font-size: 13px; display: block; }
  .brand strong { font-size: 15px; }
  .header-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    text-decoration: none;
  }
  .pill.live { background: #ecfdf3; border-color: #bbf7d0; color: #166534; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--ok); }
  .btn-pink {
    background: var(--pink);
    color: #fff;
    border: none;
    padding: 8px 14px;
    border-radius: 8px;
    font-weight: 600;
    font-size: 13px;
    cursor: pointer;
    text-decoration: none;
  }
  .btn-primary {
    background: var(--forest);
    color: #fff;
    border: none;
    padding: 9px 15px;
    border-radius: 8px;
    font-weight: 600;
    font-size: 13px;
    cursor: pointer;
  }
  .btn-primary:hover { background: var(--forest-dark); }
  .btn-ghost {
    background: #fff;
    color: var(--text);
    border: 1px solid var(--border);
    padding: 6px 11px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .btn-ghost:hover { background: var(--sage); border-color: #c2d6cf; }
  main { max-width: 1240px; margin: 0 auto; padding: 24px 28px 60px; }
  .hero {
    background: linear-gradient(125deg, var(--forest-dark), var(--forest) 65%, #2b6b59);
    color: #fff;
    border-radius: 16px;
    padding: 26px 30px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    flex-wrap: wrap;
    margin-bottom: 20px;
  }
  .hero h1 { margin: 0 0 6px; font-size: 28px; letter-spacing: -0.4px; }
  .hero p { margin: 0; color: #d8e9e3; max-width: 640px; font-size: 14px; line-height: 1.5; }
  .stats { display: grid; grid-template-columns: repeat(4, minmax(110px, 1fr)); gap: 10px; }
  .stat {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 12px;
    padding: 12px 14px;
    text-align: center;
  }
  .stat strong { font-size: 22px; display: block; }
  .stat span { font-size: 11px; color: #d8e9e3; text-transform: uppercase; letter-spacing: 0.4px; }
  .tabs { display: flex; gap: 8px; margin-bottom: 18px; flex-wrap: wrap; }
  .tab {
    padding: 9px 16px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--muted);
    font-weight: 600;
    font-size: 13px;
    cursor: pointer;
  }
  .tab.active { background: var(--forest); color: #fff; border-color: var(--forest); }
  .panel { display: none; }
  .panel.active { display: block; }
  .grid-2 { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 18px; }
  @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } .stats { grid-template-columns: repeat(2, 1fr); } }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
  }
  .card h2 { margin: 0 0 12px; font-size: 16px; display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .label { display: block; font-size: 12px; font-weight: 600; color: var(--muted); margin: 12px 0 5px; }
  select, input[type="text"] {
    width: 100%;
    padding: 10px 12px;
    border-radius: 9px;
    border: 1px solid var(--border);
    font-size: 13px;
    background: #fff;
    color: var(--text);
  }
  .wa-box {
    background: var(--wa-bg);
    border-radius: 12px;
    padding: 16px;
    min-height: 220px;
    max-height: 410px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 10px;
    border: 1px solid #dfd8cb;
  }
  .bubble {
    max-width: 88%;
    padding: 10px 13px;
    border-radius: 12px;
    font-size: 13.5px;
    line-height: 1.48;
    white-space: pre-wrap;
    box-shadow: 0 1px 1px rgba(0,0,0,0.06);
  }
  .bubble.out { background: var(--wa-out); align-self: flex-end; border-top-right-radius: 3px; }
  .bubble.in { background: var(--wa-in); align-self: flex-start; border-top-left-radius: 3px; }
  .bubble.sys { background: #fff7ed; border: 1px solid #fed7aa; color: #9a3412; align-self: center; font-size: 12px; max-width: 96%; }
  .bubble-meta { font-size: 10.5px; color: #54656f; margin-top: 5px; display: flex; gap: 8px; flex-wrap: wrap; }
  .badges { display: flex; gap: 6px; flex-wrap: wrap; margin: 10px 0 6px; }
  .badge {
    font-size: 11px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 999px;
    background: var(--sage);
    color: var(--forest);
  }
  .badge.pink { background: #fce7f3; color: #9d174d; }
  .badge.amber { background: #fef3c7; color: #92400e; }
  .rationale {
    background: #f5f4ef;
    border-left: 3px solid var(--forest);
    padding: 10px 12px;
    border-radius: 0 8px 8px 0;
    font-size: 12.5px;
    color: #36413c;
    margin-top: 10px;
    line-height: 1.45;
  }
  .quick-btns { display: flex; gap: 6px; flex-wrap: wrap; margin: 10px 0; }
  .chat-input { display: flex; gap: 8px; margin-top: 10px; }
  .sub-list { display: grid; gap: 10px; }
  .sub-item {
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    background: #fff;
  }
  .sub-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }
  .sub-body { font-size: 13.5px; line-height: 1.5; white-space: pre-wrap; margin: 6px 0; }
  .sub-rat { font-size: 12px; color: var(--muted); }
  .ep-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }
  .ep-card { border: 1px solid var(--border); border-radius: 10px; padding: 13px 15px; background: #faf9f6; }
  .method { font-weight: 800; font-size: 11px; padding: 2px 7px; border-radius: 5px; margin-right: 6px; }
  .GET { background: #dbeafe; color: #1e40af; }
  .POST { background: #dcfce7; color: #166534; }
  code { background: #f1f0eb; padding: 2px 6px; border-radius: 5px; font-size: 12px; }
  .filter-bar { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; align-items: center; }
  .filter-bar input { max-width: 280px; }
  .filter-bar select { max-width: 180px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo">VERA</div>
    <div>
      <strong>Vera Message Engine</strong>
      <small>by magicpin AI Challenge • 4-Context Studio</small>
    </div>
  </div>
  <div class="header-right">
    <span class="pill live"><span class="dot"></span> Live on :8081</span>
    <a class="pill" href="/v1/healthz" target="_blank">/v1/healthz</a>
    <a class="pill" href="/v1/metadata" target="_blank">/v1/metadata</a>
    <a class="btn-pink" href="/docs" target="_blank">Swagger API Docs ↗</a>
  </div>
</header>

<main>
  <section class="hero">
    <div>
      <h1>Build the message engine behind Vera.</h1>
      <p>Deterministic, context-grounded, humanized WhatsApp assistant across 5 local verticals. Zero URLs, zero taboo words, zero fabricated numbers, and full multi-turn replay handling.</p>
    </div>
    <div class="stats">
      <div class="stat"><strong id="st-cat">5</strong><span>Categories</span></div>
      <div class="stat"><strong id="st-mer">50</strong><span>Merchants</span></div>
      <div class="stat"><strong id="st-cust">200</strong><span>Customers</span></div>
      <div class="stat"><strong id="st-trg">100</strong><span>Triggers</span></div>
    </div>
  </section>

  <div class="tabs">
    <button class="tab active" data-tab="playground">Message Composer &amp; Simulator</button>
    <button class="tab" data-tab="submissions">All 30 Canonical Submissions</button>
    <button class="tab" data-tab="endpoints">API Contract &amp; Health</button>
  </div>

  <!-- TAB 1: PLAYGROUND -->
  <section id="panel-playground" class="panel active">
    <div class="grid-2">
      <div class="card">
        <h2>Compose from 4 Contexts <span class="badge">compose(cat, mer, trg, cust?)</span></h2>
        <label class="label">1. Pick a Canonical Test Pair (Quick Preset)</label>
        <select id="preset-select"></select>

        <label class="label">2. Trigger</label>
        <select id="trigger-select"></select>

        <label class="label">3. Merchant</label>
        <select id="merchant-select"></select>

        <div style="margin-top:14px; display:flex; gap:8px; align-items:center;">
          <button class="btn-primary" id="compose-btn">Compose Message</button>
          <span id="compose-status" style="font-size:12px; color:var(--muted);"></span>
        </div>

        <div class="badges" id="msg-badges"></div>
        <div class="rationale" id="msg-rationale">Pick a preset or trigger above to inspect Vera's reasoning.</div>
        <div id="context-summary" style="margin-top:12px; font-size:12px; color:var(--muted); line-height:1.5;"></div>
      </div>

      <div class="card">
        <h2>
          Live WhatsApp Simulator
          <button class="btn-ghost" id="reset-chat-btn">Reset Thread</button>
        </h2>
        <div class="wa-box" id="wa-box">
          <div class="bubble sys">Select a trigger on the left to start the conversation.</div>
        </div>
        <div class="quick-btns">
          <button class="btn-ghost" data-quick="Ok lets do it. Whats next?">Intent: "Let's do it"</button>
          <button class="btn-ghost" data-quick="Mujhe magicpin judna hai">Hinglish: Join Intent</button>
          <button class="btn-ghost" data-quick="Thank you for contacting us! Our team will respond shortly.">Auto-Reply (click 3×)</button>
          <button class="btn-ghost" data-quick="Btw can you also help me with my GST filing this month?">Curveball: GST</button>
          <button class="btn-ghost" data-quick="Stop messaging me. This is useless spam.">Hostile Opt-Out</button>
        </div>
        <div class="chat-input">
          <input type="text" id="reply-input" placeholder="Type a merchant reply (English or Hinglish)..." />
          <button class="btn-primary" id="send-reply-btn">Send</button>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: SUBMISSIONS -->
  <section id="panel-submissions" class="panel">
    <div class="card">
      <h2>30 Canonical Test Pairs (<code>submission.jsonl</code>) <span class="badge">30/30 Validated</span></h2>
      <div class="filter-bar">
        <input type="text" id="sub-search" placeholder="Search merchant, trigger, or copy..." />
        <select id="sub-cat">
          <option value="">All Categories</option>
          <option value="dentists">Dentists</option>
          <option value="salons">Salons</option>
          <option value="restaurants">Restaurants</option>
          <option value="gyms">Gyms</option>
          <option value="pharmacies">Pharmacies</option>
        </select>
        <select id="sub-sendas">
          <option value="">All Audiences</option>
          <option value="vera">vera (merchant-facing)</option>
          <option value="merchant_on_behalf">merchant_on_behalf (customer)</option>
        </select>
        <span id="sub-count" style="font-size:12px; color:var(--muted);"></span>
      </div>
      <div class="sub-list" id="sub-list"></div>
    </div>
  </section>

  <!-- TAB 3: ENDPOINTS -->
  <section id="panel-endpoints" class="panel">
    <div class="card">
      <h2>Official Judge Harness Endpoints</h2>
      <div class="ep-grid">
        <div class="ep-card"><span class="method GET">GET</span><code>/v1/healthz</code><p style="font-size:12.5px;color:var(--muted);margin:8px 0 0;">Liveness probe &amp; loaded context counts.</p></div>
        <div class="ep-card"><span class="method GET">GET</span><code>/v1/metadata</code><p style="font-size:12.5px;color:var(--muted);margin:8px 0 0;">Team info, model mode, and composition approach.</p></div>
        <div class="ep-card"><span class="method POST">POST</span><code>/v1/context</code><p style="font-size:12.5px;color:var(--muted);margin:8px 0 0;">Idempotent versioned store (<code>409 stale_version</code>, 500 KB cap).</p></div>
        <div class="ep-card"><span class="method POST">POST</span><code>/v1/tick</code><p style="font-size:12.5px;color:var(--muted);margin:8px 0 0;">Urgency-ranked proactive actions (max 20/tick, suppressed).</p></div>
        <div class="ep-card"><span class="method POST">POST</span><code>/v1/reply</code><p style="font-size:12.5px;color:var(--muted);margin:8px 0 0;">Multi-turn router: auto-reply, intent, hostile, curveball.</p></div>
        <div class="ep-card"><span class="method POST">POST</span><code>/v1/teardown</code><p style="font-size:12.5px;color:var(--muted);margin:8px 0 0;">Cleanly wipes all in-memory state after evaluation.</p></div>
      </div>
      <div class="rationale" style="margin-top:16px;">
        <strong>Judge Simulator Note:</strong> Open <code>magicpin-ai-challenge (1)/judge_simulator.py</code>, set <code>BOT_URL = "http://localhost:8081"</code> and your <code>LLM_PROVIDER</code> + <code>LLM_API_KEY</code>, then run <code>python judge_simulator.py</code>. This dashboard uses isolated <code>/demo/*</code> routes so browsing never pollutes <code>/v1/*</code> judge state.
      </div>
    </div>
  </section>
</main>

<script>
let DATA = null;
let ACTIVE = { merchant_id: null, trigger_id: null, customer_id: null, conv_id: "demo_conv", turn: 2 };

document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("panel-" + btn.dataset.tab).classList.add("active");
  });
});

function addBubble(kind, text, meta="") {
  const box = document.getElementById("wa-box");
  const div = document.createElement("div");
  div.className = "bubble " + kind;
  div.textContent = text;
  if (meta) {
    const m = document.createElement("div");
    m.className = "bubble-meta";
    m.textContent = meta;
    div.appendChild(m);
  }
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

async function runCompose(merchant_id, trigger_id, customer_id=null) {
  const st = document.getElementById("compose-status");
  st.textContent = "Composing...";
  const res = await fetch("/demo/compose", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ merchant_id, trigger_id, customer_id }),
  });
  const out = await res.json();
  st.textContent = out.error ? out.error : "Composed in < 5ms";
  if (out.error) return;

  ACTIVE = { merchant_id, trigger_id, customer_id, conv_id: out.conversation_id || "demo_conv", turn: 2 };
  await fetch("/demo/reset_chat", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ merchant_id, conversation_id: ACTIVE.conv_id }),
  });

  const box = document.getElementById("wa-box");
  box.innerHTML = "";
  addBubble("sys", `${out.send_as === "vera" ? "Vera → Merchant" : "Merchant → Customer"} • ${out.trigger_kind} • ${out.merchant_name} (${out.locality})`);
  addBubble("out", out.body, `CTA: ${out.cta} • send_as: ${out.send_as}`);

  document.getElementById("msg-badges").innerHTML = `
    <span class="badge">${out.category}</span>
    <span class="badge ${out.send_as === "merchant_on_behalf" ? "pink" : ""}">${out.send_as}</span>
    <span class="badge amber">${out.cta}</span>
    <span class="badge">${out.template_name}</span>
  `;
  document.getElementById("msg-rationale").innerHTML = `<strong>Rationale:</strong> ${out.rationale}`;
  const perf = out.merchant_perf || {};
  const offers = (out.merchant_offers || []).filter(o => o.status === "active").map(o => o.title).join(", ") || "None";
  document.getElementById("context-summary").innerHTML =
    `<strong>Suppression key:</strong> <code>${out.suppression_key}</code><br>` +
    `<strong>Merchant 30d perf:</strong> ${perf.views ?? "?"} views • ${perf.calls ?? "?"} calls • CTR ${perf.ctr != null ? (perf.ctr*100).toFixed(1)+"%" : "?"}<br>` +
    `<strong>Live offers:</strong> ${offers}`;
}

async function sendReply(msg) {
  if (!msg || !ACTIVE.merchant_id) return;
  addBubble("in", msg, `Turn ${ACTIVE.turn}`);
  const res = await fetch("/demo/reply", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      conversation_id: ACTIVE.conv_id,
      merchant_id: ACTIVE.merchant_id,
      customer_id: ACTIVE.customer_id,
      message: msg,
      turn_number: ACTIVE.turn,
    }),
  });
  const out = await res.json();
  ACTIVE.turn += 1;
  if (out.action === "send") {
    addBubble("out", out.body, `action: send • CTA: ${out.cta} • ${out.rationale}`);
  } else if (out.action === "wait") {
    addBubble("sys", `⏳ WAIT ${out.wait_seconds}s — ${out.rationale}`);
  } else {
    addBubble("sys", `🛑 ENDED — ${out.rationale}`);
  }
}

function renderSubmissions() {
  const q = document.getElementById("sub-search").value.toLowerCase();
  const cat = document.getElementById("sub-cat").value;
  const sa = document.getElementById("sub-sendas").value;
  const filtered = DATA.submissions.filter(s => {
    if (cat && s.category !== cat) return false;
    if (sa && s.send_as !== sa) return false;
    if (q && !(s.body + " " + s.merchant_name + " " + s.trigger_kind + " " + s.test_id).toLowerCase().includes(q)) return false;
    return true;
  });
  document.getElementById("sub-count").textContent = `Showing ${filtered.length} of ${DATA.submissions.length}`;
  document.getElementById("sub-list").innerHTML = filtered.map(s => `
    <div class="sub-item">
      <div class="sub-top">
        <div>
          <strong>${s.test_id}</strong> • ${s.merchant_name}
          <span class="badge" style="margin-left:6px;">${s.category}</span>
          <span class="badge ${s.send_as === "merchant_on_behalf" ? "pink" : ""}">${s.send_as}</span>
          <span class="badge amber">${s.trigger_kind}</span>
        </div>
        <button class="btn-ghost" onclick='openInPlayground("${s.merchant_id}","${s.trigger_id}",${JSON.stringify(s.customer_id || null)})'>Try in Simulator →</button>
      </div>
      <div class="sub-body">${s.body.replace(/</g, "&lt;")}</div>
      <div class="sub-rat"><strong>CTA:</strong> <code>${s.cta}</code> • <strong>Why:</strong> ${s.rationale.replace(/</g, "&lt;")}</div>
    </div>
  `).join("");
}

window.openInPlayground = (mid, tid, cid) => {
  document.querySelector('[data-tab="playground"]').click();
  document.getElementById("merchant-select").value = mid;
  document.getElementById("trigger-select").value = tid;
  runCompose(mid, tid, cid);
};

async function init() {
  const res = await fetch("/demo/data");
  DATA = await res.json();
  document.getElementById("st-cat").textContent = DATA.counts.categories;
  document.getElementById("st-mer").textContent = DATA.counts.merchants;
  document.getElementById("st-cust").textContent = DATA.counts.customers;
  document.getElementById("st-trg").textContent = DATA.counts.triggers;

  const presetSel = document.getElementById("preset-select");
  presetSel.innerHTML = DATA.submissions.map(s =>
    `<option value="${s.test_id}">${s.test_id} — ${s.trigger_kind} (${s.merchant_name})</option>`
  ).join("");
  presetSel.value = "T21";

  const trgSel = document.getElementById("trigger-select");
  trgSel.innerHTML = DATA.triggers.map(t =>
    `<option value="${t.id}">[${t.scope}] ${t.kind} — ${t.id}${t.placeholder ? " (placeholder)" : ""}</option>`
  ).join("");

  const merSel = document.getElementById("merchant-select");
  merSel.innerHTML = DATA.merchants.map(m =>
    `<option value="${m.id}">${m.name} (${m.category}, ${m.locality})</option>`
  ).join("");

  presetSel.addEventListener("change", () => {
    const s = DATA.submissions.find(x => x.test_id === presetSel.value);
    if (!s) return;
    merSel.value = s.merchant_id;
    trgSel.value = s.trigger_id;
    runCompose(s.merchant_id, s.trigger_id, s.customer_id);
  });

  document.getElementById("compose-btn").addEventListener("click", () => {
    const t = DATA.triggers.find(x => x.id === trgSel.value);
    runCompose(merSel.value, trgSel.value, t ? t.customer_id : null);
  });

  document.getElementById("send-reply-btn").addEventListener("click", () => {
    const inp = document.getElementById("reply-input");
    const val = inp.value.trim();
    if (!val) return;
    inp.value = "";
    sendReply(val);
  });

  document.getElementById("reply-input").addEventListener("keydown", e => {
    if (e.key === "Enter") document.getElementById("send-reply-btn").click();
  });

  document.querySelectorAll("[data-quick]").forEach(b => {
    b.addEventListener("click", () => sendReply(b.dataset.quick));
  });

  document.getElementById("reset-chat-btn").addEventListener("click", () => {
    runCompose(ACTIVE.merchant_id, ACTIVE.trigger_id, ACTIVE.customer_id);
  });

  ["sub-search", "sub-cat", "sub-sendas"].forEach(id =>
    document.getElementById(id).addEventListener("input", renderSubmissions)
  );

  renderSubmissions();
  const initial = DATA.submissions.find(x => x.test_id === "T21") || DATA.submissions[0];
  if (initial) {
    merSel.value = initial.merchant_id;
    trgSel.value = initial.trigger_id;
    runCompose(initial.merchant_id, initial.trigger_id, initial.customer_id);
  }
}
init();
</script>
</body>
</html>
"""


@router.get("/", response_class=HTMLResponse)
async def studio_ui() -> HTMLResponse:
    return HTMLResponse(content=DASHBOARD_HTML)
