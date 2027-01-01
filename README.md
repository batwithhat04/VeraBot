# Vera Message Engine — magicpin AI Challenge

A stateful, deterministic, humanized WhatsApp message engine built on magicpin's **4-context composition framework** (`Category × Merchant × Trigger × Customer?`). Runs out of the box in **< 5ms per tick** with zero hallucination risk, includes an interactive **Vera Studio** web dashboard, and supports optional `temperature=0` LLM polish (Groq / OpenAI / Anthropic / Gemini / DeepSeek / OpenRouter) guarded by strict grounding validation.

## Why It Stands Out

- **Deterministic-first, zero-timeout core:** Composes every outbound message strictly from the 4 pushed contexts (`Category`, `Merchant`, `Trigger`, `Customer?`) with zero risk of API rate limits (`429`), timeouts (`>30s`), or invented claims.
- **Contrarian domain judgment (not dumb templating):**
  - **Saturday IPL match (`T21`):** Recommends **delivery** over dine-in using the `−12%` Saturday covers insight from `restaurants.json` and leverages the merchant's live BOGO offer.
  - **DCI compliance & JIDA research (`T30` / digest):** Cites exact circulars, dose limits (`1.5 → 1.0 mSv`), trial sizes (`n=2,100`), and merchant cohorts.
  - **Calendar awareness (`T18`):** Recognizes Diwali is 188 days away instead of faking urgency, pivoting to the nearer seasonal window.
  - **Seasonal gym dip reframe:** Calms owners that April–June dips are normal and recommends retention over wasted ad spend.
  - **Placeholder-trigger safety:** Never invents fake competitors, slots, or milestones — falls back cleanly to real merchant metrics, trends, and offers.
- **Humanized, WhatsApp-native copy:** Audited across all 30 canonical pairs (`submission.jsonl`): **`0` robotic labels**, **`0` stacked em-dashes**, natural varied CTAs, respectful senior etiquette (`Namaste` / `Sharma ji`), honorific deduplication (`Dr. Sameer`, never `Dr. Dr.`), and context-correct Hinglish/English/regional switching.
- **Production-grade multi-turn handling:**
  - **Cross-conversation auto-reply detection:** Tracks canned WA Business replies both per `conversation_id` and per `(merchant_id, normalized_message)`, escalating cleanly `send → wait (24h) → end`.
  - **Instant intent transitions:** Switches straight to action (`Done` / `Drafting` / `CONFIRM`) with zero re-qualifying questions.
  - **Hostile opt-out suppression:** Ends politely and suppresses future proactive sends for that merchant.
  - **Off-topic curveball recovery:** Declines out-of-scope asks (e.g., GST filing) gracefully and redirects back to the active thread.
- **Interactive Vera Studio UI (`/`):** Browse all 30 canonical submissions, compose any `Merchant × Trigger` live, and test multi-turn flows in a WhatsApp-style simulator on isolated `/demo/*` routes (never pollutes `/v1/*` judge state).

## Verified Evaluation Results

### 1. Official `judge_simulator.py` (Groq `openai/gpt-oss-120b`)
- **Behavioral & Replay Scenarios (`TEST_SCENARIO = "all"`):**
  - `warmup` — **PASS** (all 5 categories + 5 merchants loaded)
  - `auto_reply` — **PASS** (`send → wait 86400s → end`)
  - `intent` — **PASS** (switched directly to action mode)
  - `hostile` — **PASS** (ended cleanly & suppressed merchant)
- **Full Scoring (`TEST_SCENARIO = "full_evaluation"`):**
  - Real LLM-scored average across the 7 messages scored before Groq free-tier `429`: **`39.3/50` (`79%`)** — highlighted by `gbp_unverified` (**44/50**), `regulation_change` (**42/50**), `winback_eligible` (**42/50**), and `perf_dip` (**41/50**). *(Note: local `judge_simulator.py` omits `category.digest` from its judge prompt, so digest-citing messages like JIDA/IPL are scored more conservatively locally than by the full harness.)*

### 2. Local Automated Checks
- **`generate_submission.py`:** `30/30` canonical pairs pass validation & byte-identical determinism checks.
- **`pytest` (`test_bot.py`):** `13 passed in 0.35s` (idempotency `409`, payload cap `413`, adaptive v2 digest injection, cross-conv auto-replies, intent transition, hostile suppression, GST curveball, Hinglish detection, standalone `respond()`, and teardown).
- **`demo_judge.py` (full 5-phase live HTTP check):** `255/255` base contexts loaded, **`2.9ms` tick latency**, v2 FSSAI adaptive injection **PASS**, all replay tests **PASS**.

## Architecture

| File | Responsibility |
|---|---|
| `bot.py` | FastAPI server (`/v1/healthz`, `/v1/metadata`, `/v1/context`, `/v1/tick`, `/v1/reply`, `/v1/teardown`) + standalone `compose()` function. |
| `composer.py` | 4-context composition engine, domain-judgment handlers, and adaptive digest enrichment. |
| `contexts.py` | `ComposedMessage` dataclass and safe context/language/offer/honorific helpers. |
| `conversation_handlers.py` | Multi-turn state machine + standalone `respond(state, message)` interface. |
| `validator.py` | Guardrail enforcing zero URLs, zero taboo words, zero snake_case leaks, anti-repetition, and strict numeric grounding for LLM mode. |
| `store.py` | Thread-safe versioned store (`409 stale_version`, `500 KB` cap, suppression keys, auto-reply tracker, v1-vs-v2 digest diffing). |
| `llm_client.py` | Optional `temperature=0` multi-provider LLM polish adapter with automatic fallback. |
| `ui.py` | Interactive **Vera Studio** web dashboard and isolated `/demo/*` simulator routes. |
| `expanded/` | Official deterministically expanded dataset (`5` categories, `50` merchants, `200` customers, `100` triggers). |
| `submission.jsonl` | Validated compositions for all 30 canonical test pairs. |

## API Contract

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/v1/healthz` | Liveness probe & loaded context counts |
| `GET` | `/v1/metadata` | Team info, model mode, and approach |
| `POST` | `/v1/context` | Idempotent versioned context push (`409` on stale, `400` on invalid scope, `413` on >500 KB) |
| `POST` | `/v1/tick` | Urgency-ranked proactive sends (max `20/tick`, consent & dedup enforced) |
| `POST` | `/v1/reply` | Multi-turn `send` / `wait` / `end` decision |
| `POST` | `/v1/teardown` | Wipes all in-memory state cleanly |
| `GET` | `/` | Live **Vera Studio** UI (`/docs` for Swagger) |

## Quickstart

```bash
pip install -r requirements.txt
uvicorn bot:app --host 0.0.0.0 --port 8080

# Verification
python generate_submission.py
python -m pytest -v test_bot.py
python demo_judge.py --url http://127.0.0.1:8080
```

To run magicpin's `judge_simulator.py` with Groq without hardcoding secrets:
```powershell
$env:GROQ_API_KEY="your_key_here"
python judge_simulator.py
```

## Deployment (Render / Railway / Docker)

Ready-to-deploy configs are included: `render.yaml`, `Procfile`, and `Dockerfile`.
- **Optional environment variables:** `TEAM_NAME`, `TEAM_MEMBERS`, `CONTACT_EMAIL`. Leave `LLM_API_KEY` unset for deterministic mode (recommended), or set `LLM_PROVIDER=groq`, `LLM_MODEL=openai/gpt-oss-120b`, and `LLM_API_KEY` for guarded optional LLM polish.
- **Strict wall-clock expiry:** Set `VERA_STRICT_EXPIRY=1` if evaluating inside a matching live clock window (defaults to `0` so static 2026 seeds evaluate cleanly against any wall clock).

## What Additional Context Would Help Most

1. **Live merchant schedule & slot inventory:** Real booking calendars for recall and appointment reminders.
2. **Patient/batch dispensing map:** Linking recalled drug batches directly to affected chronic-Rx customers (today Vera honestly cites total chronic-Rx volume rather than guessing a subset).
3. **Historical reply attribution:** Per-vertical reply rates by compulsion lever (social proof vs curiosity vs loss aversion) to rank competing triggers dynamically.
