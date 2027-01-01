# Vera Message Engine — magicpin AI Challenge Submission

A stateful, deterministic, context-grounded WhatsApp message engine built on magicpin's **4-context framework** (`Category × Merchant × Trigger × Customer?`). Works out of the box with zero external API latency/failure risk, and supports optional `temperature=0` LLM polish guarded by strict grounding validation.

## Architecture

| File | Responsibility |
|---|---|
| `bot.py` | FastAPI server exposing all 5 contract endpoints (`/v1/healthz`, `/v1/metadata`, `/v1/context`, `/v1/tick`, `/v1/reply` + `/v1/teardown`) **and** the standalone `compose(category, merchant, trigger, customer=None)` function. |
| `contexts.py` | Typed `ComposedMessage` dataclass and safe context helpers (honorific deduplication, language mode, senior etiquette, digest lookup, offer prioritization, signal humanization). |
| `composer.py` | Trigger-dispatched composition engine with domain judgment (e.g., Saturday IPL = −12% dine-in covers → push delivery instead; April–June gym lull → retention over ad spend; competitor defense on review moat vs price cut; placeholder-trigger safety so no fact is invented). |
| `conversation_handlers.py` | Multi-turn engine handling cross-conversation **auto-reply detection** (`send → wait 24h → end`), **intent transitions** (immediate action execution with zero re-qualifying), **hostile opt-out suppression**, **off-topic redirects** (e.g. GST → polite boundary + thread return), and **per-turn language switching** (English / Hinglish / Devanagari). |
| `validator.py` | Post-composition guardrail enforcing zero inline URLs, zero category taboo words, zero internal snake_case flag leaks, anti-repetition, and strict numeric grounding for optional LLM outputs. |
| `store.py` | Thread-safe in-memory state store supporting idempotent `(scope, context_id, version)` updates (`409 stale_version`), atomic version bumps, 500 KB payload limit (`413`), suppression dedup, baseline-vs-v2 digest diffing (adaptive injection), and `/v1/teardown`. |
| `llm_client.py` | Optional zero-temp provider adapter (OpenAI / Anthropic / Gemini / DeepSeek / Groq / OpenRouter) with 12s timeout and automatic fallback to deterministic output. |

## Key Design Decisions & Tradeoffs

1. **Deterministic-first with guarded LLM polish**: Production judge suites penalize hallucinated numbers, inline URLs, timeouts (>30s), and non-determinism. Our deterministic core runs in <5ms per tick with 100% reproducible, context-grounded output; when an API key is configured via `.env`, `llm_client.py` refines phrasing at `temperature=0` only if every number, taboo rule, and policy check passes `validator.py`.
2. **Contrarian judgment over dumb templating**: Instead of parroting trigger names, the composer interprets category digests — recommending *delivery* over dine-in on Saturday IPL nights, acknowledging Diwali is 188 days away instead of faking urgency, reframing April–June gym dips as normal, and refusing to fabricate competitor names or milestone counts on placeholder triggers.
3. **Cross-conversation auto-reply tracking**: Canned WA Business auto-replies are tracked both per `conversation_id` and per `(merchant_id, normalized_message)`, ensuring graceful exit even if a harness replays auto-replies across fresh conversation IDs.
4. **Adaptive context injection**: When a higher `version` of a category context arrives mid-test, `store.py` diffs against v1 baseline IDs so fresh research/compliance items surface automatically on the next merchant-facing tick.
5. **Respectful restraint**: Enforces `20 actions/tick` cap, expiry filtering, suppression keys, consent checks (`reminder_opt_in=false` skipped), and permanent opt-out suppression after hostile replies.

## Quickstart & Verification

```bash
pip install -r requirements.txt
python generate_submission.py   # Regenerates & validates submission.jsonl (30 canonical pairs)
python -m pytest -v test_bot.py
uvicorn bot:app --host 0.0.0.0 --port 8080
python demo_judge.py --url http://127.0.0.1:8080   # Full 5-phase local judge check
```

To run magicpin's official `judge_simulator.py`, point `BOT_URL = "http://localhost:8080"` and set your `LLM_PROVIDER` + `LLM_API_KEY`.

## Deployment (Public Bot URL)

Ready-to-deploy configs are included for **Render** (`render.yaml`), **Railway/Heroku** (`Procfile`), and **Docker/Cloud Run** (`Dockerfile`). Deploy `vera-bot/`, wait for `/v1/healthz` to return `200`, and submit the HTTPS URL.

## What Additional Context Would Help Most

1. **Merchant schedule & slot inventory**: Live calendar slots for recall reminders and appointment bookings instead of trigger-supplied arrays.
2. **Patient/batch dispensing index**: Exact mapping between recalled drug batch numbers and individual chronic-Rx customers (today we honestly reference total chronic-Rx count rather than guessing a subset).
3. **Channel-level attribution & historical reply rates**: Knowing which compulsion levers (social proof vs curiosity vs loss aversion) historically drove replies per merchant vertical would allow contextual bandit ranking across competing triggers.
