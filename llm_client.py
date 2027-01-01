"""Optional multi-provider LLM client (temperature=0) with strict timeout & fallback.

When no LLM_API_KEY is configured, `is_available()` returns False and the bot runs
in its zero-latency, deterministic, context-grounded composition mode.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional
from urllib import request as urlrequest

LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT_SECONDS", "12"))


def _get_config() -> tuple[str, str, str]:
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()

    # Auto-detect from standard provider env vars if explicit LLM_API_KEY not provided
    if not api_key:
        if os.getenv("OPENAI_API_KEY"):
            provider = provider or "openai"
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
        elif os.getenv("ANTHROPIC_API_KEY"):
            provider = provider or "anthropic"
            api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        elif os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            provider = provider or "gemini"
            api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        elif os.getenv("DEEPSEEK_API_KEY"):
            provider = provider or "deepseek"
            api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        elif os.getenv("GROQ_API_KEY"):
            provider = provider or "groq"
            api_key = os.getenv("GROQ_API_KEY", "").strip()
        elif os.getenv("OPENROUTER_API_KEY"):
            provider = provider or "openrouter"
            api_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    return provider, api_key, model


def is_llm_enabled() -> bool:
    if os.getenv("VERA_MODE", "").lower() == "deterministic":
        return False
    provider, api_key, _ = _get_config()
    return bool(provider and api_key)


def active_model_label() -> str:
    if not is_llm_enabled():
        return "vera-deterministic-v2 (optional LLM polish ready)"
    provider, _, model = _get_config()
    defaults = {
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-5-sonnet-20241022",
        "gemini": "gemini-1.5-flash",
        "deepseek": "deepseek-chat",
        "groq": "openai/gpt-oss-120b",
        "openrouter": "anthropic/claude-3-haiku",
    }
    return f"{provider}/{model or defaults.get(provider, 'default')}"


def complete_json(system_prompt: str, user_prompt: str) -> Optional[dict[str, Any]]:
    """Call the configured LLM at temperature=0 and parse a JSON object response."""
    provider, api_key, model = _get_config()
    if not provider or not api_key:
        return None

    try:
        raw = ""
        if provider in ("openai", "deepseek", "groq", "openrouter"):
            endpoints = {
                "openai": "https://api.openai.com/v1/chat/completions",
                "deepseek": "https://api.deepseek.com/v1/chat/completions",
                "groq": "https://api.groq.com/openai/v1/chat/completions",
                "openrouter": "https://openrouter.ai/api/v1/chat/completions",
            }
            defaults = {
                "openai": "gpt-4o-mini",
                "deepseek": "deepseek-chat",
                "groq": "openai/gpt-oss-120b",
                "openrouter": "anthropic/claude-3-haiku",
            }
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "VeraMessageEngine/2.0",
            }
            if provider == "openrouter":
                headers["HTTP-Referer"] = "https://magicpin.com"
            payload = {
                "model": model or defaults[provider],
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 500,
            }
            req = urlrequest.Request(
                endpoints[provider],
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
            )
            with urlrequest.urlopen(req, timeout=LLM_TIMEOUT) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw = data["choices"][0]["message"]["content"]

        elif provider == "anthropic":
            payload = {
                "model": model or "claude-3-5-sonnet-20241022",
                "max_tokens": 500,
                "temperature": 0.0,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            req = urlrequest.Request(
                "https://api.anthropic.com/v1/messages",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "x-api-key": api_key,
                    "Content-Type": "application/json",
                    "anthropic-version": "2023-06-01",
                },
            )
            with urlrequest.urlopen(req, timeout=LLM_TIMEOUT) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw = data["content"][0]["text"]

        elif provider == "gemini":
            chosen = model or "gemini-1.5-flash"
            payload = {
                "contents": [{"parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 500},
            }
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{chosen}:generateContent?key={api_key}"
            req = urlrequest.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlrequest.urlopen(req, timeout=LLM_TIMEOUT) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            return None

        match = re.search(r"\{[\s\S]*\}", raw)
        if not match:
            return None
        return json.loads(match.group())
    except Exception:
        # Always fail gracefully so the bot never crashes or times out
        return None
