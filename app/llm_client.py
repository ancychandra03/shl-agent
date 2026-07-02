"""
Thin wrapper around an OpenAI-compatible chat completions endpoint.

Default provider: Groq (https://groq.com) — free tier, fast (important:
the evaluator gives each /chat call only 30 seconds), OpenAI-compatible API
so swapping to OpenRouter/OpenAI/Anthropic later is a one-line base_url +
model change.

Default model: openai/gpt-oss-20b — Groq's recommended high-throughput model
(replacement for the now-deprecated llama-3.1-8b-instant), with a much
higher free-tier daily token budget than llama-3.3-70b-versatile. This app
makes 2-3 short LLM calls per /chat turn (intent analysis + reply-writing),
so daily token headroom for repeated testing matters more here than raw
reasoning depth on any single call.

Set these env vars (see .env.example):
    LLM_API_KEY=...
    LLM_BASE_URL=https://api.groq.com/openai/v1   (default)
    LLM_MODEL=openai/gpt-oss-20b                   (default)
"""
import json
import os
import re

from openai import OpenAI

_client: OpenAI | None = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.environ["LLM_API_KEY"],
            base_url=os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
        )
    return _client


def _model() -> str:
    return os.environ.get("LLM_MODEL", "openai/gpt-oss-20b")


def chat(system: str, user: str, json_mode: bool = False, temperature: float = 0.2) -> str:
    client = get_client()
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    resp = client.chat.completions.create(
        model=_model(),
        temperature=temperature,
        max_tokens=1500,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        **kwargs,
    )
    return resp.choices[0].message.content or ""


def chat_json(system: str, user: str) -> dict:
    """Call the LLM expecting a JSON object back. Falls back to extracting the
    first {...} block if the model wraps it in prose/markdown fences, and
    raises a clear error if nothing parseable comes back (caller should catch
    this and fail safe, e.g. treat as 'clarify').

    Deliberately does NOT use Groq's strict `response_format: json_object`
    mode. That mode does server-side schema validation before returning
    anything, and "reasoning" models (like Groq's openai/gpt-oss family) that
    spend tokens on an internal reasoning pass before writing the final
    answer frequently trip that validator and come back as an empty 400 —
    a known, widely-reported issue, not something wrong with this prompt.
    Asking nicely in the prompt for pure JSON, plus this function's own
    regex-based extraction below, is strictly more portable: it works
    whether the model wraps the JSON in markdown fences, prefixes it with
    reasoning text, or (with a model that does support strict mode cleanly)
    returns it bare — one code path handles all of those instead of relying
    on a provider/model-specific guarantee that isn't reliable in practice.
    """
    raw = chat(system, user, json_mode=False, temperature=0.1)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError(f"LLM did not return parseable JSON: {raw[:300]!r}")


def safe_chat(system: str, user: str, fallback: str, temperature: float = 0.2) -> str:
    """Same as chat(), but never raises — returns `fallback` on any failure
    (rate limit, network blip, provider outage, etc.) instead of crashing the
    request. Used for the natural-language reply-writing calls, where a
    transient LLM failure should degrade to a plain-but-valid response rather
    than a 500 — the analysis step (chat_json, above) already has its own
    fail-safe path in agent._safe_analyze, since a failure there needs to
    fall back into a different *branch* (clarify), not just different text."""
    try:
        return chat(system, user, temperature=temperature)
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: LLM reply call failed, using fallback: {e}", flush=True)
        return fallback