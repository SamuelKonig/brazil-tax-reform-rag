"""Provider-agnostic chat completion.

    LLM_PROVIDER=gemini     GEMINI_API_KEY, GEMINI_MODEL (default below)
    LLM_PROVIDER=openai     OPENAI_API_KEY, OPENAI_MODEL      (pip install -e ".[openai]")
    LLM_PROVIDER=anthropic  ANTHROPIC_API_KEY, ANTHROPIC_MODEL (pip install -e ".[anthropic]")

Gemini is called through its REST API with the standard library, so the free tier
works with no extra package. Model names change often: run

    python -m taxrag.llm --list-models

to see what your key can use, and set GEMINI_MODEL in .env.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from typing import Protocol

from .config import env

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULTS = {
    "gemini": "gemini-3.5-flash",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-haiku-4-5",
}


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, json_output: bool = True) -> str: ...


class RateLimited(RuntimeError):
    pass


def with_retries(fn, attempts: int = 5, base_wait: float = 8.0):
    """Free tiers answer 429 when the per-minute quota is hit: wait and retry.
    LLM_MAX_ATTEMPTS caps the attempts where a caller is waiting (the MCP server sets it)."""
    attempts = min(attempts, int(env("LLM_MAX_ATTEMPTS") or attempts))
    for i in range(attempts):
        try:
            return fn()
        except RateLimited:
            if i == attempts - 1:
                raise
            wait = base_wait * (i + 1)
            print(f"\n  rate limit reached (free tier); waiting {wait:.0f}s and retrying...", flush=True)
            time.sleep(wait)


# ── Gemini (REST, standard library) ────────────────────────────────────────

def _gemini_request(path: str, payload: dict | None = None, method: str = "POST") -> dict:
    key = env("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set (put it in .env)")
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"{GEMINI_BASE}/{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        if exc.code == 429:
            raise RateLimited(body[:300]) from exc
        if exc.code == 404:
            raise RuntimeError(
                f"Model or endpoint not found ({path}). Run `python -m taxrag.llm --list-models` "
                "and set GEMINI_MODEL / EMBEDDINGS in .env."
            ) from exc
        raise RuntimeError(f"Gemini API error {exc.code}: {body[:500]}") from exc


class GeminiLLM:
    def __init__(self, model: str | None = None):
        self.model = model or env("GEMINI_MODEL", DEFAULTS["gemini"])
        self.name = f"gemini:{self.model}"

    def complete(self, system: str, user: str, json_output: bool = True) -> str:
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0},
        }
        if json_output:
            payload["generationConfig"]["responseMimeType"] = "application/json"
        resp = with_retries(lambda: _gemini_request(f"models/{self.model}:generateContent", payload))
        try:
            parts = resp["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError) as exc:
            raise RuntimeError(f"Unexpected Gemini response: {json.dumps(resp)[:500]}") from exc
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def list_gemini_models() -> list[tuple[str, list[str]]]:
    resp = _gemini_request("models?pageSize=200", method="GET")
    return [(m["name"].removeprefix("models/"), m.get("supportedGenerationMethods", [])) for m in resp.get("models", [])]


# ── OpenAI / Anthropic (official SDKs, optional) ───────────────────────────

class OpenAILLM:
    def __init__(self, model: str | None = None):
        from openai import OpenAI

        self.model = model or env("OPENAI_MODEL", DEFAULTS["openai"])
        self.name = f"openai:{self.model}"
        self.client = OpenAI()

    def complete(self, system: str, user: str, json_output: bool = True) -> str:
        kwargs = {"response_format": {"type": "json_object"}} if json_output else {}
        resp = self.client.chat.completions.create(
            model=self.model, temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kwargs,
        )
        return resp.choices[0].message.content or ""


class AnthropicLLM:
    def __init__(self, model: str | None = None):
        import anthropic

        self.model = model or env("ANTHROPIC_MODEL", DEFAULTS["anthropic"])
        self.name = f"anthropic:{self.model}"
        self.client = anthropic.Anthropic()

    def complete(self, system: str, user: str, json_output: bool = True) -> str:
        suffix = "\n\nRespond with a single JSON object and nothing else." if json_output else ""
        resp = self.client.messages.create(
            model=self.model, max_tokens=2000, temperature=0, system=system + suffix,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in resp.content if b.type == "text")


def make_llm(provider: str | None = None, model: str | None = None) -> LLM:
    provider = (provider or env("LLM_PROVIDER", "gemini")).lower()
    if provider == "gemini":
        return GeminiLLM(model)
    if provider == "openai":
        return OpenAILLM(model)
    if provider == "anthropic":
        return AnthropicLLM(model)
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


def parse_json(text: str) -> dict:
    """Parse a JSON object, tolerating ```json fences or text around it."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object in model output: {text[:200]!r}")
    return json.loads(text[start : end + 1])


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM utilities")
    parser.add_argument("--list-models", action="store_true", help="list Gemini models available to your key")
    parser.add_argument("--ping", action="store_true", help="send a one-line test prompt")
    args = parser.parse_args()
    if args.list_models:
        for name, methods in list_gemini_models():
            kind = "chat" if "generateContent" in methods else "embeddings" if any("mbed" in m for m in methods) else ""
            if kind:
                print(f"{kind:10s} {name}")
    if args.ping:
        llm = make_llm()
        print(llm.name, "->", llm.complete("Reply in JSON.", 'Return {"ok": true}.'))


if __name__ == "__main__":
    main()
