"""LLM back-ends behind one tiny interface.

AnthropicBackend / OpenAIBackend call real models (set the API key in the
environment).  MockBackend is a deterministic rule-based stand-in used ONLY to
test the plumbing offline.  It is not a language model and its outputs must
never be reported as LLM results.

Both real back-ends retry transient failures with exponential backoff.  A
provider-reported *session usage limit* is not transient: it raises
SessionLimitError so that the experiment can stop gracefully, flush its journal
and resume later without losing completed predictions.
"""
import json
import os
import random
import re
import time
import uuid
from dataclasses import dataclass


class SessionLimitError(RuntimeError):
    """The provider says the account has exhausted its session/usage quota."""


def _is_session_limit(exc):
    return "session usage limit" in str(exc).lower()


@dataclass
class Reply:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0


class AnthropicBackend:
    def __init__(self, model, temperature=0.0, max_tokens=2500):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.name = f"anthropic:{model}"

    def chat(self, system, messages):
        last = None
        for attempt in range(6):
            try:
                r = self.client.messages.create(model=self.model, system=system, messages=messages,
                                                temperature=self.temperature, max_tokens=self.max_tokens)
                return Reply(r.content[0].text, r.usage.input_tokens, r.usage.output_tokens)
            except Exception as e:          # anthropic exposes several exception classes
                if _is_session_limit(e):
                    raise SessionLimitError(str(e)) from e
                last = e
                time.sleep(min(60, 2 ** attempt) + random.random())
        raise last


class OpenAIBackend:
    def __init__(self, model, temperature=0.0, max_tokens=2500, seed=None):
        from openai import OpenAI
        base_url = os.environ.get("OPENAI_BASE_URL")
        headers = {}
        if base_url and "opencode.ai" in base_url:
            headers["x-opencode-session"] = (
                os.environ.get("OPENCODE_SESSION_ID") or f"fraudagent-{uuid.uuid4()}"
            )
        self.client = OpenAI(base_url=base_url, default_headers=headers or None)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.seed = seed
        self.name = f"openai:{model}"

    def chat(self, system, messages):
        from openai import (APIConnectionError, APITimeoutError, InternalServerError,
                            RateLimitError)
        msgs = [{"role": "system", "content": system}] + messages
        extra = {"seed": self.seed} if self.seed is not None else {}
        last = None
        attempts = getattr(self, "max_attempts", 6)
        for attempt in range(attempts):
            try:
                r = self.client.chat.completions.create(model=self.model, messages=msgs,
                                                        temperature=self.temperature,
                                                        max_tokens=self.max_tokens,
                                                        **extra)
                u = r.usage
                return Reply(r.choices[0].message.content, u.prompt_tokens, u.completion_tokens)
            except RateLimitError as e:
                if _is_session_limit(e):
                    raise SessionLimitError(str(e)) from e
                last = e
                wait = min(60, 2 ** attempt) + random.random()
                retry_after = None
                try:
                    retry_after = float(e.response.headers.get("retry-after"))
                except Exception:
                    retry_after = None
                if retry_after is not None:
                    wait = min(120.0, max(wait, retry_after))
                time.sleep(wait)
            except (APIConnectionError, APITimeoutError, InternalServerError) as e:
                last = e
                time.sleep(min(60, 2 ** attempt) + random.random())
            except Exception as e:
                # Some OpenAI-compatible providers return non-JSON error pages
                # under load, which surface as JSONDecodeError/APIError.  Retry
                # those like transient failures, but never retry auth/gating
                # or malformed-request errors.
                msg = str(e).lower()
                if _is_session_limit(e):
                    raise SessionLimitError(str(e)) from e
                if "gated" in msg or "invalid_request" in msg or "permission" in msg \
                        or "unauthorized" in msg or "not found" in msg:
                    raise
                last = e
                time.sleep(min(60, 2 ** attempt) + random.random())
        raise last


class OllamaBackend(OpenAIBackend):
    """Ollama Cloud through its OpenAI-compatible endpoint."""

    def __init__(self, model="deepseek-v4.1-flash", temperature=0.0, max_tokens=2500, seed=None):
        from openai import OpenAI
        key = os.environ.get("OLLAMA_API_KEY")
        if not key:
            raise RuntimeError("OLLAMA_API_KEY is not set")
        self.client = OpenAI(base_url="https://ollama.com/v1", api_key=key)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.seed = seed
        self.name = f"ollama:{model}"


class FeatherlessBackend(OpenAIBackend):
    """Featherless.ai through its OpenAI-compatible endpoint."""

    BASE_URL = "https://api.featherless.ai/v1"

    def __init__(self, model, temperature=0.0, max_tokens=2500, seed=None, timeout=90.0):
        from openai import OpenAI
        key = os.environ.get("FEATHERLESS_API_KEY")
        if not key:
            raise RuntimeError("FEATHERLESS_API_KEY is not set")
        if not model:
            raise RuntimeError("a Featherless model id is required (--model)")
        self.client = OpenAI(base_url=self.BASE_URL, api_key=key, timeout=timeout,
                             max_retries=0)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.seed = seed
        self.max_attempts = 4          # bounded: avoid 20+ minute retry storms
        self.name = f"featherless:{model}"


class MockBackend:
    """Offline test double.  Calls three tools, then applies fixed thresholds."""
    name = "mock-rules (NOT an LLM)"
    PLAN = ["velocity", "geo_check", "amount_profile"]

    def chat(self, system, messages):
        obs = []
        for m in messages:
            if m["role"] == "user" and m["content"].startswith("OBSERVATION"):
                tool, body = m["content"].split("\n", 1)[0].split(":", 1)[1].strip(), m["content"].split("\n", 1)[1]
                obs.append((tool, json.loads(body)))
        if "no tools are available" in system or len(obs) >= len(self.PLAN):
            return Reply(self._final(obs))
        return Reply(json.dumps({"action": {"tool": self.PLAN[len(obs)], "args": {}}}))

    def _final(self, obs):
        d = {t: r for t, r in obs}
        ev, score = [], 0
        v, g, a = d.get("velocity", {}), d.get("geo_check", {}), d.get("amount_profile", {})
        if v.get("c1h", 0) >= 3:
            score += 1; ev.append({"tool": "velocity", "field": "c1h", "value": v["c1h"], "claim": "burst of card use in the last hour"})
        if g.get("speed_kmh", 0) > 400:
            score += 2; ev.append({"tool": "geo_check", "field": "speed_kmh", "value": g["speed_kmh"], "claim": "implied travel speed is not physically plausible"})
        if a.get("amt_z", 0) > 3:
            score += 1; ev.append({"tool": "amount_profile", "field": "amt_z", "value": a["amt_z"], "claim": "amount far above this card's usual spend"})
        if not ev and a:
            ev.append({"tool": "amount_profile", "field": "amt_z", "value": a.get("amt_z", 0), "claim": "amount is in line with card history"})
        dec = "block" if score >= 2 else "challenge" if score == 1 else "approve"
        return json.dumps({"final": {"decision": dec, "confidence": 0.5 + 0.1 * score,
                                     "evidence": ev, "rationale": "rule-based test double"}})


def get_backend(kind, model=None, temperature=0.0, max_tokens=2500):
    if kind == "mock":
        return MockBackend()
    if kind == "anthropic":
        return AnthropicBackend(model or "claude-sonnet-5-5", temperature, max_tokens)
    if kind == "openai":
        return OpenAIBackend(model or "gpt-4.1", temperature, max_tokens)
    if kind == "ollama":
        return OllamaBackend(model or "deepseek-v4.1-flash", temperature, max_tokens)
    if kind == "featherless":
        return FeatherlessBackend(model or "deepseek-ai/DeepSeek-V4.1-Flash", temperature, max_tokens)
    raise ValueError(kind)


def parse_json(text):
    """First JSON object in a reply, tolerant of code fences and chatter."""
    text = re.sub(r"```(?:json)?", "", text)
    i = text.find("{")
    if i < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[i:])
        return obj
    except json.JSONDecodeError:
        return None
