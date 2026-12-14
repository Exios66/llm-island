"""Provider-backed clients. SDKs are imported lazily (optional extras)."""

from __future__ import annotations

import os
import random
import time
import zlib

from llm_island.config import ModelProfile
from llm_island.llm.base import LLMResponse

ATTEMPTS = 5
BACKOFF_BASE_S = 2.0
BACKOFF_CAP_S = 60.0
_TRANSIENT_NAMES = {
    "RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError",
    "ServiceUnavailableError", "OverloadedError",
}  # fmt: skip


def _retryable(exc: Exception) -> bool:
    """Transient failures only: rate limits, timeouts, connection errors and 5xx."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in (408, 429) or status >= 500
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return type(exc).__name__ in _TRANSIENT_NAMES


def backoff_delays(prompt: str) -> list[float]:
    """Waits between attempts: base 2 s doubling, capped at 60 s, with jitter in [0.5, 1).

    The jitter comes from a generator seeded by the prompt's crc32, so it is reproducible;
    it only ever affects wall time.
    """
    rng = random.Random(zlib.crc32(prompt.encode("utf-8")))
    return [min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2.0**k) * (0.5 + 0.5 * rng.random())
            for k in range(ATTEMPTS - 1)]  # fmt: skip


def _with_backoff(fn, prompt: str, sleep=time.sleep):
    """`fn()`, retried on transient errors up to `ATTEMPTS` times in all; others re-raise."""
    delays = backoff_delays(prompt)
    for attempt in range(ATTEMPTS):
        try:
            return fn()
        except Exception as exc:
            if attempt == ATTEMPTS - 1 or not _retryable(exc):
                raise
            sleep(delays[attempt])


class ClientSetupError(RuntimeError):
    """A model profile's client cannot be built on this machine (see the registry's
    `CLIENT_SETUP_ERRORS`); the message names the profile."""


class MissingAPIKeyError(ClientSetupError):
    """A profile names its key variable (`api_key_env`) but that variable is unset or empty."""


def _named_key(name: str, profile: ModelProfile) -> str | None:
    """The key from the profile's `api_key_env`, or None when the profile names no variable.

    A named variable that is unset or blank raises MissingAPIKeyError: falling back to the
    default variable or to the SDK's own credentials would bill another account."""
    if not profile.api_key_env:
        return None
    key = os.environ.get(profile.api_key_env)
    if not key or not key.strip():
        raise MissingAPIKeyError(
            f"model profile {name!r}: api_key_env names {profile.api_key_env}, which is "
            f"{'unset' if key is None else 'empty'}; set it to the API key for this profile")
    return key


class AnthropicClient:
    def __init__(self, name: str, profile: ModelProfile):
        try:
            import anthropic
        except ImportError as e:
            raise ImportError("The anthropic SDK is required: pip install 'llm-island[anthropic]'") from e
        self.name = name
        self.profile = profile
        key = _named_key(name, profile) or os.environ.get("ANTHROPIC_API_KEY")
        # Retries are ours (_with_backoff); the SDK's own would multiply them.
        self._client = (anthropic.Anthropic(api_key=key, max_retries=0) if key
                        else anthropic.Anthropic(max_retries=0))  # fmt: skip

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        p = self.profile
        kwargs = {
            "model": p.model,
            "max_tokens": max_tokens or p.max_tokens,
            "temperature": p.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        t0 = time.perf_counter()
        msg = _with_backoff(lambda: self._client.messages.create(**kwargs), prompt)
        text = "".join(getattr(b, "text", "") for b in msg.content)
        return LLMResponse(
            text=text,
            model=p.model,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
            latency_s=time.perf_counter() - t0,
        )


class OpenAICompatibleClient:
    def __init__(self, name: str, profile: ModelProfile):
        try:
            import openai
        except ImportError as e:
            raise ImportError("The openai SDK is required: pip install 'llm-island[openai]'") from e
        self.name = name
        self.profile = profile
        key = _named_key(name, profile) or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        self._client = openai.OpenAI(base_url=profile.base_url, api_key=key, max_retries=0)

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        p = self.profile
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        t0 = time.perf_counter()
        resp = _with_backoff(
            lambda: self._client.chat.completions.create(
                model=p.model,
                messages=messages,
                max_tokens=max_tokens or p.max_tokens,
                temperature=p.temperature,
            ),
            prompt,
        )
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            model=p.model,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=time.perf_counter() - t0,
        )
