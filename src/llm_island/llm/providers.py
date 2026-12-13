"""Provider-backed clients. SDKs are imported lazily (optional extras)."""

from __future__ import annotations

import os
import time

from llm_island.config import ModelProfile
from llm_island.llm.base import LLMResponse

_ATTEMPTS = 3


def _retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status == 429 or status >= 500
    return type(exc).__name__ in {"RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError"}


def _with_backoff(fn):
    for attempt in range(_ATTEMPTS):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - classified by _retryable
            if attempt == _ATTEMPTS - 1 or not _retryable(exc):
                raise
            time.sleep(2.0**attempt)


class AnthropicClient:
    def __init__(self, name: str, profile: ModelProfile):
        try:
            import anthropic
        except ImportError as e:
            raise ImportError("The anthropic SDK is required: pip install 'llm-island[anthropic]'") from e
        self.name = name
        self.profile = profile
        key = os.environ.get(profile.api_key_env or "ANTHROPIC_API_KEY")
        self._client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()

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
        msg = _with_backoff(lambda: self._client.messages.create(**kwargs))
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
        key = os.environ.get(profile.api_key_env or "OPENAI_API_KEY") or "EMPTY"
        self._client = openai.OpenAI(base_url=profile.base_url, api_key=key)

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
            )
        )
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            model=p.model,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=time.perf_counter() - t0,
        )
