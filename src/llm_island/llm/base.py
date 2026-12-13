"""LLM client protocol, call logging with budget, and JSON-output parsing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float


class LLMClient(Protocol):
    name: str

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        purpose: str,
        agent_id: str | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse: ...


class BudgetExhausted(RuntimeError):
    """Raised before a call when the run's LLM call budget is used up."""


class _LoggedClient:
    def __init__(self, inner: LLMClient, log: "CallLog"):
        self._inner = inner
        self._log = log
        self.name = inner.name

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        log = self._log
        if log.max_calls is not None and log.count >= log.max_calls:
            raise BudgetExhausted(f"LLM call budget of {log.max_calls} exhausted")
        resp = self._inner.complete(
            prompt, system=system, purpose=purpose, agent_id=agent_id, max_tokens=max_tokens
        )
        log.count += 1
        log.write(
            {
                "agent_id": agent_id,
                "client": self.name,
                "latency": resp.latency_s,
                "model": resp.model,
                "prompt": prompt,
                "purpose": purpose,
                "response": resp.text,
                "system": system,
                "tokens": {"input": resp.input_tokens, "output": resp.output_tokens},
            }
        )
        return resp


class CallLog:
    """Counts calls, enforces the budget and appends records to llm_calls.jsonl."""

    def __init__(self, path: Path | None, max_calls: int | None):
        self.path = Path(path) if path is not None else None
        self.max_calls = max_calls
        self.count = 0

    def wrap(self, client: LLMClient) -> LLMClient:
        return _LoggedClient(client, self)

    def write(self, record: dict[str, Any]) -> None:
        if self.path is None:
            return
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


def _extract_object(text: str) -> dict | None:
    """First JSON object found in text (fences and prose around it tolerated)."""
    decoder = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(text, pos)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            return obj
        pos = text.find("{", pos + 1)
    return None


def complete_json(
    client: LLMClient,
    prompt: str,
    *,
    purpose: str,
    agent_id: str | None = None,
    required: Sequence[str] = (),
    retries: int = 2,
    system: str | None = None,
    max_tokens: int | None = None,
) -> dict | None:
    """Call the client expecting a JSON object; re-prompt on failure, None after retries.

    `max_tokens` overrides the profile's output limit for this call (the mock ignores it).
    """
    current = prompt
    for _ in range(retries + 1):
        text = client.complete(current, system=system, purpose=purpose, agent_id=agent_id,
                               max_tokens=max_tokens).text  # fmt: skip
        obj = _extract_object(text)
        if obj is not None and all(k in obj for k in required):
            return obj
        need = f" with the keys {', '.join(required)}" if required else ""
        current = (
            f"{prompt}\n\nYour previous reply was not valid JSON{need}. "
            "Reply with only a single JSON object."
        )
    return None
