"""LLM client protocol, call logging with budget, and JSON-output parsing."""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    # Transient errors the client's own retries absorbed before this answer ("Type: message"),
    # logged on the call's record so they are not invisible. Empty for most clients. A client
    # whose call fails in the end may set the same attribute on the exception it raises.
    retried_errors: tuple[str, ...] = ()
    # Why the provider stopped, as it says: anthropic's `stop_reason` ("end_turn", "max_tokens",
    # "refusal", ...) or an OpenAI-compatible server's `finish_reason` ("stop", "length",
    # "content_filter", ...); a string, else None. None for the mock and chaos clients. `cut_off`
    # tells a reply cut off at max_tokens, or refused, from the others.
    stop_reason: str | None = None


# The stop reasons of a reply that is cut off: it reached max_tokens (anthropic "max_tokens",
# OpenAI "length"), the prompt and output filled the model's context window (anthropic
# "model_context_window_exceeded"), or the model refused it (anthropic "refusal", OpenAI
# "content_filter").
CUT_OFF_KINDS = ("max_tokens", "context_window", "refusal")
_CUT_OFF = {"max_tokens": "max_tokens", "length": "max_tokens", "model_context_window_exceeded": "context_window",
            "refusal": "refusal", "content_filter": "refusal"}


def cut_off(stop_reason: str | None) -> str | None:
    """How a reply with this `stop_reason` was cut off: "max_tokens" (it reached the output limit),
    "context_window" (the prompt and its output reached the model's context window), "refusal"
    (the model refused it), or None (it ended as usual, or the reason is unknown)."""
    return _CUT_OFF.get(stop_reason) if isinstance(stop_reason, str) else None


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def valid_cut_off(value: Any) -> bool:
    """Whether `value` is a run_end's `cut_off` as `CallLog.cut_off` writes it: `calls` an int, at
    least one of CUT_OFF_KINDS, each a non-empty {purpose: {profile: n > 0}}, and no more replies
    cut off than `calls`."""
    if not isinstance(value, dict) or not set(value) <= {"calls", *CUT_OFF_KINDS} or len(value) < 2:
        return False
    calls = value.get("calls")
    if not isinstance(calls, int) or isinstance(calls, bool):
        return False
    total = 0
    for kind in CUT_OFF_KINDS:
        if kind not in value:
            continue
        purposes = value[kind]
        if not isinstance(purposes, dict) or not purposes:
            return False
        for by in purposes.values():
            if not isinstance(by, dict) or not by or not all(_positive_int(n) for n in by.values()):
                return False
            total += sum(by.values())
    return total <= calls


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


class ProviderError(RuntimeError):
    """A provider client's call failed in the end (after its retries). Its message names the
    model profile, backend and endpoint, then the provider's error as "<type>: <message>"; that
    error is its cause (`raise ... from`)."""


ONE_LINE_CHARS = 200  # a retry note or a failure-list entry shows at most this much of an error


def one_line(text: str, most: int = ONE_LINE_CHARS) -> str:
    """`text` with its runs of whitespace (newlines included) as single spaces, cut to `most`
    characters with "…" (an HTTP error's message may hold a whole HTML page)."""
    text = " ".join(text.split())
    return text if len(text) <= most else text[:most] + "…"


def error_text(exc: BaseException) -> str:
    """An error as runs and commands report it: "<type>: <message>", or a ProviderError's message,
    which already holds its cause's type."""
    return str(exc) if isinstance(exc, ProviderError) else f"{type(exc).__name__}: {exc}"


def _count(value: Any) -> int | None:
    """A token count as logged: an int, else None (a provider's usage figures are not checked
    for every server, and llm_calls.jsonl is strict JSON)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _seconds(value: Any) -> float | None:
    """A latency as logged: a finite number of seconds, else None."""
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return float(value) if ok else None


class _LoggedClient:
    def __init__(self, inner: LLMClient, log: CallLog):
        self._inner = inner
        self._log = log
        self.name = inner.name

    def stop_retries(self) -> None:
        """The inner client's `stop_retries`, if it has one (provider clients)."""
        stop = getattr(self._inner, "stop_retries", None)
        if stop is not None:
            stop()

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        log = self._log
        log.reserve()
        base = {"agent_id": agent_id, "client": self.name, "prompt": prompt,
                "purpose": purpose, "system": system}  # fmt: skip
        t0 = time.perf_counter()
        try:
            resp = self._inner.complete(
                prompt, system=system, purpose=purpose, agent_id=agent_id, max_tokens=max_tokens
            )
        except Exception as exc:
            log.release()  # a failed call does not use up the budget
            record = {**base, "error": error_text(exc), "latency": time.perf_counter() - t0}
            retried = getattr(exc, "retried_errors", ())
            if retried:  # transient errors retried before this one (see LLMResponse)
                record["retried_errors"] = list(retried)
            log.write(record)
            raise
        record = {
            **base,
            "latency": _seconds(resp.latency_s),
            "model": resp.model,
            "response": resp.text,
            "tokens": {"input": _count(resp.input_tokens), "output": _count(resp.output_tokens)},
        }
        if resp.retried_errors:
            record["retried_errors"] = list(resp.retried_errors)
        stop = resp.stop_reason if isinstance(resp.stop_reason, str) else None
        if stop is not None:  # absent for the mock and chaos clients: their logs stay as before
            record["stop_reason"] = stop
        log.write(record)
        log.answered(cut_off(stop), purpose, self.name)
        return resp


class CallLog:
    """Counts calls, enforces the budget and appends records to llm_calls.jsonl.

    Thread-safe: the budget check-and-count and each file append happen under a lock.
    Under concurrent calls the order of lines in the file may vary between runs.
    """

    def __init__(self, path: Path | None, max_calls: int | None):
        self.path = Path(path) if path is not None else None
        self.max_calls = max_calls
        self.count = 0
        self._answered = 0  # calls that got an answer (`count` also holds those in flight)
        self._cut_off: dict[tuple[str, str, str], int] = {}  # (kind, purpose, profile) -> calls
        self._lock = threading.Lock()

    def wrap(self, client: LLMClient) -> LLMClient:
        return _LoggedClient(client, self)

    def reserve(self) -> None:
        """Count one call, or raise BudgetExhausted if the budget is used up."""
        with self._lock:
            if self.max_calls is not None and self.count >= self.max_calls:
                raise BudgetExhausted(f"LLM call budget of {self.max_calls} exhausted")
            self.count += 1

    def release(self) -> None:
        with self._lock:
            self.count -= 1

    def answered(self, kind: str | None, purpose: str, profile: str) -> None:
        """Count one answered call of `purpose` by model profile `profile`, and, when it was cut
        off (`kind`, by `cut_off`), under that kind."""
        with self._lock:
            self._answered += 1
            if kind is not None:
                key = (kind, str(purpose), str(profile))
                self._cut_off[key] = self._cut_off.get(key, 0) + 1

    def cut_off(self) -> dict[str, Any] | None:
        """The answered calls that were cut off, for the run's `run_end`, or None when there were
        none: `{"calls": <answered calls>, "max_tokens": {<purpose>: {<profile>: <n>}},
        "context_window": {...}, "refusal": {...}}`, a kind with none left out. Both counts are
        taken at once: a call still in flight (or one that failed) is in neither."""
        with self._lock:
            if not self._cut_off:
                return None
            out: dict[str, Any] = {"calls": self._answered}
            for (kind, purpose, profile), n in sorted(self._cut_off.items()):
                out.setdefault(kind, {}).setdefault(purpose, {})[profile] = n
            return out

    def write(self, record: dict[str, Any]) -> None:
        if self.path is None:
            return
        line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"  # values sanitised above
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line)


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
    check: Callable[[dict], bool] | None = None,
) -> dict | None:
    """Call the client expecting a JSON object; re-prompt on failure, None after retries.

    `max_tokens` overrides the profile's output limit for this call (the mock ignores it).
    `check`, if given, must also accept the object; a reply it rejects counts as a failed parse.
    """
    current = prompt
    for _ in range(retries + 1):
        text = client.complete(current, system=system, purpose=purpose, agent_id=agent_id,
                               max_tokens=max_tokens).text  # fmt: skip
        obj = _extract_object(text)
        if obj is not None and all(k in obj for k in required) and (check is None or check(obj)):
            return obj
        need = f" with the keys {', '.join(required)}" if required else ""
        current = (
            f"{prompt}\n\nYour previous reply was not valid JSON{need}. "
            "Reply with only a single JSON object."
        )
    return None
