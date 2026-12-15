"""Provider-backed clients. SDKs are imported lazily (optional extras)."""

from __future__ import annotations

import math
import os
import random
import re
import sys
import threading
import time
import zlib
from datetime import UTC
from email.utils import parsedate_to_datetime

from llm_island.config import ModelProfile, RetryPolicy, api_key_env_problem
from llm_island.llm.base import LLMResponse, ProviderError, one_line

DEFAULT_RETRY = RetryPolicy()  # runtime.retry's defaults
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


def backoff_delays(prompt: str, policy: RetryPolicy = DEFAULT_RETRY) -> list[float]:
    """Waits between the policy's attempts: `base_s` doubling, capped at `cap_s`, with jitter in
    [0.5, 1) (by default 2 s doubling to 60 s, 7 waits).

    The jitter comes from a generator seeded by the prompt's crc32, so it is reproducible;
    it only ever affects wall time. A longer policy only adds waits after the same first ones.
    """
    rng = random.Random(zlib.crc32(prompt.encode("utf-8")))
    return [min(policy.cap_s, policy.base_s * 2.0**k) * (0.5 + 0.5 * rng.random())
            for k in range(policy.attempts - 1)]  # fmt: skip


def _seconds(value) -> float | None:
    """A finite, non-negative number of seconds from a number or its text, else None."""
    if isinstance(value, bytes):
        value = value.decode("latin-1")
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        seconds = float(value)
    except (ValueError, OverflowError):
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _seconds_or_date(value, now) -> float | None:
    """A Retry-After value: seconds, or an HTTP-date (the seconds from `now()` until then)."""
    seconds = _seconds(value)
    if seconds is not None or not isinstance(value, str):
        return seconds
    try:
        when = parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:  # "-0000": UTC, with no claim about the sender's zone
        when = when.replace(tzinfo=UTC)
    return _seconds(when.timestamp() - now())


def _header(headers, name: str):
    """Header `name` (lower case) of a mapping-like `headers`, matched without regard to case;
    None if absent or if the headers cannot be read."""
    try:
        value = headers.get(name)
        if value is None and hasattr(headers, "items"):
            value = next((v for k, v in headers.items() if str(k).lower() == name), None)
    except Exception:  # noqa: BLE001 - a header we cannot read is a header we do not have
        return None
    return value


def retry_after_s(exc: BaseException, now=time.time) -> float | None:
    """How long the provider asked to wait before the next try, in seconds, or None.

    Read from the error's HTTP response headers (the anthropic and openai SDKs' errors carry
    `exc.response.headers`): `retry-after-ms`, else `retry-after` in seconds or as an HTTP-date;
    else from a `retry_after` attribute. A value that is missing, unparsable, negative or not
    finite (or a date in the past) is ignored. Not clamped here: see `_with_backoff`.
    """
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None:
        ms = _seconds(_header(headers, "retry-after-ms"))
        if ms is not None:
            return ms / 1000.0
        seconds = _seconds_or_date(_header(headers, "retry-after"), now)
        if seconds is not None:
            return seconds
    return _seconds_or_date(getattr(exc, "retry_after", None), now)


def _with_backoff(fn, prompt: str, sleep=None, policy: RetryPolicy = DEFAULT_RETRY, now=time.time,
                  stop: threading.Event | None = None, on_retry=None):
    """`fn()`, retried on transient errors up to `policy.attempts` times in all; others re-raise.

    Before each retry it waits its `backoff_delays` delay (built at the first failure) or, when
    the error carries a Retry-After (`retry_after_s`), the longer of the two, with Retry-After
    clamped to `policy.retry_after_max_s`. A Retry-After never makes a non-transient error
    retryable.

    On the main thread the wait is `sleep` (default time.sleep, looked up at the call), which
    Ctrl-C interrupts. On any other thread (a run's `runtime.concurrency` pool) with a `stop`
    event, it waits on `stop` instead, and once `stop` is set (`GameMaster.close`, when the run
    ends or is interrupted) it gives up at once with the error it was retrying, so closing the
    pool does not wait out the retries.

    `on_retry(exc, attempt)`, if given, is called before each wait, with the error and the number
    (from 1) of the attempt about to follow.
    """
    sleep = time.sleep if sleep is None else sleep
    delays = None
    for attempt in range(policy.attempts):
        try:
            return fn()
        except Exception as exc:
            if attempt == policy.attempts - 1 or not _retryable(exc) or (stop is not None and stop.is_set()):
                raise
            if delays is None:
                delays = backoff_delays(prompt, policy)
            wait = delays[attempt]
            asked = retry_after_s(exc, now)
            if asked is not None:
                wait = max(wait, min(asked, policy.retry_after_max_s))
            if on_retry is not None:
                try:
                    on_retry(exc, attempt + 2)
                except Exception:  # noqa: BLE001, S110 - a note never costs the call its retry
                    pass
            if stop is None or threading.current_thread() is threading.main_thread():
                sleep(wait)
            elif stop.wait(wait):
                raise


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
    problem = api_key_env_problem(name, profile.api_key_env)  # config validation refuses it first
    if problem:
        raise ClientSetupError(f"model profile {name!r}: {problem}")
    key = os.environ.get(profile.api_key_env)
    if not key or not key.strip():
        raise MissingAPIKeyError(
            f"model profile {name!r}: api_key_env names {profile.api_key_env}, which is "
            f"{'unset' if key is None else 'empty'}; set it to the API key for this profile")
    return key


_STDERR_LOCK = threading.Lock()  # one note line at a time, whichever thread writes it
_USERINFO = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*://)[^/]*@")


def shown_url(url: str) -> str:
    """`url` as errors and notes show it: scheme://host[:port]/path, without any `user:password@`
    (an SDK may read a URL with credentials from its environment variable) and without its
    `?query` and `#fragment` (some gateways take a key as a query parameter)."""
    return _USERINFO.sub(r"\1", re.split(r"[?#]", url, maxsplit=1)[0])


def _note(line: str) -> None:
    """`line` on stderr, whole: one write under a lock, so notes from a run's worker threads do
    not interleave (sys.stderr is looked up at the call, so a test's capture sees it). Without a
    usable stderr (None, closed, a broken pipe) the note is dropped."""
    with _STDERR_LOCK:
        stream = sys.stderr
        if stream is None:
            return
        try:
            stream.write(line + "\n")
            stream.flush()
        except (OSError, ValueError):
            pass


class _ProviderClient:
    """What the provider clients share: the profile, `runtime.retry`, `stop_retries`, the first
    retry's note and the naming of a failed call's profile and endpoint (`_call`)."""

    backend = ""

    def __init__(self, name: str, profile: ModelProfile, retry: RetryPolicy | None):
        self.name = name
        self.profile = profile
        self.retry = DEFAULT_RETRY if retry is None else retry  # runtime.retry, from the registry
        self._stop = threading.Event()  # set by stop_retries
        self._retry_noted = False  # the first retry's note is written (`_note_retry`)
        self._note_lock = threading.Lock()
        self.endpoint = "the SDK's default endpoint"  # until the SDK's client is built (`_built`)

    def _built(self, client) -> None:
        """Keep the SDK's `client`, and its endpoint: the profile's base_url, else the URL the
        SDK resolved (from its environment variable or its own default), without credentials
        (`shown_url`)."""
        self._client = client
        resolved = getattr(client, "base_url", None)
        url = self.profile.base_url or (str(resolved) if resolved else None)
        self.endpoint = shown_url(url) if url else self.endpoint

    def stop_retries(self) -> None:
        """Make the retry waits of calls on worker threads give up now, and later failures not be
        retried (`_with_backoff`): the run is stopping."""
        self._stop.set()

    def _note_retry(self, exc: Exception, attempt: int) -> None:
        """On this client's first retry only, whichever thread retries first: a one-line `note:` on
        stderr naming the profile, its endpoint and the error. A run has one client per profile,
        and one more for persona generation (`instrument_model`)."""
        with self._note_lock:
            if self._retry_noted:
                return
            self._retry_noted = True
        _note(f"note: model profile {self.name!r} ({self.endpoint}): {type(exc).__name__}: {one_line(str(exc))}; "
              f"retrying (attempt {attempt} of {self.retry.attempts})")

    def _call(self, fn, prompt: str):
        """`fn()` with this client's retries (`_with_backoff`). An error that outlasts them is raised
        as a ProviderError naming the profile, backend and endpoint, with the error as its cause."""
        try:
            return _with_backoff(fn, prompt, policy=self.retry, stop=self._stop, on_retry=self._note_retry)
        except Exception as exc:
            raise ProviderError(f"model profile {self.name!r} ({self.backend}, {self.endpoint}): "
                                f"{type(exc).__name__}: {exc}") from exc


class AnthropicClient(_ProviderClient):
    backend = "anthropic"

    def __init__(self, name: str, profile: ModelProfile, retry: RetryPolicy | None = None):
        try:
            import anthropic
        except ImportError as e:
            raise ImportError("The anthropic SDK is required: pip install 'llm-island[anthropic]'") from e
        super().__init__(name, profile, retry)
        key = _named_key(name, profile) or os.environ.get("ANTHROPIC_API_KEY")
        # Retries are ours (_with_backoff); the SDK's own would multiply them. Without a key or a
        # base_url, the SDK's own defaults (its other credentials, ANTHROPIC_BASE_URL) stay.
        options = {"api_key": key} if key else {}
        if profile.base_url:
            options["base_url"] = profile.base_url
        self._built(anthropic.Anthropic(**options, max_retries=0))

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        """One Messages call. It sends no `temperature` (nor `top_p` or `top_k`): anthropic 1.x and
        later have none on `messages.create`, and current Claude models refuse them, so the
        model's default sampling is used whatever the profile says (`config_warnings` says so)."""
        p = self.profile
        kwargs = {
            "model": p.model,
            "max_tokens": max_tokens or p.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        t0 = time.perf_counter()
        msg = self._call(lambda: self._client.messages.create(**kwargs), prompt)
        text = "".join(getattr(b, "text", "") for b in msg.content)
        return LLMResponse(
            text=text,
            model=p.model,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
            latency_s=time.perf_counter() - t0,
            stop_reason=_text_or_none(getattr(msg, "stop_reason", None)),
        )


class OpenAICompatibleClient(_ProviderClient):
    backend = "openai_compatible"

    def __init__(self, name: str, profile: ModelProfile, retry: RetryPolicy | None = None):
        try:
            import openai
        except ImportError as e:
            raise ImportError("The openai SDK is required: pip install 'llm-island[openai]'") from e
        super().__init__(name, profile, retry)
        key = _named_key(name, profile) or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        self._built(openai.OpenAI(base_url=profile.base_url, api_key=key, max_retries=0))

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        p = self.profile
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        t0 = time.perf_counter()
        resp = self._call(
            lambda: self._client.chat.completions.create(
                model=p.model,
                messages=messages,
                max_tokens=max_tokens or p.max_tokens,
                temperature=p.temperature,
            ),
            prompt,
        )
        usage = getattr(resp, "usage", None)
        message = getattr(_first_choice(resp), "message", None)
        return LLMResponse(
            text=getattr(message, "content", None) or "",  # no choice or no content: an empty reply
            model=p.model,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=time.perf_counter() - t0,
            stop_reason=_finish_reason(resp),
        )


def _text_or_none(value) -> str | None:
    return value if isinstance(value, str) else None


def _first_choice(resp):
    """The first of a chat completion's `choices`, or None when it has none (a server may send an
    empty or null list)."""
    try:
        return resp.choices[0]
    except (AttributeError, IndexError, KeyError, TypeError):
        return None


def _finish_reason(resp) -> str | None:
    """The first choice's `finish_reason` ("stop", "length", ...) of a chat completion, or None
    when it has no choices or the server sent none."""
    return _text_or_none(getattr(_first_choice(resp), "finish_reason", None))
