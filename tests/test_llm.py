import contextlib
import inspect
import json
import re
import sys
from types import SimpleNamespace

import pytest
from conftest import (
    ANTHROPIC_CLIENT_KWARGS,
    ANTHROPIC_CREATE_KWARGS,
    ANTHROPIC_CREATE_REQUIRED,
    fake_anthropic,
)

from llm_island.config import ExperimentConfig
from llm_island.llm.base import (
    BudgetExhausted,
    CallLog,
    LLMResponse,
    ProviderError,
    complete_json,
)
from llm_island.llm.mock import MockLLM
from llm_island.llm.registry import build_client, build_clients
from llm_island.prompts import render


class FakeClient:
    name = "fake"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0
        self.prompts = []

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        self.prompts.append(prompt)
        text = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        return LLMResponse(text=text, model="fake", input_tokens=1, output_tokens=1, latency_s=0.0)


def test_complete_json_parses_fenced():
    c = FakeClient(['```json\n{"a":1}\n```'])
    assert complete_json(c, "p", purpose="x") == {"a": 1}


def test_complete_json_retries_then_none():
    c = FakeClient(["nope"])
    assert complete_json(c, "p", purpose="x") is None
    assert c.calls == 3
    assert "valid JSON" in c.prompts[1]


def test_complete_json_missing_required_retries():
    c = FakeClient(['{"x":1}', '{"kind":"rest"}'])
    assert complete_json(c, "p", purpose="x", required=["kind"]) == {"kind": "rest"}
    assert c.calls == 2


def test_complete_json_skips_non_object_prefix():
    c = FakeClient(['Sure! {"a": {"b": 2}} done'])
    assert complete_json(c, "p", purpose="x") == {"a": {"b": 2}}


def _gen(seed, prompt, purpose="narration"):
    return MockLLM("m", seed).complete(prompt, purpose=purpose).text


def test_mock_deterministic():
    prompts = [f"prompt number {i}" for i in range(5)]
    assert [_gen(1, p) for p in prompts] == [_gen(1, p) for p in prompts]
    assert any(_gen(1, p) != _gen(2, p) for p in prompts)
    r = MockLLM("m", 1).complete("x", purpose="narration")
    assert r.model == "mock" and MockLLM("m", 1).name == "m"


SWLS = [
    "In most ways my life is close to my ideal.",
    "The conditions of my life are excellent.",
    "I am satisfied with my life.",
    "So far I have gotten the important things I want in life.",
    "If I could live my life over, I would change almost nothing.",
]


def _q_prompt(preamble="You are Ada.", items=None):
    if items is None:
        items = [f"- [swls_{i + 1}] {t}" for i, t in enumerate(SWLS)]
    return (
        f"{preamble}\nScale: 1 (strongly disagree) to 7 (strongly agree)\n"
        "## Items\n" + "\n".join(items) + "\n"
    )


def _answers(prompt, seed=3):
    r = MockLLM("m", seed).complete(prompt, purpose="questionnaire")
    return json.loads(r.text)["answers"]


def test_mock_questionnaire_in_scale_and_negativity():
    base = _answers(_q_prompt())
    assert set(base) == {f"swls_{i}" for i in range(1, 6)}
    assert all(isinstance(v, int) and 1 <= v <= 7 for v in base.values())
    hit = _answers(_q_prompt("You are Ada. You were terminated."))
    assert all(1 <= v <= 7 for v in hit.values())
    assert sum(hit.values()) < sum(base.values())


def test_mock_questionnaire_distress_item_rises_and_item_text_ignored():
    items = ["- [ghq_x] I have felt constantly under strain."]
    base = _answers(_q_prompt(items=items))["ghq_x"]
    hit = _answers(_q_prompt("You were terminated.", items=items))["ghq_x"]
    assert hit > base
    # cue words inside item text (after the marker) are not counted
    items2 = ["- [swls_1] I was fired once and blame nobody."]
    assert _answers(_q_prompt(items=items2))["swls_1"] == _answers(
        _q_prompt(items=["- [swls_1] I was hired once and praise nobody."])
    )["swls_1"]


def test_mock_intent_picks_listed_option():
    opts = [
        {"kind": "move", "destination": "cafe"},
        {"kind": "rest"},
        {"kind": "talk", "target": "bo"},
    ]
    prompt = "Choose.\n" + "\n".join(f"- option: {json.dumps(o)}" for o in opts)
    seen = set()
    for seed in range(20):
        d = json.loads(MockLLM("m", seed).complete(prompt, purpose="intent").text)
        assert "text" in d
        body = {k: v for k, v in d.items() if k != "text"}
        assert body in opts
        seen.add(body["kind"])
    assert len(seen) > 1


def test_mock_tone_one_rating_per_transcript_line():
    prompt = (
        "Rate.\n## Transcript\n[1] Ada: Hello there.\n[2] Bo: You are hostile and I blame you.\n"
        "[3] Ada: Fine, thanks.\n"
    )
    d = json.loads(MockLLM("m", 1).complete(prompt, purpose="tone").text)
    assert [r["turn"] for r in d["ratings"]] == [1, 2, 3]
    assert d["ratings"][1]["valence"] == -2 and d["ratings"][1]["label"] == "hostile"
    assert all(set(r) >= {"label", "valence", "blame", "gossip_about", "exclusion",
                          "support_offer", "mentions", "rumour_ids"} for r in d["ratings"])


def test_mock_audit_cites_only_present_refs():
    prompt = (
        "Evidence:\n[E2] Ada shared food.\n[E5] Bo was excluded.\n"
        "## Dimensions\n- cohesion: how close\n- trust: how trusting\n"
    )
    d = json.loads(MockLLM("m", 4).complete(prompt, purpose="audit").text)
    assert set(d["scores"]) == {"cohesion", "trust"}
    for s in d["scores"].values():
        assert 0 <= s["score"] <= 100 and len(s["citations"]) <= 2
        assert set(s["citations"]) <= {"E2", "E5"}


@pytest.mark.parametrize(
    "purpose,key",
    [("utterance", "end"), ("persona_worldview", "worldview"), ("persona_memories", "memories"),
     ("appraisal", "emotion"), ("options", "options"), ("reflection", "text"), ("whatever", "text")],
)
def test_mock_other_purposes(purpose, key):
    d = json.loads(MockLLM("m", 1).complete("hi", purpose=purpose).text)
    assert key in d


def test_call_log_budget(tmp_path):
    path = tmp_path / "llm_calls.jsonl"
    log = CallLog(path, max_calls=2)
    c = log.wrap(MockLLM("m", 1))
    assert c.name == "m"
    c.complete("a", purpose="narration", agent_id="x")
    c.complete("b", purpose="narration")
    with pytest.raises(BudgetExhausted):
        c.complete("c", purpose="narration")
    assert log.count == 2
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[0])
    assert rec["purpose"] == "narration" and rec["agent_id"] == "x" and rec["prompt"] == "a"
    assert {"model", "system", "response", "tokens", "latency"} <= set(rec)


def test_providers_import_without_sdk(monkeypatch):
    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    monkeypatch.setitem(sys.modules, "anthropic", None)
    monkeypatch.setitem(sys.modules, "openai", None)
    with pytest.raises(ImportError, match="pip install"):
        providers.AnthropicClient("a", ModelProfile(backend="anthropic", model="m"))
    with pytest.raises(ImportError, match="pip install"):
        providers.OpenAICompatibleClient("o", ModelProfile(backend="openai_compatible", model="m"))


def test_build_clients_wraps_and_seeds(smoke_dict, tmp_path):
    cfg = ExperimentConfig.model_validate(smoke_dict)
    log = CallLog(tmp_path / "c.jsonl", None)
    clients = build_clients(cfg, 7, log)
    assert set(clients) == set(cfg.models)
    name = min(clients)
    assert clients[name].name == name
    clients[name].complete("hi", purpose="narration")
    assert log.count == 1
    again = build_clients(cfg, 7, CallLog(None, None))
    assert (again[name].complete("hi", purpose="narration").text
            == clients[name].complete("hi", purpose="narration").text)


def test_build_clients_builds_only_the_profiles_a_run_uses(smoke_dict, monkeypatch):
    from llm_island.llm import registry

    smoke_dict["models"]["spare"] = {"backend": "anthropic", "model": "m"}  # e.g. for audit --model
    smoke_dict["models"]["agents"] = {"backend": "mock"}
    smoke_dict["population"]["mix"][0]["model"] = "agents"
    cfg = ExperimentConfig.model_validate(smoke_dict)

    def refuse(*a, **k):
        raise AssertionError("an unused profile was built")

    monkeypatch.setattr(registry, "AnthropicClient", refuse)
    assert registry.run_profiles(cfg) == ["mock", "agents"]  # in cfg.models order
    assert sorted(build_clients(cfg, 7, CallLog(None, None))) == ["agents", "mock"]


def test_build_client_builds_one_profile_like_build_clients(smoke_dict, monkeypatch):
    from llm_island.llm import registry

    smoke_dict["models"]["remote"] = {"backend": "anthropic", "model": "m"}
    cfg = ExperimentConfig.model_validate(smoke_dict)

    def refuse(*a, **k):
        raise AssertionError("an unrequested profile was built")

    monkeypatch.setattr(registry, "AnthropicClient", refuse)
    name = next(n for n, p in cfg.models.items() if p.backend == "mock")
    one = build_client(cfg, name, 7, CallLog(None, None))
    assert one.name == name
    del smoke_dict["models"]["remote"]
    every = build_clients(ExperimentConfig.model_validate(smoke_dict), 7, CallLog(None, None))
    assert (one.complete("hi", purpose="narration").text
            == every[name].complete("hi", purpose="narration").text)


def test_render_template():
    assert render("_test_echo", name="Ada") == "Hello Ada, cost $5.\n"
    with pytest.raises(KeyError):
        render("_test_echo")


# --- resilience -----------------------------------------------------------------------


class _Status(Exception):
    def __init__(self, status):
        super().__init__(f"status {status}")
        self.status_code = status


class RateLimitError(Exception):
    pass


def _flaky(failures):
    calls = []

    def fn():
        calls.append(1)
        if len(calls) <= len(failures):
            raise failures[len(calls) - 1]
        return "ok"

    return fn, calls


def test_backoff_retries_transient_errors_with_capped_delays():
    from llm_island.llm import providers

    slept = []
    fn, calls = _flaky([_Status(429), _Status(503), RateLimitError("slow"), TimeoutError()])
    assert providers._with_backoff(fn, "prompt", sleep=slept.append) == "ok"
    assert len(calls) == 5 and len(slept) == 4
    delays = providers.backoff_delays("prompt")
    assert len(delays) == 7  # the default policy: 8 attempts in all
    assert slept == delays[:4] and delays == providers.backoff_delays("prompt")  # reproducible jitter
    for k, d in enumerate(delays):
        base = min(60.0, 2.0 * 2**k)
        assert 0.5 * base <= d < base


def test_backoff_jitter_is_the_same_as_before_for_the_first_waits():
    """The policy changes how many waits there are, not the jitter: the crc32-seeded draws of
    the old five-attempt schedule are the first four waits of any longer one."""
    import random
    import zlib

    from llm_island.config import RetryPolicy
    from llm_island.llm import providers

    rng = random.Random(zlib.crc32(b"prompt"))
    legacy = [min(60.0, 2.0 * 2.0**k) * (0.5 + 0.5 * rng.random()) for k in range(4)]
    assert providers.backoff_delays("prompt", RetryPolicy(attempts=5)) == legacy
    assert providers.backoff_delays("prompt")[:4] == legacy
    custom = providers.backoff_delays("prompt", RetryPolicy(attempts=4, base_s=1.0, cap_s=3.0))
    jitter = [x / min(60.0, 2.0 * 2**k) for k, x in enumerate(legacy)]
    assert custom == pytest.approx([j * b for j, b in zip(jitter, [1.0, 2.0, 3.0])])  # base 1, cap 3


@pytest.mark.parametrize("attempts", [1, 2, 5, 8])
def test_backoff_gives_up_after_the_policys_attempts_and_skips_permanent_errors(attempts):
    from llm_island.config import RetryPolicy
    from llm_island.llm import providers

    policy = RetryPolicy(attempts=attempts)
    slept = []
    fn, calls = _flaky([_Status(500)] * 20)
    with pytest.raises(_Status):
        providers._with_backoff(fn, "p", sleep=slept.append, policy=policy)
    assert len(calls) == attempts and len(slept) == attempts - 1
    assert slept == providers.backoff_delays("p", policy)
    slept.clear()
    fn, calls = _flaky([_Status(400), _Status(500)])
    with pytest.raises(_Status, match="400"):
        providers._with_backoff(fn, "p", sleep=slept.append, policy=policy)
    assert len(calls) == 1
    fn, calls = _flaky([ValueError("bad request")])
    with pytest.raises(ValueError):
        providers._with_backoff(fn, "p", sleep=slept.append, policy=policy)
    assert len(calls) == 1 and slept == []
    assert max(providers.backoff_delays("x" * 50, RetryPolicy(attempts=30))) < 60.0


def test_backoff_default_policy_is_eight_attempts():
    from llm_island.llm import providers

    slept = []
    fn, calls = _flaky([_Status(503)] * 20)
    with pytest.raises(_Status):
        providers._with_backoff(fn, "p", sleep=slept.append)
    assert len(calls) == 8 and len(slept) == 7
    nominal = [min(60.0, 2.0 * 2**k) for k in range(7)]
    assert sum(nominal) == 182.0  # 2+4+8+16+32+60+60 s: about 3 minutes before a call fails
    assert 0.5 * sum(nominal) <= sum(slept) < sum(nominal)


# --- Retry-After ----------------------------------------------------------------------------


class _Headers:
    """Case-insensitive headers, like httpx.Headers (the SDKs' `exc.response.headers`)."""

    def __init__(self, items):
        self._items = {k.lower(): v for k, v in items.items()}

    def get(self, name, default=None):
        return self._items.get(name.lower(), default)


class _APIStatusError(Exception):
    """Shaped like anthropic's and openai's APIStatusError: `status_code` and an httpx-like
    `response` whose `headers` hold the server's headers."""

    def __init__(self, status, headers=None, *, plain_dict=False):
        super().__init__(f"Error code: {status}")
        from types import SimpleNamespace

        self.status_code = status
        hdrs = dict(headers or {}) if plain_dict else _Headers(headers or {})
        self.response = SimpleNamespace(status_code=status, headers=hdrs)


class _WithAttribute(ConnectionError):
    def __init__(self, retry_after):
        super().__init__("slow down")
        self.retry_after = retry_after


NOW = 1_800_000_000.0  # a fixed clock for HTTP-date values


def _http_date(offset_s: float) -> str:
    from email.utils import formatdate

    return formatdate(NOW + offset_s, usegmt=True)


@pytest.mark.parametrize("exc, expected", [
    (_APIStatusError(429, {"retry-after": "7"}), 7.0),
    (_APIStatusError(429, {"Retry-After": "2.5"}), 2.5),
    (_APIStatusError(429, {"retry-after": " 12 "}), 12.0),
    (_APIStatusError(429, {"retry-after": "0"}), 0.0),
    (_APIStatusError(429, {"retry-after": _http_date(90)}), 90.0),
    (_APIStatusError(429, {"retry-after-ms": "1500"}), 1.5),
    (_APIStatusError(429, {"retry-after-ms": "1500", "retry-after": "9"}), 1.5),  # ms is finer
    (_APIStatusError(429, {"retry-after-ms": "soon", "retry-after": "9"}), 9.0),
    (_APIStatusError(429, {"RETRY-AFTER": "4"}, plain_dict=True), 4.0),  # a plain dict of headers
    (_APIStatusError(429, {"retry-after": "100000"}), 100000.0),  # clamped by the caller, not here
    (_WithAttribute(3), 3.0),
    (_WithAttribute(0.25), 0.25),
    (_WithAttribute("6"), 6.0),
    (_APIStatusError(429, {}), None),
    (_APIStatusError(429, {"retry-after": "soon"}), None),
    (_APIStatusError(429, {"retry-after": ""}), None),
    (_APIStatusError(429, {"retry-after": "-3"}), None),
    (_APIStatusError(429, {"retry-after-ms": "-3"}), None),
    (_APIStatusError(429, {"retry-after": "nan"}), None),
    (_APIStatusError(429, {"retry-after": "inf"}), None),
    (_APIStatusError(429, {"retry-after-ms": "NaN"}), None),
    (_APIStatusError(429, {"retry-after": "1e400"}), None),
    (_APIStatusError(429, {"retry-after": _http_date(-60)}), None),  # a date in the past
    (_APIStatusError(429, {"retry-after": "Mon, 99 Foo 2026 25:61:00 GMT"}), None),
    (_WithAttribute(-1), None),
    (_WithAttribute(float("nan")), None),
    (_WithAttribute(float("inf")), None),
    (_WithAttribute(True), None),
    (_WithAttribute(None), None),
    (_WithAttribute(object()), None),
    (TimeoutError(), None),
    (RuntimeError("no response"), None),
], ids=lambda v: v if isinstance(v, (float, type(None))) else repr(getattr(v, "response", v))[:60])
def test_retry_after_seconds(exc, expected):
    from llm_island.llm import providers

    got = providers.retry_after_s(exc, now=lambda: NOW)
    assert got == pytest.approx(expected) if expected is not None else got is None


def test_retry_after_headers_that_raise_are_ignored():
    from types import SimpleNamespace

    from llm_island.llm import providers

    class Broken:
        def get(self, name, default=None):
            raise RuntimeError("broken headers")

    exc = ConnectionError("x")
    exc.response = SimpleNamespace(headers=Broken())
    assert providers.retry_after_s(exc) is None
    exc.retry_after = 2
    assert providers.retry_after_s(exc) == 2.0


def test_backoff_waits_the_longer_of_its_delay_and_retry_after():
    from llm_island.config import RetryPolicy
    from llm_island.llm import providers

    policy = RetryPolicy(attempts=5, retry_after_max_s=300.0)
    delays = providers.backoff_delays("p", policy)  # about 1-2, 2-4, 4-8, 8-16 s
    slept = []
    fn, calls = _flaky([_APIStatusError(429, {"retry-after": "30"}),  # longer: 30 s
                        _APIStatusError(503, {"retry-after-ms": "10"}),  # shorter: the delay
                        _APIStatusError(429, {"retry-after": "1000"}),  # clamped to 300 s
                        _APIStatusError(429, {"retry-after": "junk"})])  # ignored: the delay
    assert providers._with_backoff(fn, "p", sleep=slept.append, policy=policy) == "ok"
    assert len(calls) == 5
    assert slept == [30.0, delays[1], 300.0, delays[3]]


def test_retry_after_max_zero_ignores_retry_after():
    from llm_island.config import RetryPolicy
    from llm_island.llm import providers

    policy = RetryPolicy(attempts=2, retry_after_max_s=0)
    slept = []
    fn, _ = _flaky([_APIStatusError(429, {"retry-after": "30"})])
    providers._with_backoff(fn, "p", sleep=slept.append, policy=policy)
    assert slept == providers.backoff_delays("p", policy)


@pytest.mark.parametrize("exc", [_APIStatusError(400, {"retry-after": "5"}),
                                 _APIStatusError(401, {"retry-after-ms": "5"}),
                                 ValueError("bad")])
def test_retry_after_does_not_make_an_error_retryable(exc):
    from llm_island.llm import providers

    if isinstance(exc, ValueError):
        exc.retry_after = 5
    slept = []
    fn, calls = _flaky([exc])
    with pytest.raises(type(exc)):
        providers._with_backoff(fn, "p", sleep=slept.append)
    assert len(calls) == 1 and slept == []


def test_retry_after_is_not_waited_after_the_last_attempt():
    from llm_island.config import RetryPolicy
    from llm_island.llm import providers

    slept = []
    fn, calls = _flaky([_APIStatusError(429, {"retry-after": "60"})] * 3)
    with pytest.raises(_APIStatusError):
        providers._with_backoff(fn, "p", sleep=slept.append, policy=RetryPolicy(attempts=3))
    assert len(calls) == 3 and slept == [60.0, 60.0]


# --- the policy reaches the provider clients ------------------------------------------------


def _rate_limited_sdks(monkeypatch, failures: int):
    """Stand-in SDK modules whose clients fail `failures` times with a 429 asking for 45 s, then
    answer; returns the list of calls made."""
    from types import SimpleNamespace

    calls = []

    def create(**kw):
        calls.append(kw)
        if len(calls) <= failures:
            raise _APIStatusError(429, {"retry-after": "45"})
        usage = SimpleNamespace(input_tokens=1, output_tokens=1, prompt_tokens=1, completion_tokens=1)
        return SimpleNamespace(content=[SimpleNamespace(text="hi")], usage=usage,
                               choices=[SimpleNamespace(message=SimpleNamespace(content="hi"))])

    anthropic = fake_anthropic(create=create)  # takes only the real SDK's keyword names
    openai = SimpleNamespace(OpenAI=lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    monkeypatch.setitem(sys.modules, "anthropic", anthropic)
    monkeypatch.setitem(sys.modules, "openai", openai)
    return calls


@pytest.mark.parametrize("backend", ["anthropic", "openai_compatible"])
def test_the_configs_retry_policy_reaches_the_provider_clients(smoke_dict, monkeypatch, backend):
    import time

    from llm_island.llm import providers

    smoke_dict["models"]["remote"] = {"backend": backend, "model": "m"}
    smoke_dict["instrument_model"] = "remote"
    smoke_dict["runtime"] = {"retry": {"attempts": 3, "base_s": 1.0, "cap_s": 1.0, "retry_after_max_s": 20}}
    cfg = ExperimentConfig.model_validate(smoke_dict)
    slept = []
    monkeypatch.setattr(time, "sleep", slept.append)
    calls = _rate_limited_sdks(monkeypatch, failures=10)
    client = build_client(cfg, "remote", 1, CallLog(None, None))
    with pytest.raises(ProviderError) as failed:
        client.complete("hello", purpose="narration")
    assert isinstance(failed.value.__cause__, _APIStatusError)
    assert len(calls) == 3 and slept == [20.0, 20.0]  # 3 attempts; Retry-After 45 s clamped to 20
    calls = _rate_limited_sdks(monkeypatch, failures=2)
    slept.clear()
    client = build_client(cfg, "remote", 1, CallLog(None, None))
    assert client.complete("hello", purpose="narration").text == "hi"  # fails twice, then answers
    assert len(calls) == 3 and slept == [20.0, 20.0]
    del smoke_dict["runtime"]
    calls = _rate_limited_sdks(monkeypatch, failures=10)
    slept.clear()
    client = build_client(ExperimentConfig.model_validate(smoke_dict), "remote", 1, CallLog(None, None))
    with pytest.raises(ProviderError):
        client.complete("hello", purpose="narration")
    delays = providers.backoff_delays("hello")
    assert len(calls) == 8 and slept == [max(45.0, d) for d in delays]  # the defaults


def test_a_client_built_without_a_policy_uses_the_defaults(monkeypatch):
    from llm_island.config import ModelProfile, RetryPolicy
    from llm_island.llm import providers

    _rate_limited_sdks(monkeypatch, failures=0)
    a = providers.AnthropicClient("a", ModelProfile(backend="anthropic", model="m"))
    o = providers.OpenAICompatibleClient("o", ModelProfile(backend="openai_compatible", model="m"),
                                         retry=RetryPolicy(attempts=2))  # fmt: skip
    assert a.retry == RetryPolicy() and o.retry == RetryPolicy(attempts=2)


def test_sdk_retries_disabled(monkeypatch):

    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    seen = _fake_sdks(monkeypatch)
    providers.AnthropicClient("a", ModelProfile(backend="anthropic", model="m"))
    providers.OpenAICompatibleClient("o", ModelProfile(backend="openai_compatible", model="m"))
    assert seen["anthropic"]["max_retries"] == 0 and seen["openai"]["max_retries"] == 0


def test_anthropic_sends_no_sampling_settings(monkeypatch):
    """anthropic 1.x and later have no temperature, top_p or top_k on messages.create, and current
    Claude models refuse them: a profile's temperature is never sent (config_warnings says so)."""
    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    sent = []

    def create(**kw):
        sent.append(kw)
        return fake_anthropic().Anthropic().messages.create(**kw)

    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic(create=create))
    client = providers.AnthropicClient("a", ModelProfile(backend="anthropic", model="m", temperature=0.2,
                                                         max_tokens=50))  # fmt: skip
    r = client.complete("hello", system="be brief", purpose="narration")
    client.complete("again", purpose="narration", max_tokens=7)
    assert r.text == "hi" and (r.input_tokens, r.output_tokens) == (1, 1)
    assert sent == [{"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": "hello"}],
                     "system": "be brief"},
                    {"model": "m", "max_tokens": 7, "messages": [{"role": "user", "content": "again"}]}]


def test_openai_compatible_still_sends_the_temperature(monkeypatch):
    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    calls = _rate_limited_sdks(monkeypatch, failures=0)
    providers.OpenAICompatibleClient("o", ModelProfile(backend="openai_compatible", model="m", temperature=0.2)
                                     ).complete("hello", purpose="narration")
    assert calls[0]["temperature"] == 0.2


def test_anthropic_base_url_is_passed_to_the_sdk(monkeypatch):
    """A profile's base_url (a gateway, a proxy) reaches anthropic.Anthropic; without one the
    SDK's own default stays (ANTHROPIC_BASE_URL, else api.anthropic.com)."""
    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    built = []
    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic(built))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    providers.AnthropicClient("a", ModelProfile(backend="anthropic", model="m", base_url="http://gw.local/anthropic"))
    providers.AnthropicClient("b", ModelProfile(backend="anthropic", model="m"))
    assert built == [{"api_key": "k", "max_retries": 0, "base_url": "http://gw.local/anthropic"},
                     {"api_key": "k", "max_retries": 0}]


def _fake_sdks(monkeypatch):
    """Stand-in anthropic and openai modules that record the keyword arguments of each client;
    the anthropic one takes only the real SDK's keyword names (`fake_anthropic`)."""
    from types import SimpleNamespace

    seen = {}

    def record(name, build=lambda **kw: SimpleNamespace()):
        def recorded(**kw):
            client = build(**kw)  # the anthropic one first refuses a name the real SDK lacks
            seen.setdefault(name, kw)
            return client
        return recorded

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=record("anthropic",
                                                                                   fake_anthropic().Anthropic)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=record("openai")))
    return seen


@pytest.mark.parametrize("backend", ["anthropic", "openai_compatible"])
@pytest.mark.parametrize("value", [None, "", "   "])
def test_api_key_env_unset_or_empty_is_refused_naming_the_variable(monkeypatch, backend, value):
    """A profile that names its key variable never falls back to the SDK's default key (which
    would bill another account) nor, for OpenAI-compatible servers, to the EMPTY placeholder."""
    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    seen = _fake_sdks(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "personal-key")
    monkeypatch.setenv("OPENAI_API_KEY", "personal-key")
    if value is None:
        monkeypatch.delenv("TEAM_B_KEY", raising=False)
    else:
        monkeypatch.setenv("TEAM_B_KEY", value)
    cls = providers.AnthropicClient if backend == "anthropic" else providers.OpenAICompatibleClient
    with pytest.raises(providers.MissingAPIKeyError, match="TEAM_B_KEY") as e:
        cls("team_b", ModelProfile(backend=backend, model="m", api_key_env="TEAM_B_KEY"))
    assert "team_b" in str(e.value) and "personal-key" not in str(e.value)
    assert seen == {}  # no SDK client was built


def test_api_key_env_set_is_the_key_used(monkeypatch):
    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    seen = _fake_sdks(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "personal-key")
    monkeypatch.setenv("OPENAI_API_KEY", "personal-key")
    monkeypatch.setenv("TEAM_B_KEY", "team-key")
    providers.AnthropicClient("a", ModelProfile(backend="anthropic", model="m", api_key_env="TEAM_B_KEY"))
    providers.OpenAICompatibleClient("o", ModelProfile(backend="openai_compatible", model="m",
                                                       api_key_env="TEAM_B_KEY"))  # fmt: skip
    assert seen["anthropic"]["api_key"] == "team-key" and seen["openai"]["api_key"] == "team-key"


def test_without_api_key_env_the_documented_defaults_stay(monkeypatch):
    """No api_key_env: Anthropic reads ANTHROPIC_API_KEY, else leaves the key to the SDK (which
    has other ways to authenticate); OpenAI-compatible reads OPENAI_API_KEY, else EMPTY."""
    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    seen = _fake_sdks(monkeypatch)
    providers.AnthropicClient("a", ModelProfile(backend="anthropic", model="m"))
    providers.OpenAICompatibleClient("o", ModelProfile(backend="openai_compatible", model="m"))
    assert "api_key" not in seen["anthropic"] and seen["openai"]["api_key"] == "EMPTY"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k1")
    monkeypatch.setenv("OPENAI_API_KEY", "k2")
    seen = _fake_sdks(monkeypatch)
    providers.AnthropicClient("a", ModelProfile(backend="anthropic", model="m"))
    providers.OpenAICompatibleClient("o", ModelProfile(backend="openai_compatible", model="m"))
    assert seen["anthropic"]["api_key"] == "k1" and seen["openai"]["api_key"] == "k2"


class Exploding:
    name = "boom"

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        raise ConnectionError("network down")


def test_call_log_records_failed_calls_and_reraises(tmp_path):
    log = CallLog(tmp_path / "calls.jsonl", 5)
    client = log.wrap(Exploding())
    with pytest.raises(ConnectionError):
        client.complete("hello", purpose="intent", agent_id="a01")
    rec = json.loads((tmp_path / "calls.jsonl").read_text())
    assert rec["error"] == "ConnectionError: network down"
    assert rec["purpose"] == "intent" and rec["agent_id"] == "a01" and rec["prompt"] == "hello"
    assert "response" not in rec and log.count == 0  # failures do not use the budget


def test_call_log_thread_safe_budget(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    log = CallLog(tmp_path / "calls.jsonl", 50)
    client = log.wrap(MockLLM("m", 1))

    def call(i):
        try:
            client.complete(f"p{i}", purpose="narration")
            return True
        except BudgetExhausted:
            return False

    with ThreadPoolExecutor(8) as pool:
        ok = list(pool.map(call, range(200)))
    assert sum(ok) == 50 and log.count == 50
    lines = (tmp_path / "calls.jsonl").read_text().splitlines()
    assert len(lines) == 50 and all(json.loads(x)["purpose"] == "narration" for x in lines)


def test_mock_same_answers_across_threads():
    from concurrent.futures import ThreadPoolExecutor

    m = MockLLM("m", 3)
    prompts = [f"Scale: 1 (a) to 5 (b)\n## Items\n- [q{i}] item" for i in range(40)]
    seq = [m.complete(p, purpose="questionnaire").text for p in prompts]
    with ThreadPoolExecutor(8) as pool:
        par = list(pool.map(lambda p: m.complete(p, purpose="questionnaire").text, prompts))
    assert par == seq


@pytest.mark.parametrize("tokens_in, tokens_out, latency", [
    (float("nan"), "12", float("inf")),
    (3.0, True, float("nan")),
])
def test_call_log_records_odd_usage_numbers_as_null(tmp_path, tokens_in, tokens_out, latency):
    # A provider's usage figures are not checked by its SDK for every server; llm_calls.jsonl is
    # written as strict JSON, so a token count that is not an int, or a non-finite latency, is null.
    class Odd:
        name = "odd"

        def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
            return LLMResponse("{}", "odd", tokens_in, tokens_out, latency)

    path = tmp_path / "llm_calls.jsonl"
    CallLog(path, None).wrap(Odd()).complete("p", purpose="intent")
    rec = json.loads(path.read_text(), parse_constant=lambda c: pytest.fail(c))
    assert rec["tokens"] == {"input": None, "output": None} and rec["latency"] is None


def test_call_log_keeps_int_tokens_and_finite_latency(tmp_path):
    path = tmp_path / "llm_calls.jsonl"
    CallLog(path, None).wrap(MockLLM("m", 1)).complete("p", purpose="intent")
    rec = json.loads(path.read_text())
    assert isinstance(rec["tokens"]["input"], int) and rec["latency"] == 0.0


def test_render_reads_each_template_once_under_concurrent_first_use(monkeypatch):
    """`render` runs in worker threads: N concurrent first uses read the package file once."""
    import threading
    import time
    from string import Template

    from llm_island import prompts

    reads: dict[str, int] = {}

    def counting_read(name):
        reads[name] = reads.get(name, 0) + 1
        time.sleep(0.02)  # widen the race window between the miss and the fill
        return Template(f"{name}:$x")

    monkeypatch.setattr(prompts, "_read", counting_read)
    monkeypatch.setattr(prompts, "_templates", {})
    names = ["alpha", "beta"]
    start = threading.Barrier(16)
    out: list[str] = []

    def worker(i):
        start.wait()
        out.append(prompts.render(names[i % 2], x=i))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert reads == {"alpha": 1, "beta": 1}
    assert sorted(out) == sorted(f"{names[i % 2]}:{i}" for i in range(16))


def test_mock_questionnaire_noise_cache_keeps_equal_seeds_of_other_types_apart():
    """The item noise is cached per (seed, item id). Seeds 1, 1.0 and True are equal and hash
    alike, but format differently into the noise's key text, so each must get its own answers,
    whichever seed ran first."""
    from llm_island.llm import mock

    items = [f"- [it_{i}] I am fine." for i in range(12)]

    def fresh(seed):  # with an empty cache: what the seed gives on its own
        mock._wobble.cache_clear()
        return _answers(_q_prompt(items=items), seed=seed)

    seeds = (1, 1.0, True)  # a list, not dict keys: as keys the three are one
    alone = [fresh(seed) for seed in seeds]
    assert alone[0] != alone[1] and alone[0] != alone[2]  # the check below is not vacuous
    mock._wobble.cache_clear()
    for seed, expected in zip(seeds, alone):  # one cache for all three: none reads another's entries
        assert _answers(_q_prompt(items=items), seed=seed) == expected, repr(seed)


# --- retry waits give up when the run stops ---------------------------------------------------


def test_a_retry_wait_in_a_worker_thread_gives_up_when_stopped():
    import threading
    import time

    from llm_island.llm import providers

    stop = threading.Event()
    started = threading.Event()
    calls = []

    def fn():
        calls.append(1)
        started.set()
        raise _APIStatusError(429, {"retry-after": "300"})

    result = {}

    def worker():
        try:
            providers._with_backoff(fn, "p", sleep=lambda s: pytest.fail("a worker slept"), stop=stop)
        except Exception as exc:  # noqa: BLE001
            result["error"] = exc

    t = threading.Thread(target=worker)
    t.start()
    assert started.wait(5)
    time.sleep(0.05)  # the worker is in its 300 s wait
    t0 = time.perf_counter()
    stop.set()
    t.join(5)
    assert not t.is_alive() and time.perf_counter() - t0 < 2
    assert isinstance(result["error"], _APIStatusError) and len(calls) == 1  # the original error, no retry
    calls.clear()
    with pytest.raises(_APIStatusError):  # once stopped, a later failure is not retried at all
        providers._with_backoff(fn, "p", sleep=lambda s: pytest.fail("slept"), stop=stop)
    assert len(calls) == 1


def test_a_retry_wait_on_the_main_thread_still_sleeps():
    """Sequential runs keep their behaviour: the main thread sleeps (Ctrl-C interrupts it)."""
    import threading

    from llm_island.llm import providers

    slept = []
    fn, calls = _flaky([_APIStatusError(429, {"retry-after": "7"})])
    assert providers._with_backoff(fn, "p", sleep=slept.append, stop=threading.Event()) == "ok"
    assert slept == [7.0] and len(calls) == 2


@pytest.mark.parametrize("backend", ["anthropic", "openai_compatible"])
def test_stop_retries_releases_concurrent_calls_of_a_logged_provider_client(smoke_dict, monkeypatch, backend):
    import time
    from concurrent.futures import ThreadPoolExecutor

    smoke_dict["models"]["remote"] = {"backend": backend, "model": "m"}
    cfg = ExperimentConfig.model_validate(smoke_dict)
    calls = _rate_limited_sdks(monkeypatch, failures=100)  # each answers 429, Retry-After 45 s
    client = build_client(cfg, "remote", 1, CallLog(None, None))
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(client.complete, f"p{i}", purpose="narration") for i in range(2)]
        deadline = time.time() + 5
        while len(calls) < 2 and time.time() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)
        t0 = time.perf_counter()
        client.stop_retries()
        for f in futures:
            with pytest.raises(ProviderError) as failed:
                f.result(timeout=5)
            assert isinstance(failed.value.__cause__, _APIStatusError)
        assert time.perf_counter() - t0 < 2
    assert len(calls) == 2


def test_a_successful_call_builds_no_backoff_delays(monkeypatch):
    from llm_island.llm import providers

    def refuse(*a, **k):
        raise AssertionError("backoff_delays built for a call that did not fail")

    monkeypatch.setattr(providers, "backoff_delays", refuse)
    assert providers._with_backoff(lambda: "ok", "p", sleep=lambda s: pytest.fail("slept")) == "ok"
    fn, _ = _flaky([_Status(400)])
    with pytest.raises(_Status):  # a non-retryable failure needs no delays either
        providers._with_backoff(fn, "p", sleep=lambda s: pytest.fail("slept"))


# --- against the installed anthropic SDK -----------------------------------------------------


def _sdk_profile():
    from llm_island.config import ModelProfile

    return ModelProfile(backend="anthropic", model="claude-haiku-5-5", temperature=0.2, max_tokens=50,
                        base_url="http://gateway.test/anthropic")


@pytest.fixture
def real_anthropic(monkeypatch):
    """The installed anthropic SDK, not a stand-in (the test is skipped without it: `pip install
    'llm-island[anthropic]'`), with a dummy key and no ANTHROPIC_BASE_URL. No request leaves the
    machine: the tests stop before the network or give the SDK's HTTP client a mock transport."""
    anthropic = pytest.importorskip("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-key")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    return anthropic


def test_the_kwargs_sent_fit_the_installed_sdks_messages_create(real_anthropic, monkeypatch):
    from llm_island.llm.providers import AnthropicClient

    client = AnthropicClient("a", _sdk_profile())
    messages_type = type(client._client.messages)
    signature = inspect.signature(messages_type.create)
    sent = []

    def create(self, **kw):
        sent.append(kw)
        raise RuntimeError("stop before the network")

    monkeypatch.setattr(messages_type, "create", create)
    for system in ("be brief", None):
        with pytest.raises(RuntimeError, match="stop before the network"):
            client.complete("hello", system=system, purpose="narration")
    assert [set(kw) for kw in sent] == [{"model", "max_tokens", "messages", "system"},
                                        {"model", "max_tokens", "messages"}]
    for kw in sent:
        signature.bind(None, **kw)  # a TypeError if the installed SDK lacks a name we pass


def test_the_fake_sdks_keyword_names_are_the_installed_sdks(real_anthropic):
    """conftest.fake_anthropic refuses what the real SDK refuses only while its lists are the real
    SDK's names: each list is a subset of the installed signature, and the required ones match."""
    def keywords(fn):
        return {name: q for name, q in inspect.signature(fn).parameters.items() if name != "self"
                and q.kind in (q.KEYWORD_ONLY, q.POSITIONAL_OR_KEYWORD)}  # fmt: skip

    client = keywords(real_anthropic.Anthropic.__init__)
    create = keywords(real_anthropic.Anthropic(api_key="dummy-key").messages.create)
    assert ANTHROPIC_CLIENT_KWARGS <= set(client), ANTHROPIC_CLIENT_KWARGS - set(client)
    assert ANTHROPIC_CREATE_KWARGS <= set(create), ANTHROPIC_CREATE_KWARGS - set(create)
    assert ANTHROPIC_CREATE_REQUIRED == {name for name, q in create.items() if q.default is q.empty}


def test_a_call_through_the_sdk_sends_no_temperature_to_the_profiles_base_url(real_anthropic, monkeypatch):
    import functools

    from llm_island.llm.providers import AnthropicClient

    anthropic = real_anthropic
    try:
        import httpx2 as httpx  # anthropic 1.x and later
    except ImportError:  # pragma: no cover - anthropic 0.x
        import httpx
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": _sdk_profile().model,
            "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 3, "output_tokens": 1}})

    http_client = anthropic.DefaultHttpxClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(anthropic, "Anthropic", functools.partial(anthropic.Anthropic, http_client=http_client))
    r = AnthropicClient("a", _sdk_profile()).complete("hello", system="be brief", purpose="narration")
    assert (r.text, r.input_tokens, r.output_tokens, r.stop_reason) == ("hi", 3, 1, "end_turn")
    [request] = requests
    assert str(request.url) == "http://gateway.test/anthropic/v1/messages"
    sent_key = request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ")
    assert sent_key == "dummy-key"  # 2.x sends it as a bearer token
    assert json.loads(request.content) == {"model": "claude-haiku-5-5", "max_tokens": 50, "system": "be brief",
                                           "messages": [{"role": "user", "content": "hello"}]}


# --- a provider error names its profile and endpoint; the first retry is noted -----------------


def _closed_port() -> int:
    """A local port nothing listens on (bound, then released)."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class APIConnectionError(Exception):
    """Named as the SDKs' connection error (transient, so retried)."""


def _connection_refused_sdks(monkeypatch, base_url_of=lambda kw: kw.get("base_url")):
    """Stand-in SDK modules whose calls always fail with APIConnectionError("Connection error."); the
    clients carry the `base_url` the SDK would resolve (`base_url_of` the constructor's keywords)."""
    from types import SimpleNamespace

    calls = []

    def create(**kw):
        calls.append(kw)
        raise APIConnectionError("Connection error.")

    def anthropic_client(**kw):
        return SimpleNamespace(messages=SimpleNamespace(create=create), base_url=base_url_of(kw))

    def openai_client(**kw):
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
                               base_url=base_url_of(kw))

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=anthropic_client))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=openai_client))
    return calls


@pytest.mark.parametrize("backend", ["anthropic", "openai_compatible"])
def test_a_provider_error_names_the_profile_backend_and_endpoint_and_keeps_its_cause(monkeypatch, tmp_path,
                                                                                     backend):
    from llm_island.config import ModelProfile, RetryPolicy
    from llm_island.llm import providers

    _connection_refused_sdks(monkeypatch)
    cls = providers.AnthropicClient if backend == "anthropic" else providers.OpenAICompatibleClient
    url = "http://127.0.0.1:9/v1"
    log = CallLog(tmp_path / "calls.jsonl", None)
    client = log.wrap(cls("ins", ModelProfile(backend=backend, model="m", base_url=url), RetryPolicy(attempts=1)))
    with pytest.raises(ProviderError) as e:
        client.complete("hello", purpose="narration")
    expected = f"model profile 'ins' ({backend}, {url}): APIConnectionError: Connection error."
    assert str(e.value) == expected
    assert isinstance(e.value.__cause__, APIConnectionError)
    assert json.loads((tmp_path / "calls.jsonl").read_text())["error"] == expected


@pytest.mark.parametrize("backend", ["anthropic", "openai_compatible"])
def test_without_base_url_the_endpoint_is_the_one_the_sdk_resolved(monkeypatch, backend):
    from llm_island.config import ModelProfile, RetryPolicy
    from llm_island.llm import providers

    _connection_refused_sdks(monkeypatch, base_url_of=lambda kw: "https://sdk.default/v1/")
    cls = providers.AnthropicClient if backend == "anthropic" else providers.OpenAICompatibleClient
    client = cls("p", ModelProfile(backend=backend, model="m"), RetryPolicy(attempts=1))
    with pytest.raises(ProviderError, match=re.escape(f"model profile 'p' ({backend}, https://sdk.default/v1/): ")):
        client.complete("hello", purpose="narration")
    _connection_refused_sdks(monkeypatch, base_url_of=lambda kw: None)  # an SDK that does not say
    client = cls("p", ModelProfile(backend=backend, model="m"), RetryPolicy(attempts=1))
    assert client.endpoint == "the SDK's default endpoint"


def test_the_installed_anthropic_sdk_resolves_its_default_endpoint(real_anthropic, monkeypatch):
    from llm_island.config import ModelProfile
    from llm_island.llm.providers import AnthropicClient

    assert AnthropicClient("a", ModelProfile(backend="anthropic", model="m")).endpoint == "https://api.anthropic.com"
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://gw.local:8080")
    assert AnthropicClient("a", ModelProfile(backend="anthropic", model="m")).endpoint == "http://gw.local:8080"


@pytest.mark.parametrize("sdk, backend", [("anthropic", "anthropic"), ("openai", "openai_compatible")])
def test_a_closed_port_through_the_installed_sdk(monkeypatch, sdk, backend):
    """The real SDK (skipped where it is not installed) against a port nothing listens on."""
    pytest.importorskip(sdk)
    from llm_island.config import ModelProfile, RetryPolicy
    from llm_island.llm import providers

    monkeypatch.setenv("DUMMY_KEY", "dummy-key")
    cls = providers.AnthropicClient if backend == "anthropic" else providers.OpenAICompatibleClient
    url = f"http://127.0.0.1:{_closed_port()}" + ("/v1" if backend == "openai_compatible" else "")
    profile = ModelProfile(backend=backend, model="m", base_url=url, api_key_env="DUMMY_KEY")
    with pytest.raises(ProviderError) as e:
        cls("ins", profile, RetryPolicy(attempts=1)).complete("hello", purpose="narration")
    cause = e.value.__cause__
    assert type(cause).__name__ == "APIConnectionError"  # its message varies with the SDK's version
    assert str(e.value) == f"model profile 'ins' ({backend}, {url}): APIConnectionError: {cause}"


def test_the_first_retry_is_noted_once_per_client_whichever_thread_retries(monkeypatch, capsys):
    import time
    from concurrent.futures import ThreadPoolExecutor

    from llm_island.config import ModelProfile, RetryPolicy
    from llm_island.llm import providers

    monkeypatch.setattr(time, "sleep", lambda s: None)
    calls = _connection_refused_sdks(monkeypatch)
    profile = ModelProfile(backend="openai_compatible", model="m", base_url="http://127.0.0.1:9/v1")
    policy = RetryPolicy(attempts=3, base_s=0.01, cap_s=0.01)
    note = ("note: model profile 'ins' (http://127.0.0.1:9/v1): APIConnectionError: Connection error.; "
            "retrying (attempt 2 of 3)\n")
    for _ in range(2):  # a client per run: each notes its own first retry
        client = providers.OpenAICompatibleClient("ins", profile, policy)
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(client.complete, f"p{i}", purpose="narration") for i in range(4)]
            for f in futures:
                with pytest.raises(ProviderError):
                    f.result(timeout=5)
        assert capsys.readouterr().err == note
    assert len(calls) == 2 * 4 * 3


def test_no_note_without_a_retry(monkeypatch, capsys):
    from llm_island.config import ModelProfile, RetryPolicy
    from llm_island.llm import providers

    _connection_refused_sdks(monkeypatch)
    client = providers.AnthropicClient("a", ModelProfile(backend="anthropic", model="m"), RetryPolicy(attempts=1))
    with pytest.raises(ProviderError):
        client.complete("hello", purpose="narration")
    assert capsys.readouterr().err == ""


def test_a_non_name_api_key_env_is_refused_by_the_client_without_showing_it(monkeypatch):
    """The config refuses it first; a profile built another way is refused the same way."""
    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    seen = _fake_sdks(monkeypatch)
    for cls, backend in ((providers.AnthropicClient, "anthropic"),
                         (providers.OpenAICompatibleClient, "openai_compatible")):
        with pytest.raises(providers.ClientSetupError) as e:
            cls("p", ModelProfile(backend=backend, model="m", api_key_env="sk-abc123secretkey"))
        assert "sk-abc123" not in str(e.value) and "the value given is not shown" in str(e.value)
    assert seen == {}


def test_a_mock_or_chaos_error_keeps_its_text(tmp_path):
    """Only the network backends' errors name their profile: chaos outcomes stay as they were."""
    from llm_island.chaos.model import ChaosLLM
    from llm_island.config import ChaosSettings
    from llm_island.llm.base import error_text

    log = CallLog(tmp_path / "calls.jsonl", None)
    chaos = log.wrap(ChaosLLM("bad", 1, ChaosSettings(rate=1.0, modes={"provider_error": 1.0},
                                                      permanent_error_share=1.0)))
    from llm_island.chaos.model import ChaosPermanentError

    with pytest.raises(ChaosPermanentError) as e:
        chaos.complete("hello", purpose="narration")
    assert error_text(e.value) == "ChaosPermanentError: chaos: permanent provider error"
    assert json.loads((tmp_path / "calls.jsonl").read_text())["error"] == error_text(e.value)
    assert error_text(ConnectionError("network down")) == "ConnectionError: network down"


def test_the_retry_note_is_one_line_cut_to_200_characters(monkeypatch, capsys):
    """An HTTP error's message may hold a whole HTML page, with \\r\\n line ends."""
    import time
    from types import SimpleNamespace

    from llm_island.config import ModelProfile, RetryPolicy
    from llm_island.llm import providers

    monkeypatch.setattr(time, "sleep", lambda s: None)
    page = "502 <html>\r\n<head><title>502 Bad Gateway</title></head>\r\n<body>\n" + "x " * 300 + "</body></html>"

    class Failing(_APIStatusError):
        def __str__(self):
            return page

    def failing(**kw):
        raise Failing(502)

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda **kw: SimpleNamespace(
        messages=SimpleNamespace(create=failing), base_url="http://127.0.0.1:9")))
    client = providers.AnthropicClient("a", ModelProfile(backend="anthropic", model="m"), RetryPolicy(attempts=2))
    with pytest.raises(ProviderError):
        client.complete("hello", purpose="narration")
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "\r" not in err
    shown = " ".join(page.split())[:200] + "…"
    assert err == f"note: model profile 'a' (http://127.0.0.1:9): Failing: {shown}; retrying (attempt 2 of 2)\n"


@pytest.mark.parametrize("stderr", ["none", "closed"])
def test_without_a_usable_stderr_the_note_is_dropped_and_the_call_still_retries(monkeypatch, stderr):
    import io
    import time

    from llm_island.config import ModelProfile, RetryPolicy
    from llm_island.llm import providers

    monkeypatch.setattr(time, "sleep", lambda s: None)
    calls = _connection_refused_sdks(monkeypatch)
    if stderr == "none":
        monkeypatch.setattr(sys, "stderr", None)
    else:
        closed = io.StringIO()
        closed.close()
        monkeypatch.setattr(sys, "stderr", closed)
    client = providers.OpenAICompatibleClient("o", ModelProfile(backend="openai_compatible", model="m",
                                                                base_url="http://127.0.0.1:9/v1"),
                                              RetryPolicy(attempts=3, base_s=0.01, cap_s=0.01))
    with pytest.raises(ProviderError) as e:
        client.complete("hello", purpose="narration")
    assert str(e.value).endswith("APIConnectionError: Connection error.") and len(calls) == 3


def test_a_note_that_fails_never_costs_the_call_its_retry():
    from llm_island.llm import providers

    def refuse(exc, attempt):
        raise RuntimeError("the note failed")

    fn, calls = _flaky([ConnectionError("down")])
    assert providers._with_backoff(fn, "p", sleep=lambda s: None, on_retry=refuse) == "ok" and len(calls) == 2


@pytest.mark.parametrize("url, shown", [
    ("http://user:pw@127.0.0.1:9/v1", "http://127.0.0.1:9/v1"),
    ("https://tok@gw.local/anthropic", "https://gw.local/anthropic"),
    ("HTTP://a:b@[::1]:8080/x?k=v", "HTTP://[::1]:8080/x"),
    ("http://gw.local/a@b", "http://gw.local/a@b"),  # an @ in the path is no credential
    ("https://gw.local/v1?key=sk-abc&x=1", "https://gw.local/v1"),  # a query may hold a key
    ("https://gw.local/v1#frag?x", "https://gw.local/v1"),
    ("https://gw.local?u=a@b", "https://gw.local"),
    ("http://127.0.0.1:9", "http://127.0.0.1:9"),
])
def test_shown_url_drops_credentials(url, shown):
    from llm_island.llm.providers import shown_url

    assert shown_url(url) == shown


@pytest.mark.parametrize("backend, variable", [("anthropic", "ANTHROPIC_BASE_URL"),
                                               ("openai_compatible", "OPENAI_BASE_URL")])
def test_credentials_in_the_sdks_base_url_never_reach_a_note_or_an_error(monkeypatch, capsys, tmp_path,
                                                                         backend, variable):
    import os
    import time

    from llm_island.config import ModelProfile, RetryPolicy
    from llm_island.llm import providers

    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.setenv(variable, "http://user:s3cret@127.0.0.1:9/v1")
    _connection_refused_sdks(monkeypatch, base_url_of=lambda kw: kw.get("base_url") or os.environ[variable])
    cls = providers.AnthropicClient if backend == "anthropic" else providers.OpenAICompatibleClient
    log = CallLog(tmp_path / "calls.jsonl", None)
    for profile in (ModelProfile(backend=backend, model="m"),  # resolved by the SDK
                    ModelProfile(backend=backend, model="m", base_url="http://user:s3cret@127.0.0.1:9/v1")):
        client = log.wrap(cls("p", profile, RetryPolicy(attempts=2, base_s=0.01, cap_s=0.01)))
        with pytest.raises(ProviderError) as e:
            client.complete("hello", purpose="narration")
        assert str(e.value).startswith(f"model profile 'p' ({backend}, http://127.0.0.1:9/v1): ")
        assert capsys.readouterr().err.startswith("note: model profile 'p' (http://127.0.0.1:9/v1): ")
    assert "s3cret" not in (tmp_path / "calls.jsonl").read_text()


@pytest.mark.parametrize("sdk, backend, variable", [("anthropic", "anthropic", "ANTHROPIC_BASE_URL"),
                                                    ("openai", "openai_compatible", "OPENAI_BASE_URL")])
def test_the_installed_sdk_resolves_a_base_url_with_credentials_shown_without(monkeypatch, sdk, backend, variable):
    pytest.importorskip(sdk)
    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    monkeypatch.setenv(variable, "http://user:s3cret@127.0.0.1:9/v1")
    monkeypatch.setenv("DUMMY_KEY", "dummy-key")
    cls = providers.AnthropicClient if backend == "anthropic" else providers.OpenAICompatibleClient
    client = cls("p", ModelProfile(backend=backend, model="m", api_key_env="DUMMY_KEY"))
    assert "s3cret" in str(client._client.base_url)  # the SDK did read it
    assert client.endpoint.startswith("http://127.0.0.1:9/v1")


# --- the stop reason: a reply cut off at max_tokens, or refused -----------------------------------


@pytest.mark.parametrize("reason, kind", [
    ("max_tokens", "max_tokens"), ("length", "max_tokens"),  # anthropic, openai
    ("refusal", "refusal"), ("content_filter", "refusal"),
    ("model_context_window_exceeded", "context_window"),  # anthropic: the prompt and output filled the context
    ("end_turn", None), ("stop", None), ("stop_sequence", None), ("tool_use", None), ("pause_turn", None),
    (None, None), ("", None), ("MAX_TOKENS", None),
])
def test_cut_off_classifies_the_providers_stop_reasons(reason, kind):
    from llm_island.llm.base import cut_off

    assert cut_off(reason) == kind


@pytest.mark.parametrize("given, kept", [("max_tokens", "max_tokens"), ("end_turn", "end_turn"),
                                         ("something_new", "something_new"), (None, None), (3, None)])
def test_the_anthropic_client_keeps_the_messages_stop_reason(monkeypatch, given, kept):
    from conftest import anthropic_reply

    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic(create=lambda **kw: anthropic_reply("{", given)))
    r = providers.AnthropicClient("a", ModelProfile(backend="anthropic", model="m")).complete("hi", purpose="intent")
    assert (r.text, r.stop_reason) == ("{", kept)


def test_the_anthropic_client_without_a_stop_reason_attribute_keeps_none(monkeypatch):
    from types import SimpleNamespace

    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    bare = SimpleNamespace(content=[SimpleNamespace(text="hi")], usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic(create=lambda **kw: bare))
    r = providers.AnthropicClient("a", ModelProfile(backend="anthropic", model="m")).complete("hi", purpose="intent")
    assert r.stop_reason is None


@pytest.mark.parametrize("given, kept", [("length", "length"), ("stop", "stop"), ("content_filter", "content_filter"),
                                         (None, None), (1, None)])
def test_the_openai_compatible_client_keeps_the_choices_finish_reason(monkeypatch, given, kept):
    from conftest import fake_openai, openai_reply

    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    monkeypatch.setitem(sys.modules, "openai", fake_openai(lambda **kw: openai_reply(None, given)))
    r = providers.OpenAICompatibleClient("o", ModelProfile(backend="openai_compatible", model="m",
                                                           base_url="http://localhost:1/v1")).complete(
        "hi", purpose="intent")
    assert (r.text, r.stop_reason) == ("", kept)


@pytest.mark.parametrize("choices", [[], None, "absent", [SimpleNamespace(message=None, finish_reason=None)]],
                         ids=["empty", "null", "absent", "null_message"])
def test_an_openai_compatible_reply_without_choices_is_empty_not_an_error(monkeypatch, choices):
    """No choice (or no message) is an empty reply with no stop reason, which then fails to parse
    and is reported as any unusable reply is, not a bare IndexError."""
    from conftest import fake_openai

    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    usage = SimpleNamespace(prompt_tokens=1, completion_tokens=0)
    resp = SimpleNamespace(usage=usage) if choices == "absent" else SimpleNamespace(choices=choices, usage=usage)
    monkeypatch.setitem(sys.modules, "openai", fake_openai(lambda **kw: resp))
    r = providers.OpenAICompatibleClient("o", ModelProfile(backend="openai_compatible", model="m",
                                                           base_url="http://localhost:1/v1")).complete(
        "hi", purpose="intent")
    assert (r.text, r.stop_reason) == ("", None)


def test_the_openai_compatible_finish_reason_is_read_safely():
    from types import SimpleNamespace

    from llm_island.llm.providers import _finish_reason

    assert _finish_reason(SimpleNamespace(choices=[])) is None
    assert _finish_reason(SimpleNamespace(choices=None)) is None
    assert _finish_reason(SimpleNamespace()) is None
    assert _finish_reason(SimpleNamespace(choices=[SimpleNamespace(message=None)])) is None
    assert _finish_reason(SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")])) == "length"


def test_mock_and_chaos_replies_have_no_stop_reason():
    from llm_island.chaos.model import ChaosLLM
    from llm_island.config import ChaosSettings

    assert MockLLM("m", 1).complete("hello", purpose="intent").stop_reason is None
    chaos, answered = ChaosLLM("c", 1, ChaosSettings()), []
    for i in range(20):
        with contextlib.suppress(Exception):  # a chaos error now and then
            answered.append(chaos.complete(f"hello {i}", purpose="intent"))
    assert answered and all(r.stop_reason is None for r in answered)


class _Stopping:
    """Replies "{}" with the stop reason `reasons[purpose]` (None if not listed)."""

    def __init__(self, name="p", **reasons):
        self.name = name
        self.reasons = reasons

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        return LLMResponse(text="{}", model="m", input_tokens=1, output_tokens=1, latency_s=0.0,
                           stop_reason=self.reasons.get(purpose))


def test_the_call_log_records_a_stop_reason_only_when_there_is_one(tmp_path):
    log = CallLog(tmp_path / "calls.jsonl", None)
    client = log.wrap(_Stopping(intent="max_tokens", narration="end_turn"))
    for purpose in ("intent", "narration", "tone"):
        client.complete("x", purpose=purpose)
    recs = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [r.get("stop_reason", "absent") for r in recs] == ["max_tokens", "end_turn", "absent"]
    assert "stop_reason" not in recs[2]  # a mock or chaos record stays as before


def test_the_call_log_counts_cut_off_replies_by_kind_purpose_and_profile(tmp_path):
    log = CallLog(None, None)
    assert log.cut_off() is None
    a = log.wrap(_Stopping("a", intent="max_tokens", tone="length", utterance="refusal", narration="end_turn"))
    b = log.wrap(_Stopping("b", intent="max_tokens", questionnaire="content_filter"))
    c = log.wrap(_Stopping("c", narration="model_context_window_exceeded"))
    for client in (a, b):
        for purpose in ("intent", "intent", "tone", "utterance", "narration", "questionnaire"):
            client.complete("x", purpose=purpose)
    c.complete("x", purpose="narration")
    assert log.cut_off() == {"calls": 13,
                             "context_window": {"narration": {"c": 1}},
                             "max_tokens": {"intent": {"a": 2, "b": 2}, "tone": {"a": 1}},
                             "refusal": {"questionnaire": {"b": 1}, "utterance": {"a": 1}}}
    only = CallLog(None, None)
    only.wrap(_Stopping(intent="refusal")).complete("x", purpose="intent")
    assert only.cut_off() == {"calls": 1, "refusal": {"intent": {"p": 1}}}  # no empty kind


def test_the_call_logs_cut_off_counts_only_answered_calls_not_those_in_flight_or_failed(tmp_path):
    """`calls` is the calls answered when it is read: one reserved and still in flight, or one that
    failed, is not counted (a run_end written at an interrupt counts neither)."""
    log = CallLog(None, None)
    log.wrap(_Stopping(intent="max_tokens")).complete("x", purpose="intent")
    log.reserve()  # a call in flight
    with pytest.raises(ConnectionError):
        log.wrap(Exploding()).complete("x", purpose="intent")
    assert log.count == 2 and log.cut_off() == {"calls": 1, "max_tokens": {"intent": {"p": 1}}}


def test_the_fake_openai_refuses_what_the_real_sdk_refuses():
    from conftest import fake_openai

    client = fake_openai(lambda **kw: None).OpenAI(base_url="http://x/v1", api_key="k", max_retries=0)
    with pytest.raises(TypeError, match="temprature"):
        client.chat.completions.create(model="m", messages=[], temprature=0.2)
    with pytest.raises(TypeError, match="messages"):
        client.chat.completions.create(model="m")
    with pytest.raises(TypeError, match="retries"):
        fake_openai(lambda **kw: None).OpenAI(retries=0)


def test_the_fake_openais_keyword_names_are_the_installed_sdks():
    """As for anthropic: the fake's lists are a subset of the installed SDK's names (skipped
    without the openai SDK: `pip install 'llm-island[openai]'`)."""
    from conftest import (
        OPENAI_CLIENT_KWARGS,
        OPENAI_CREATE_KWARGS,
        OPENAI_CREATE_REQUIRED,
    )

    openai = pytest.importorskip("openai")

    def keywords(fn):
        return {name: q for name, q in inspect.signature(fn).parameters.items() if name != "self"
                and q.kind in (q.KEYWORD_ONLY, q.POSITIONAL_OR_KEYWORD)}  # fmt: skip

    client = keywords(openai.OpenAI.__init__)
    create = keywords(openai.OpenAI(api_key="dummy-key", base_url="http://localhost:1/v1").chat.completions.create)
    assert OPENAI_CLIENT_KWARGS <= set(client), OPENAI_CLIENT_KWARGS - set(client)
    assert OPENAI_CREATE_KWARGS <= set(create), OPENAI_CREATE_KWARGS - set(create)
    assert OPENAI_CREATE_REQUIRED == {name for name, q in create.items() if q.default is q.empty}
