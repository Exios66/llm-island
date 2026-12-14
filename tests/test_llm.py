import json
import sys

import pytest

from llm_island.config import ExperimentConfig
from llm_island.llm.base import BudgetExhausted, CallLog, LLMResponse, complete_json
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
    assert slept == delays == providers.backoff_delays("prompt")  # reproducible jitter
    for k, d in enumerate(delays):
        base = min(60.0, 2.0 * 2**k)
        assert 0.5 * base <= d < base


def test_backoff_gives_up_after_five_attempts_and_skips_permanent_errors():
    from llm_island.llm import providers

    slept = []
    fn, calls = _flaky([_Status(500)] * 9)
    with pytest.raises(_Status):
        providers._with_backoff(fn, "p", sleep=slept.append)
    assert len(calls) == 5 and len(slept) == 4
    fn, calls = _flaky([_Status(400), _Status(500)])
    with pytest.raises(_Status, match="400"):
        providers._with_backoff(fn, "p", sleep=slept.append)
    assert len(calls) == 1
    fn, calls = _flaky([ValueError("bad request")])
    with pytest.raises(ValueError):
        providers._with_backoff(fn, "p", sleep=slept.append)
    assert len(calls) == 1
    assert max(providers.backoff_delays("x" * 50)) < 60.0


def test_sdk_retries_disabled(monkeypatch):
    from types import SimpleNamespace

    from llm_island.config import ModelProfile
    from llm_island.llm import providers

    seen = {}
    fake = SimpleNamespace(Anthropic=lambda **kw: seen.setdefault("anthropic", kw),
                           OpenAI=lambda **kw: seen.setdefault("openai", kw))
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    monkeypatch.setitem(sys.modules, "openai", fake)
    providers.AnthropicClient("a", ModelProfile(backend="anthropic", model="m"))
    providers.OpenAICompatibleClient("o", ModelProfile(backend="openai_compatible", model="m"))
    assert seen["anthropic"]["max_retries"] == 0 and seen["openai"]["max_retries"] == 0


def _fake_sdks(monkeypatch):
    """Stand-in anthropic and openai modules that record the keyword arguments of each client."""
    from types import SimpleNamespace

    seen = {}
    fake = SimpleNamespace(Anthropic=lambda **kw: seen.setdefault("anthropic", kw),
                           OpenAI=lambda **kw: seen.setdefault("openai", kw))
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    monkeypatch.setitem(sys.modules, "openai", fake)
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
