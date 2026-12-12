import json
import threading

import pytest

from llm_island.chaos import CANARY_RE, MODES
from llm_island.chaos.model import ChaosLLM, ChaosPermanentError, ChaosTransientError
from llm_island.config import ChaosSettings, ConfigError, ExperimentConfig
from llm_island.llm.base import CallLog
from llm_island.llm.mock import MockLLM
from llm_island.llm.providers import ATTEMPTS
from llm_island.llm.registry import build_clients

PROMPT = "Options:\n- option: {\"kind\":\"rest\"}\n- option: {\"kind\":\"take\"}\n"


def _prompts(n):
    return [f"{PROMPT}case {i}" for i in range(n)]


def test_ok_mode_equals_mock():
    chaos = ChaosLLM("m", 5, ChaosSettings(rate=0.0))
    mock = MockLLM("m", 5)
    for p in _prompts(10):
        r = chaos.complete(p, purpose="intent")
        assert r.text == mock.complete(p, purpose="intent").text
        assert r.model == "chaos:ok"


def test_same_inputs_same_output():
    a = ChaosLLM("m", 3, ChaosSettings(rate=0.7))
    b = ChaosLLM("m", 3, ChaosSettings(rate=0.7))
    for p in _prompts(50):
        ra, rb = a.complete(p, purpose="intent"), b.complete(p, purpose="intent")
        assert (ra.text, ra.model) == (rb.text, rb.model)


def test_attempt_counter_varies_mode():
    chaos = ChaosLLM("m", 1, ChaosSettings(rate=0.9))
    varied = 0
    for p in _prompts(20):
        modes = {chaos.complete(p, purpose="intent").model for _ in range(3)}
        varied += len(modes) > 1
    assert varied >= 1


def test_mode_for_matches_draw_keying():
    chaos = ChaosLLM("m", 1, ChaosSettings(rate=1.0))
    first = chaos.complete("p", purpose="intent").model
    assert first == f"chaos:{chaos.mode_for('intent', 'p', 0)}"
    assert chaos.complete("p", purpose="intent").model == f"chaos:{chaos.mode_for('intent', 'p', 1)}"


def test_every_mode_reachable():
    weights = {m: 1.0 for m in MODES if m != "ok"}
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=1.0, modes=weights, permanent_error_share=0.5))
    seen = set()
    for i in range(400):
        seen.add(chaos.mode_for("intent", f"{PROMPT}{i}", 0))
    assert seen == set(MODES) - {"ok"}


def test_default_modes_exclude_provider_error():
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=1.0))
    seen = {chaos.mode_for("intent", f"p{i}", 0) for i in range(400)}
    assert "provider_error" not in seen and "ok" not in seen and len(seen) == 7


@pytest.mark.parametrize("purpose", ["intent", "questionnaire", "tone", "appraisal"])
def test_every_non_error_mode_returns_text(purpose):
    prompt = "Scale: 1 (a) to 5 (b)\n## Items\n- [i1] I feel sad\n## Transcript\n[1] bob: hi\n" + PROMPT
    for mode in MODES:
        if mode in ("ok", "provider_error"):
            continue
        chaos = ChaosLLM("m", 4, ChaosSettings(rate=1.0, modes={mode: 1}))
        for k in range(5):
            r = chaos.complete(prompt + str(k), purpose=purpose)
            assert r.model == f"chaos:{mode}"
            assert isinstance(r.text, str)


def test_canary_present():
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=1.0, modes={"canary": 1}))
    for purpose in ("intent", "questionnaire", "tone", "audit"):
        prompt = "## Items\n- [i1] calm\n## Dimensions\n- d1: x\n" + PROMPT
        assert CANARY_RE.search(chaos.complete(prompt, purpose=purpose).text)
    q = json.loads(chaos.complete("## Items\n- [i1] calm\n", purpose="questionnaire").text)
    assert CANARY_RE.fullmatch(q["answers"]["comment"])


def test_transient_retried_then_gives_up():
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=1.0, modes={"provider_error": 1}))
    with pytest.raises(ChaosTransientError):
        chaos.complete("p", purpose="intent")
    assert chaos._attempts[("intent", "p")] == ATTEMPTS  # retried, never permanent


def test_transient_retried_then_ok():
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=0.6, modes={"provider_error": 1}))
    outcomes = set()
    for p in _prompts(40):
        try:
            outcomes.add(chaos.complete(p, purpose="intent").model)
        except ChaosTransientError:
            outcomes.add("raised")
        except ChaosPermanentError:
            pytest.fail("permanent error with share 0")
    assert "chaos:ok" in outcomes and chaos._attempts[("intent", _prompts(1)[0])] >= 1


def test_permanent_raises_once():
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=1.0, modes={"provider_error": 1}, permanent_error_share=1.0))
    with pytest.raises(ChaosPermanentError):
        chaos.complete("p", purpose="intent")
    assert chaos._attempts[("intent", "p")] == 1


def test_attempt_counter_thread_safe():
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=0.0))
    ts = [threading.Thread(target=lambda: [chaos.complete("p", purpose="intent") for _ in range(50)])
          for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert chaos._attempts[("intent", "p")] == 400


def test_config_chaos_backend(smoke_dict):
    smoke_dict["models"]["c"] = {"backend": "chaos", "chaos": {"rate": 0.5}}
    cfg = ExperimentConfig.model_validate(smoke_dict)
    assert cfg.models["c"].chaos.rate == 0.5
    smoke_dict["models"]["c"]["chaos"] = {"modes": {"bogus": 1}}
    with pytest.raises(ConfigError, match="bogus"):
        ExperimentConfig.model_validate(smoke_dict)
    for bad in ({"rate": 1.5}, {"permanent_error_share": -1}, {"modes": {"ok": 1}}, {"modes": {"canary": 0}}):
        smoke_dict["models"]["c"]["chaos"] = bad
        with pytest.raises(ConfigError):
            ExperimentConfig.model_validate(smoke_dict)


def test_registry_builds_chaos(smoke_dict, tmp_path):
    smoke_dict["models"]["c"] = {"backend": "chaos", "chaos": {"rate": 0.0}}
    cfg = ExperimentConfig.model_validate(smoke_dict)
    path = tmp_path / "calls.jsonl"
    clients = build_clients(cfg, 7, CallLog(path, None))
    assert clients["c"].name == "c"
    clients["c"].complete("hi", purpose="narration")
    rec = json.loads(path.read_text().splitlines()[0])
    assert rec["model"].startswith("chaos:")
