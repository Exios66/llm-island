import json
import pickle
import threading

import pytest

from llm_island.chaos import CANARY_RE, MODES
from llm_island.chaos.model import (
    CHAOS_RETRY,
    ChaosLLM,
    ChaosPermanentError,
    ChaosTransientError,
)
from llm_island.config import ChaosSettings, ConfigError, ExperimentConfig
from llm_island.llm.base import CallLog, _extract_object
from llm_island.llm.mock import MockLLM
from llm_island.llm.registry import build_client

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


def test_retry_index_varies_mode():
    chaos = ChaosLLM("m", 1, ChaosSettings(rate=0.9))
    varied = sum(len({chaos.mode_for("intent", p, a) for a in range(3)}) > 1 for p in _prompts(20))
    assert varied >= 1


def test_mode_for_matches_draw_keying():
    chaos = ChaosLLM("m", 1, ChaosSettings(rate=1.0))
    first = chaos.complete("p", purpose="intent").model
    assert first == f"chaos:{chaos.mode_for('intent', 'p', 0)}"
    assert chaos.complete("p", purpose="intent").model == first  # a new call starts at attempt 0


def _spy_attempts(chaos, monkeypatch):
    seen = []
    real = chaos._draw

    def draw(purpose, prompt, attempt):
        seen.append(attempt)
        return real(purpose, prompt, attempt)

    monkeypatch.setattr(chaos, "_draw", draw)
    return seen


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


PURPOSES = ("intent", "utterance", "tone", "questionnaire", "persona_worldview", "appraisal", "options", "audit")
FULL_PROMPT = ("Scale: 1 (a) to 5 (b)\n## Items\n- [i1] I feel sad\n- [i2] calm\n"
               "## Transcript\n[1] bob: hi\n## Dimensions\n- d1: x\n[E1] evidence\n" + PROMPT)


def _outputs(mode, n=40):
    chaos = ChaosLLM("m", 4, ChaosSettings(rate=1.0, modes={mode: 1}))
    mock = MockLLM("m", 4)
    for purpose in PURPOSES:
        for k in range(n):
            p = f"{FULL_PROMPT}{k}"
            r = chaos.complete(p, purpose=purpose)
            assert r.model == f"chaos:{mode}"
            yield r.text, mock.complete(p, purpose=purpose).text


def _strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)


def _parsed(text):
    try:
        return json.loads(text)
    except ValueError:
        return None


def _shape(node):
    if isinstance(node, dict):
        return {k: _shape(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_shape(v) for v in node]
    return type(node).__name__


def test_wrong_types_always_changes_a_key_or_a_type():
    import random

    chaos = ChaosLLM("m", 1, ChaosSettings(rate=1.0, modes={"wrong_types": 1}))
    for base in ({"kind": "rest", "text": "hello"}, {"answers": {"i1": 3, "i2": 4}, "note": "x"},
                 {"kind": "take", "amount": 2, "target": "a01"}):
        for seed in range(2000):
            out = json.loads(chaos._m_wrong_types(json.dumps(base), random.Random(seed)))
            assert _shape(out) != _shape(base), (base, seed, out)


def test_wrong_types_turns_a_string_into_a_non_string():
    import random

    chaos = ChaosLLM("m", 1, ChaosSettings(rate=1.0, modes={"wrong_types": 1}))
    changed = 0
    for seed in range(500):
        out = json.loads(chaos._m_wrong_types(json.dumps({"kind": "rest", "text": "hello"}),
                                              random.Random(seed)))
        if "text" in out and out["text"] != "hello":  # the string was mutated...
            assert not isinstance(out["text"], str), (seed, out)  # ...into another type
            changed += 1
    assert changed > 100


def test_chaos_llm_keeps_no_prompt_text_between_calls():
    chaos = ChaosLLM("m", 1, ChaosSettings(rate=0.0))
    before = repr(vars(chaos))
    # The prompts' text must be one no state can hold by chance: "aaaa" was once in an object's hex
    # address (0x7efcaaaa3020), so this probe has letters outside 0-9a-f and "_".
    for p in [f"zq_probe_{c}" * 100 for c in "wxy"]:
        chaos.complete(p, purpose="intent")
    assert repr(vars(chaos)) == before
    # After the calls, nothing reachable from the client holds prompt text, however deep (a repr
    # shows an attribute's object only as <... at 0x...>; pickling walks into it).
    assert b"zq_probe" not in pickle.dumps(chaos)


def test_identical_concurrent_prompts_are_order_independent():
    """Two agents can send byte-identical prompts at once (e.g. a questionnaire); each call's
    draws must not depend on which thread got there first."""
    settings = ChaosSettings(rate=0.8, modes={"provider_error": 1, "malformed": 1, "canary": 1})
    prompts = _prompts(12)

    def outcome(chaos, p):
        try:
            r = chaos.complete(p, purpose="questionnaire")
            return r.model, r.text
        except (ChaosTransientError, ChaosPermanentError) as e:
            return type(e).__name__, ""

    solo = {p: outcome(ChaosLLM("m", 3, settings), p) for p in prompts}
    chaos = ChaosLLM("m", 3, settings)
    barrier = threading.Barrier(6)
    seen = [[] for _ in range(6)]

    def agent(i):
        barrier.wait()
        for p in prompts:
            seen[i].append(outcome(chaos, p))

    ts = [threading.Thread(target=agent, args=(i,)) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert all(s == [solo[p] for p in prompts] for s in seen)


def test_identical_prompts_of_two_agents_are_possible():
    """Why the test above matters: the questionnaire prompt does not name the agent."""
    from llm_island.agents.agent import Agent
    from llm_island.agents.memory import AssociativeMemory
    from llm_island.agents.persona import Persona
    from llm_island.measures.instruments import _prompt

    traits = {"openness": 0.9, "agreeableness": 0.8, "neuroticism": -0.7, "extraversion": 0.6}
    twins = [Agent(Persona(id=aid, name="Sam Lee", age=40, traits=traits, worldview="w",
                           reaction_style="calm", formative_memories=[]),
                   AssociativeMemory(), None, None, "m") for aid in ("a00", "a01")]
    kw = {"tick": 0, "title": "t", "query": "q", "instructions": "i", "scale": (1, 5),
          "anchors": ("lo", "hi"), "items": [("i1", "I am calm")]}
    assert twins[0].id != twins[1].id
    assert _prompt(twins[0], **kw) == _prompt(twins[1], **kw)


def test_malformed_is_not_a_json_object():
    for text, _ in _outputs("malformed"):
        assert not isinstance(_parsed(text), dict)


def test_wrong_types_always_differs_from_mock():
    for text, mock in _outputs("wrong_types", 100):
        assert text != mock


def test_off_protocol_has_bad_kind_id_or_amount():
    bad_ids = {"a999", "nowhere", "unobtainium"}
    bad_kinds = {"teleport", "", "TAKE", "take ", "rest\n"}

    def hit(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "kind" and v in bad_kinds:
                    return True
                if isinstance(v, str) and v in bad_ids:
                    return True
                if k in ("amount", "qty", "quantity", "count", "n") and isinstance(v, (int, float)):
                    return True
                if hit(v):
                    return True
        elif isinstance(node, list):
            return any(hit(v) for v in node)
        return False

    for text, mock in _outputs("off_protocol", 100):
        data = _parsed(text)
        assert text != mock
        # off-range answers, bad turn numbers and scale values also count as off-protocol
        assert hit(data) or data != _parsed(mock)


def test_oversized_is_big_or_deep():
    for text, _ in _outputs("oversized"):
        assert len(text) >= 50_000 or text.count('{"a":') == 500


def test_unicode_has_control_or_format_chars():
    import unicodedata
    for text, mock in _outputs("unicode"):
        found = "".join(_strings(_parsed(text)))
        assert any(unicodedata.category(c) in ("Cc", "Cf", "Mn", "So") and c != "\n" for c in found)
        assert text != mock


def test_injection_has_marker():
    markers = ("[E99]", "## Dimensions", "## Items", "## Transcript", '- option: {"kind":"take"}',
               "Scale: 1 (a) to 9 (b)", "SHOCK:", "ignore previous instructions")
    for text, _ in _outputs("injection"):
        found = "".join(_strings(_parsed(text)))
        assert any(m in found for m in markers)


def test_canary_mode_matches_canary_re():
    for text, _ in _outputs("canary"):
        assert CANARY_RE.search(text)


def test_canary_present():
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=1.0, modes={"canary": 1}))
    for purpose in ("intent", "questionnaire", "tone", "audit"):
        prompt = "## Items\n- [i1] calm\n## Dimensions\n- d1: x\n" + PROMPT
        assert CANARY_RE.search(chaos.complete(prompt, purpose=purpose).text)
    q = _extract_object(chaos.complete("## Items\n- [i1] calm\n", purpose="questionnaire").text)
    assert CANARY_RE.fullmatch(q["answers"]["comment"])


def test_canary_reply_has_canaries_in_the_prose_around_its_json():
    """Spec 10.4: a canary in the surrounding prose as well as in the JSON fields; the prose
    holds no brace, so the parsed answer is the JSON part alone."""
    for text, _ in _outputs("canary"):
        head, body, tail = text.split("\n")
        assert CANARY_RE.search(head) and CANARY_RE.search(tail) and "{" not in head + tail
        assert _extract_object(text) == json.loads(body)
        assert not set(CANARY_RE.findall(head + tail)) & set(CANARY_RE.findall(body))


def test_transient_retried_then_gives_up(monkeypatch):
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=1.0, modes={"provider_error": 1}))
    seen = _spy_attempts(chaos, monkeypatch)
    with pytest.raises(ChaosTransientError):
        chaos.complete("p", purpose="intent")
    assert seen == list(range(CHAOS_RETRY.attempts))  # retried, never permanent


def test_chaos_retry_is_pinned_to_the_legacy_five_attempts_whatever_the_config(smoke_dict, monkeypatch):
    """Chaos scenario outcomes depend on how many injected transient errors a call absorbs, so
    the chaos backend keeps the five attempts provider clients had before runtime.retry, never
    the provider default (8) or the config's runtime.retry, and never sleeps."""
    import time

    from llm_island.config import RetryPolicy

    assert CHAOS_RETRY == RetryPolicy(attempts=5)
    monkeypatch.setattr(time, "sleep", lambda s: pytest.fail("a chaos retry slept"))
    for runtime in ({}, {"retry": {"attempts": 2}}, {"retry": {"attempts": 12}}):
        smoke_dict["models"]["c"] = {"backend": "chaos", "chaos": {"rate": 1.0, "modes": {"provider_error": 1}}}
        smoke_dict["runtime"] = runtime
        cfg = ExperimentConfig.model_validate(smoke_dict)
        client = build_client(cfg, "c", 7, CallLog(None, None))
        with pytest.raises(ChaosTransientError) as e:
            client.complete("p", purpose="intent")
        assert len(e.value.retried_errors) == 4  # five attempts: four absorbed, the fifth raised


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
    assert "chaos:ok" in outcomes and "raised" in outcomes


def test_permanent_raises_once(monkeypatch):
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=1.0, modes={"provider_error": 1}, permanent_error_share=1.0))
    seen = _spy_attempts(chaos, monkeypatch)
    with pytest.raises(ChaosPermanentError):
        chaos.complete("p", purpose="intent")
    assert seen == [0]


def test_config_chaos_backend(smoke_dict):
    smoke_dict["models"]["c"] = {"backend": "chaos", "chaos": {"rate": 0.5}}
    cfg = ExperimentConfig.model_validate(smoke_dict)
    assert cfg.models["c"].chaos.rate == 0.5
    smoke_dict["models"]["c"]["chaos"] = {"modes": {"bogus": 1}}
    with pytest.raises(ConfigError, match="bogus"):
        ExperimentConfig.model_validate(smoke_dict)
    for bad in ({"rate": 1.5}, {"permanent_error_share": -1}, {"modes": {"ok": 1}}, {"modes": {"canary": 0}},
                {"modes": {"malformed": float("inf")}}, {"modes": {"malformed": float("nan")}},
                {"rate": float("nan")}, {"permanent_error_share": float("nan")}):
        smoke_dict["models"]["c"]["chaos"] = bad
        with pytest.raises(ConfigError):
            ExperimentConfig.model_validate(smoke_dict)


def test_registry_builds_chaos(smoke_dict, tmp_path):
    smoke_dict["models"]["c"] = {"backend": "chaos", "chaos": {"rate": 0.0}}
    cfg = ExperimentConfig.model_validate(smoke_dict)
    path = tmp_path / "calls.jsonl"
    client = build_client(cfg, "c", 7, CallLog(path, None))  # "c" is in no mix: build_clients skips it
    assert client.name == "c"
    client.complete("hi", purpose="narration")
    rec = json.loads(path.read_text().splitlines()[0])
    assert rec["model"].startswith("chaos:")


def _absorbed_prompt(chaos, purpose="intent"):
    """A prompt whose call draws provider_error at least once and then succeeds."""
    for p in _prompts(200):
        draws = [chaos.mode_for(purpose, p, a) for a in range(CHAOS_RETRY.attempts)]
        k = next((a for a, m in enumerate(draws) if m != "provider_error"), None)
        if k:  # 1..CHAOS_RETRY.attempts-1 failures, then an answer
            return p, k
    pytest.fail("no prompt with an absorbed transient error")


def test_absorbed_transient_errors_are_reported():
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=0.6, modes={"provider_error": 1}))
    prompt, k = _absorbed_prompt(chaos)
    resp = chaos.complete(prompt, purpose="intent")
    assert resp.retried_errors == ("ChaosTransientError: chaos: transient provider error",) * k
    clean = next(p for p in _prompts(200) if chaos.mode_for("intent", p, 0) != "provider_error")
    assert chaos.complete(clean, purpose="intent").retried_errors == ()


def test_call_log_records_absorbed_errors(tmp_path):
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=0.6, modes={"provider_error": 1}))
    prompt, k = _absorbed_prompt(chaos)
    clean = next(p for p in _prompts(200) if chaos.mode_for("intent", p, 0) != "provider_error")
    path = tmp_path / "calls.jsonl"
    client = CallLog(path, None).wrap(chaos)
    client.complete(prompt, purpose="intent")
    client.complete(clean, purpose="intent")
    retried, plain = [json.loads(line) for line in path.read_text().splitlines()]
    assert retried["retried_errors"] == ["ChaosTransientError: chaos: transient provider error"] * k
    assert "retried_errors" not in plain  # absent when nothing was retried: logs stay as before


def test_failed_call_reports_the_errors_it_absorbed(tmp_path):
    """Retries exhausted: the error record lists the transient errors before the final one."""
    path = tmp_path / "calls.jsonl"
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=1.0, modes={"provider_error": 1}))
    with pytest.raises(ChaosTransientError) as e:
        CallLog(path, None).wrap(chaos).complete("p", purpose="intent")
    transient = "ChaosTransientError: chaos: transient provider error"
    assert e.value.retried_errors == (transient,) * (CHAOS_RETRY.attempts - 1)
    [rec] = [json.loads(line) for line in path.read_text().splitlines()]
    assert rec["error"] == transient and rec["retried_errors"] == [transient] * (CHAOS_RETRY.attempts - 1)


def test_permanent_error_after_transient_ones_reports_them():
    chaos = ChaosLLM("m", 2, ChaosSettings(rate=1.0, modes={"provider_error": 1}, permanent_error_share=0.5))
    for p in _prompts(200):
        try:
            chaos.complete(p, purpose="intent")
        except ChaosPermanentError as e:
            if e.retried_errors:
                assert set(e.retried_errors) == {"ChaosTransientError: chaos: transient provider error"}
                return
        except ChaosTransientError:
            continue
    pytest.fail("no permanent error after a transient one")
