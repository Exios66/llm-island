import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import llm_island
from llm_island.agents.memory import AssociativeMemory
from llm_island.agents.persona import (
    TRAIT_AXES,
    Persona,
    PersonaFallbacks,
    generate_personas,
    load_or_generate_personas,
    sample_traits,
)
from llm_island.config import ConfigError, PopulationConfig
from llm_island.llm.base import LLMResponse
from llm_island.llm.mock import MockLLM


def pop(size=6, **kw):
    return PopulationConfig(size=size, mix=[{"model": "m", "fraction": 1.0, "logic": "minimal"}], **kw)


class CountingClient:
    name = "count"

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def complete(self, prompt, **kw):
        self.calls += 1
        return self.inner.complete(prompt, **kw)


class GarbageClient:
    name = "bad"

    def complete(self, prompt, **kw):
        return LLMResponse(text="not json", model="bad", input_tokens=1, output_tokens=1, latency_s=0.0)


def test_sample_traits_shape_range_and_seeded(recwarn):
    a = sample_traits(10, 3)
    assert a.shape == (10, 10)
    assert a.min() >= -1 and a.max() <= 1
    assert np.array_equal(a, sample_traits(10, 3))
    assert not np.array_equal(a, sample_traits(10, 4))
    assert len(recwarn) == 0  # non-power-of-two size must not leak scipy warning


def test_the_viewer_and_the_runners_import_without_scipy():
    """scipy (scipy.stats alone is about 0.5 s) is imported only when traits are sampled, so the
    CLI, the viewer and a run whose persona cache is warm do not pay for it."""
    src = str(Path(llm_island.__file__).resolve().parent.parent)  # the package under test
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")]))}
    code = (
        "import sys, llm_island, llm_island.cli, llm_island.viz.build, llm_island.sim.runner,"
        " llm_island.chaos.runner;"
        "print(llm_island.__file__);"
        "print(sorted(m for m in sys.modules if m == 'scipy' or m.startswith('scipy.')))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert out.returncode == 0, out.stderr
    where, loaded = out.stdout.splitlines()[-2:]  # the last two lines are ours
    assert Path(where).resolve() == Path(llm_island.__file__).resolve()
    assert loaded == "[]"


def test_generate_personas_with_mock():
    ps = generate_personas(pop(6), MockLLM("m", 1), np.random.default_rng(0))
    assert [p.id for p in ps] == [f"a0{i}" for i in range(6)]
    assert len({p.name for p in ps}) == 6
    assert all(p.worldview and 18 <= p.age <= 80 for p in ps)
    assert all(3 <= len(p.formative_memories) <= 5 for p in ps)
    assert set(ps[0].traits) == set(TRAIT_AXES)
    assert Persona.from_dict(ps[0].to_dict()) == ps[0]


def test_generated_names_do_not_depend_on_earlier_generations():
    """The name pool is read once per process and shuffled per call: each call shuffles its own
    copy, so the same rng gives the same names whatever ran before."""
    first = [p.name for p in generate_personas(pop(6), MockLLM("m", 1), np.random.default_rng(0))]
    generate_personas(pop(6), MockLLM("m", 1), np.random.default_rng(5))
    again = [p.name for p in generate_personas(pop(6), MockLLM("m", 1), np.random.default_rng(0))]
    assert again == first


def test_explicit_persona_fills_first_slot():
    p = pop(3, personas=[{"name": "Mara Voss", "traits": {"agreeableness": -0.9}, "hometown": "X"}])
    ps = generate_personas(p, MockLLM("m", 1), np.random.default_rng(0))
    assert ps[0].id == "a00" and ps[0].name == "Mara Voss"
    assert ps[0].traits["agreeableness"] == -0.9
    assert ps[0].extra == {"hometown": "X"}
    assert all(q.name != "Mara Voss" for q in ps[1:])


def test_explicit_worldview_and_memories_skip_calls():
    p = pop(1, personas=[{"worldview": "w", "formative_memories": ["m1"]}])
    c = CountingClient(MockLLM("m", 1))
    ps = generate_personas(p, c, np.random.default_rng(0))
    assert c.calls == 0 and ps[0].worldview == "w" and ps[0].formative_memories == ["m1"]


def test_llm_failure_falls_back():
    ps = generate_personas(pop(2), GarbageClient(), np.random.default_rng(0))
    assert ps[0].worldview.startswith("Tends to be")
    assert ps[0].reaction_style == "" and ps[0].occupation == ""
    assert ps[0].formative_memories == []


def test_names_exhausted_get_suffix():
    ps = generate_personas(pop(200), MockLLM("m", 1), np.random.default_rng(0))
    assert len({p.name for p in ps}) == 200
    assert any(p.name.endswith(" II") for p in ps)


def test_persona_cache_reused(tmp_path):
    path = tmp_path / "sub" / "personas.json"
    p = pop(4, persona_seed=5)
    c = CountingClient(MockLLM("m", 1))
    first = load_or_generate_personas(p, c, np.random.default_rng(0), path)
    n = c.calls
    assert n > 0
    second = load_or_generate_personas(p, c, np.random.default_rng(0), path)
    assert c.calls == n and second == first
    blob = json.loads(path.read_text())
    assert blob["size"] == 4 and blob["persona_seed"] == 5
    # mismatch regenerates and overwrites
    third = load_or_generate_personas(pop(4, persona_seed=6), c, np.random.default_rng(0), path)
    assert c.calls > n and json.loads(path.read_text())["persona_seed"] == 6
    assert third[0].traits != first[0].traits


def test_persona_cache_keyed_on_planted_personas_and_model(tmp_path):
    path = tmp_path / "personas.json"
    c = CountingClient(MockLLM("m", 1))
    p = pop(3, persona_seed=5)
    load_or_generate_personas(p, c, np.random.default_rng(0), path, generator_model="ins/x")
    n = c.calls
    load_or_generate_personas(p, c, np.random.default_rng(0), path, generator_model="ins/x")
    assert c.calls == n
    blob = json.loads(path.read_text())
    assert len(blob["personas_sha256"]) == 64 and blob["generator_model"] == "ins/x"
    # another generating model regenerates
    load_or_generate_personas(p, c, np.random.default_rng(0), path, generator_model="ins/y")
    assert c.calls > n
    n = c.calls
    # an edited planted persona regenerates, and the edit shows
    edited = p.model_copy(update={"personas": [{"name": "Mara Voss"}]})
    got = load_or_generate_personas(edited, c, np.random.default_rng(0), path,
                                    generator_model="ins/y")  # fmt: skip
    assert c.calls > n and got[0].name == "Mara Voss"


def test_memory_retrieve_prefers_relevant_and_recent():
    m = AssociativeMemory()
    old_rel = m.add(0, "The bakery ran out of flour", 0.5)
    new_irr = m.add(9, "Someone walked past the fountain", 0.5)
    new_rel = m.add(9, "Flour shortage at the bakery again", 0.5)
    got = m.retrieve("bakery flour", 3, 10)
    assert got[0] is new_rel
    assert got.index(new_rel) < got.index(new_irr) and got.index(old_rel) < got.index(new_irr)
    assert len(m) == 3 and m.recent(1) == [new_rel] and len(m.all()) == 3


def test_memory_importance_clamp_ties_and_empty_query():
    m = AssociativeMemory()
    assert m.add(1, "x", importance=5).importance == 1.0
    assert m.add(1, "y", importance=-2).importance == 0.0
    m = AssociativeMemory()
    a = m.add(2, "same words", 0.5)
    b = m.add(2, "same words", 0.5)
    assert m.retrieve("", 2, 2) == [b, a]  # tie -> later insertion first
    assert m.retrieve("same", 1, 2) == [b]


def test_unknown_explicit_traits_kept_apart():
    # Non-finite overrides are ConfigErrors now (see test_trait_override_outside_range_is_config_error).
    p = pop(1, personas=[{"traits": {"agreeableness": 0.5, "charisma": 0.9}}])
    ps = generate_personas(p, MockLLM("m", 1), np.random.default_rng(0))
    assert set(ps[0].traits) == set(TRAIT_AXES)
    assert ps[0].traits["agreeableness"] == 0.5
    assert ps[0].traits["openness"] == sample_traits(1, 0)[0, 0]
    assert ps[0].extra["traits_unknown"] == {"charisma": 0.9}


# --- review fixes ------------------------------------------------------------------------


def _short(v):
    return str(v)[:12]


@pytest.mark.parametrize("value", [5.0, -1.5, 1.0001, float("inf"), float("-inf"), float("nan"),
                                   10**400, -(10**400)], ids=_short)
def test_trait_override_outside_range_is_config_error(value):
    # model_copy skips validation, so generate_personas' own check is what raises
    p = pop(1).model_copy(update={"personas": [{"traits": {"openness": value}}]})
    with pytest.raises(ConfigError, match=r"population\.personas\[0\]\.traits\.openness"):
        generate_personas(p, MockLLM("m", 1), np.random.default_rng(0))


def test_trait_override_outside_range_rejected_by_config(smoke_dict):
    from llm_island.config import ExperimentConfig

    smoke_dict["population"]["personas"] = [{}, {"traits": {"neuroticism": -3}}]
    with pytest.raises(ConfigError, match=r"population\.personas\[1\]\.traits\.neuroticism"):
        ExperimentConfig.model_validate(smoke_dict)


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 10**400], ids=_short)
def test_non_finite_or_huge_trait_rejected_by_config(smoke_dict, value):
    from llm_island.config import ExperimentConfig

    smoke_dict["population"]["personas"] = [{"traits": {"openness": value}}]
    with pytest.raises(ConfigError, match=r"population\.personas\[0\]\.traits\.openness"):
        ExperimentConfig.model_validate(smoke_dict)


def test_trait_override_in_range_used_unclamped():
    p = pop(1, personas=[{"traits": {"openness": 1.0, "neuroticism": -0.98765}}])
    ps = generate_personas(p, MockLLM("m", 1), np.random.default_rng(0))
    assert ps[0].traits["openness"] == 1.0 and ps[0].traits["neuroticism"] == -0.98765


class ScriptedMemories:
    """Replies to persona_memories with the next scripted memory count; worldview from the mock."""

    name = "scripted"

    def __init__(self, counts):
        self.counts = list(counts)
        self.inner = MockLLM("m", 1)
        self.memory_calls = 0

    def complete(self, prompt, *, purpose, **kw):
        if purpose != "persona_memories":
            return self.inner.complete(prompt, purpose=purpose, **kw)
        n = self.counts[min(self.memory_calls, len(self.counts) - 1)]
        self.memory_calls += 1
        text = json.dumps({"memories": [f"memory {i}" for i in range(n)]})
        return LLMResponse(text=text, model="s", input_tokens=1, output_tokens=1, latency_s=0.0)


def test_too_few_memories_are_retried():
    c = ScriptedMemories([2, 3])
    ps = generate_personas(pop(1), c, np.random.default_rng(0))
    assert c.memory_calls == 2
    assert ps[0].formative_memories == ["memory 0", "memory 1", "memory 2"]


def test_best_short_memory_reply_kept_after_retries():
    c = ScriptedMemories([1, 2, 0])
    ps = generate_personas(pop(1), c, np.random.default_rng(0))
    assert c.memory_calls == 3
    assert ps[0].formative_memories == ["memory 0", "memory 1"]


def test_memories_prompt_example_shows_three_entries():
    from llm_island.prompts import render

    text = render("persona_memories", name="A", age=30, occupation="x", worldview="w", trait_lines="")
    example = json.loads(text[text.rindex("{"):])
    assert len(example["memories"]) >= 3


def test_cache_key_changes_with_generator_sampling_settings(smoke_dict):
    from llm_island.config import ExperimentConfig
    from llm_island.sim.runner import persona_generator

    base = ExperimentConfig.model_validate(smoke_dict)
    keys = {persona_generator(base)}
    changes = ({"temperature": 0.0}, {"base_url": "http://x/v1"}, {"backend": "chaos"},
               {"max_tokens": 50}, {"backend": "chaos", "chaos": {"rate": 0.5}},
               {"backend": "chaos", "chaos": {"rate": 0.9}},
               {"backend": "chaos", "chaos": {"rate": 0.5, "modes": {"malformed": 1}}})
    for change in changes:
        d = json.loads(json.dumps(smoke_dict))
        d["models"]["mock"].update(change)
        keys.add(persona_generator(ExperimentConfig.model_validate(d)))
    assert len(keys) == 1 + len(changes)


def test_cache_key_of_an_anthropic_profile_leaves_out_the_temperature_it_never_sends(smoke_dict):
    """The anthropic backend sends no temperature, so it changes nothing persona generation
    writes; base_url, which it now uses, still changes the key."""
    from llm_island.config import ExperimentConfig
    from llm_island.sim.runner import persona_generator

    def key(**change):
        d = json.loads(json.dumps(smoke_dict))
        d["models"]["mock"] = {"backend": "anthropic", "model": "m", **change}
        return persona_generator(ExperimentConfig.model_validate(d))

    assert key() == key(temperature=0.2) == key(temperature=1.0)
    assert "temperature" not in json.loads(key())
    assert key(base_url="http://gw.local") != key() and key(max_tokens=50) != key()


@pytest.mark.parametrize("profile, expected", [
    ({"backend": "mock"},
     ('{"backend":"mock","base_url":null,"chaos":null,"max_tokens":600,"model":"mock","profile":"mock",'
      '"temperature":0.8}')),
    ({"backend": "openai_compatible", "base_url": "http://x/v1", "model": "g", "temperature": 0.2},
     ('{"backend":"openai_compatible","base_url":"http://x/v1","chaos":null,"max_tokens":600,"model":"g",'
      '"profile":"mock","temperature":0.2}')),
    ({"backend": "chaos", "temperature": 0.3, "chaos": {"rate": 0.5}},
     ('{"backend":"chaos","base_url":null,"chaos":{"modes":{},"permanent_error_share":0.0,"rate":0.5},'
      '"max_tokens":600,"model":"mock","profile":"mock","temperature":0.3}')),
], ids=["mock", "openai_compatible", "chaos"])
def test_cache_key_is_unchanged_for_the_other_backends(smoke_dict, profile, expected):
    """The key as staging e5d48fc wrote it, so no mock, chaos or openai_compatible cache regenerates."""
    from llm_island.config import ExperimentConfig
    from llm_island.sim.runner import persona_generator

    smoke_dict["models"]["mock"] = profile
    assert persona_generator(ExperimentConfig.model_validate(smoke_dict)) == expected


def test_cache_key_uses_the_chaos_settings_in_effect(smoke_dict):
    from llm_island.config import ExperimentConfig
    from llm_island.sim.runner import persona_generator

    def key(profile):
        d = json.loads(json.dumps(smoke_dict))
        d["models"]["mock"] = profile
        return persona_generator(ExperimentConfig.model_validate(d))

    # A non-chaos backend ignores a chaos block, so it does not change the key.
    assert key({"backend": "mock", "chaos": {"rate": 0.5}}) == key({"backend": "mock"})
    # A chaos backend without a block runs the defaults, as if they were written out.
    assert key({"backend": "chaos"}) == key({"backend": "chaos", "chaos": {}})
    assert key({"backend": "chaos"}) == key({"backend": "chaos", "chaos": {"rate": 0.3}})


@pytest.mark.parametrize("field, value", [("api_key_env", "SOME_KEY"), ("structured_max_tokens", 99)])
def test_cache_key_ignores_settings_persona_generation_does_not_use(smoke_dict, field, value):
    from llm_island.config import ExperimentConfig
    from llm_island.sim.runner import persona_generator

    base = persona_generator(ExperimentConfig.model_validate(smoke_dict))
    smoke_dict["models"]["mock"][field] = value
    assert persona_generator(ExperimentConfig.model_validate(smoke_dict)) == base


def test_max_tokens_change_regenerates_cached_personas(smoke_dict, tmp_path):
    from llm_island.config import ExperimentConfig
    from llm_island.sim.runner import persona_generator

    path = tmp_path / "personas.json"
    c = CountingClient(MockLLM("m", 1))
    a = ExperimentConfig.model_validate(smoke_dict)
    load_or_generate_personas(a.population, c, np.random.default_rng(0), path,
                              generator_model=persona_generator(a))  # fmt: skip
    n = c.calls
    smoke_dict["models"]["mock"]["max_tokens"] = 40
    b = ExperimentConfig.model_validate(smoke_dict)
    load_or_generate_personas(b.population, c, np.random.default_rng(0), path,
                              generator_model=persona_generator(b))  # fmt: skip
    assert c.calls > n


def test_temperature_change_regenerates_cached_personas(smoke_dict, tmp_path):
    from llm_island.config import ExperimentConfig
    from llm_island.sim.runner import persona_generator

    path = tmp_path / "personas.json"
    c = CountingClient(MockLLM("m", 1))
    a = ExperimentConfig.model_validate(smoke_dict)
    load_or_generate_personas(a.population, c, np.random.default_rng(0), path,
                              generator_model=persona_generator(a))  # fmt: skip
    n = c.calls
    smoke_dict["models"]["mock"]["temperature"] = 0.0
    b = ExperimentConfig.model_validate(smoke_dict)
    load_or_generate_personas(b.population, c, np.random.default_rng(0), path,
                              generator_model=persona_generator(b))  # fmt: skip
    assert c.calls > n


class SlowDistinctClient:
    """Every call returns new text, slowly, so concurrent cold starts overlap."""

    name = "distinct"

    def __init__(self):
        self.calls = 0
        self.lock = threading.Lock()

    def complete(self, prompt, *, purpose, **kw):
        with self.lock:
            self.calls += 1
            n = self.calls
        time.sleep(0.01)
        if purpose == "persona_worldview":
            text = json.dumps({"worldview": f"view {n}"})
        else:
            text = json.dumps({"memories": [f"m{n}a", f"m{n}b", f"m{n}c"]})
        return LLMResponse(text=text, model="d", input_tokens=1, output_tokens=1, latency_s=0.0)


def _cold_start_twice(tmp_path):
    path = tmp_path / "personas.json"
    client = SlowDistinctClient()
    results = [None, None]

    def work(i):
        results[i] = load_or_generate_personas(pop(2), client, np.random.default_rng(0), path)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results[0] == results[1]
    assert client.calls == 4  # one generation: 2 personas x (worldview + memories)
    assert json.loads(path.read_text())["personas"] == [p.to_dict() for p in results[0]]
    assert not list(tmp_path.glob("*.tmp"))


def test_concurrent_cold_starts_generate_once_and_agree(tmp_path):
    _cold_start_twice(tmp_path)


def test_concurrent_cold_starts_agree_without_fcntl_or_msvcrt(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "fcntl", None)  # `import fcntl` raises ImportError
    monkeypatch.setitem(sys.modules, "msvcrt", None)
    _cold_start_twice(tmp_path)


def test_cold_start_locks_the_file_with_msvcrt_without_fcntl(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    calls = []
    fake = SimpleNamespace(LK_UNLCK=0, LK_LOCK=1, LK_NBLCK=2,
                           locking=lambda fd, mode, n: calls.append((mode, n)))
    monkeypatch.setitem(sys.modules, "fcntl", None)
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    _cold_start_twice(tmp_path)
    assert calls == [(2, 1), (0, 1), (2, 1), (0, 1)]  # each cold start: lock, then unlock


def _fake_msvcrt(errors):
    """A msvcrt whose non-blocking lock raises the given OSErrors first, then succeeds."""
    from types import SimpleNamespace

    calls = []

    def locking(fd, mode, n):
        calls.append(mode)
        if mode == 2 and errors:
            raise errors.pop(0)

    return SimpleNamespace(LK_UNLCK=0, LK_LOCK=1, LK_NBLCK=2, locking=locking), calls


def test_msvcrt_lock_retries_while_another_process_holds_it(tmp_path, monkeypatch):
    import errno
    import sys

    fake, calls = _fake_msvcrt([OSError(errno.EACCES, "locked"), OSError(errno.EDEADLK, "locked")])
    monkeypatch.setitem(sys.modules, "fcntl", None)
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    got = load_or_generate_personas(pop(2), MockLLM("m", 1), np.random.default_rng(0),
                                    tmp_path / "personas.json")  # fmt: skip
    assert len(got) == 2 and calls == [2, 2, 2, 0]  # two contended tries, the lock, the unlock


def test_msvcrt_lock_raises_errors_other_than_contention(tmp_path, monkeypatch):
    import errno
    import sys

    fake, calls = _fake_msvcrt([OSError(errno.EINVAL, "byte-range locks not supported")])
    monkeypatch.setitem(sys.modules, "fcntl", None)
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    with pytest.raises(OSError, match="not supported"):
        load_or_generate_personas(pop(2), NoCalls(), np.random.default_rng(0), tmp_path / "personas.json")
    assert calls == [2]  # no retry, no unlock of a lock never taken


class NoCalls:
    name = "nocalls"

    def complete(self, *a, **k):
        raise AssertionError("a warm cache must not call the LLM")


def _warm_cache(tmp_path):
    d = tmp_path / "cache"
    path = d / "personas.json"
    first = load_or_generate_personas(pop(2), MockLLM("m", 1), np.random.default_rng(0), path)
    for lock in d.glob("*.lock"):
        lock.unlink()
    return d, path, first


def test_warm_cache_loads_without_taking_the_lock(tmp_path, monkeypatch):
    from llm_island.agents import persona

    d, path, first = _warm_cache(tmp_path)

    def no_lock(p):
        raise PermissionError(f"read-only: {p}")

    monkeypatch.setattr(persona, "_locked", no_lock)
    again = load_or_generate_personas(pop(2), NoCalls(), np.random.default_rng(0), path)
    assert again == first
    assert not list(d.glob("*.lock"))


@pytest.mark.parametrize(
    "field, raw",
    [("trait", "1" + "0" * 400), ("age", "1e400"), ("trait", "Infinity"), ("trait", "NaN")],
    ids=["trait_too_large_for_float", "age_overflows_to_inf", "trait_infinity", "trait_nan"],
)
def test_cache_with_out_of_range_number_is_regenerated(tmp_path, field, raw):
    _, path, first = _warm_cache(tmp_path)
    blob = json.loads(path.read_text())
    if field == "age":
        blob["personas"][0]["age"] = "__RAW__"
    else:
        blob["personas"][0]["traits"][TRAIT_AXES[0]] = "__RAW__"
    path.write_text(json.dumps(blob).replace('"__RAW__"', raw))  # the key still matches
    client = CountingClient(MockLLM("m", 1))
    again = load_or_generate_personas(pop(2), client, np.random.default_rng(0), path)
    assert client.calls > 0  # an unreadable cache regenerates instead of aborting the run
    assert again == first
    assert load_or_generate_personas(pop(2), NoCalls(), np.random.default_rng(0), path) == first


def test_warm_cache_loads_from_a_read_only_directory(tmp_path):
    import os
    import stat

    # Windows has no os.geteuid, and chmod there does not stop writes to a directory.
    if not hasattr(os, "geteuid"):
        pytest.skip("needs POSIX directory permissions")
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    d, path, first = _warm_cache(tmp_path)
    d.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        again = load_or_generate_personas(pop(2), NoCalls(), np.random.default_rng(0), path)
    finally:
        d.chmod(stat.S_IRWXU)
    assert again == first


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("umask", [0o022, 0o027])
def test_persona_cache_gets_the_umask_default_mode(tmp_path, umask):
    import stat

    path = tmp_path / "personas.json"
    old = os.umask(umask)
    try:
        load_or_generate_personas(pop(2), MockLLM("m", 1), np.random.default_rng(0), path)
    finally:
        os.umask(old)
    assert stat.S_IMODE(path.stat().st_mode) == 0o666 & ~umask


def test_memory_add_stores_non_text_as_text():
    # Defensive: a non-text observation (e.g. from a config value) is stored as text, not a crash.
    from llm_island.agents.memory import AssociativeMemory

    m = AssociativeMemory()
    e = m.add(1, 2.5)
    assert e.text == "2.5" and m.retrieve("2.5", k=1, now_tick=1)[0].text == "2.5"


# --- fallbacks are counted and never cached ---------------------------------------------------


class MemoriesFail:
    """Worldviews from the mock; every memories reply unusable."""

    name = "nomem"

    def __init__(self):
        self.inner = MockLLM("m", 1)

    def complete(self, prompt, *, purpose, **kw):
        if purpose == "persona_memories":
            return LLMResponse(text="", model="n", input_tokens=1, output_tokens=1, latency_s=0.0)
        return self.inner.complete(prompt, purpose=purpose, **kw)


def test_generate_counts_fallback_worldviews_and_short_memory_lists():
    got = PersonaFallbacks()
    generate_personas(pop(3), GarbageClient(), np.random.default_rng(0), got)
    assert (got.size, got.worldviews, got.memories, got.degraded) == (3, 3, 3, True)
    got = PersonaFallbacks()
    generate_personas(pop(3), MemoriesFail(), np.random.default_rng(0), got)
    assert (got.size, got.worldviews, got.memories, got.degraded) == (3, 0, 3, True)
    got = PersonaFallbacks()
    generate_personas(pop(3), ScriptedMemories([1, 2, 0]), np.random.default_rng(0), got)
    assert (got.worldviews, got.memories) == (0, 3)  # the longest reply is kept, still short


def test_planted_worldview_and_memories_are_not_counted():
    """Only generated fields count: a planted worldview or memory list (even a short one) never does."""
    p = pop(3, personas=[{"worldview": "w", "formative_memories": ["m1"]}, {"worldview": "w2"}])
    got = PersonaFallbacks()
    ps = generate_personas(p, GarbageClient(), np.random.default_rng(0), got)
    assert ps[0].worldview == "w" and ps[0].formative_memories == ["m1"] and ps[1].worldview == "w2"
    assert (got.size, got.worldviews, got.memories) == (3, 1, 2)


def test_clean_generation_counts_nothing_and_is_cached_as_before(tmp_path):
    from llm_island.agents.persona import cache_key

    path = tmp_path / "personas.json"
    got = PersonaFallbacks()
    ps = load_or_generate_personas(pop(3), MockLLM("m", 1), np.random.default_rng(0), path,
                                   generator_model="ins/x", fallbacks=got)  # fmt: skip
    assert (got.size, got.worldviews, got.memories, got.degraded) == (3, 0, 0, False)
    blob = {**cache_key(pop(3), "ins/x"), "personas": [p.to_dict() for p in ps]}
    assert path.read_text() == json.dumps(blob, indent=2, sort_keys=True)
    warm = PersonaFallbacks()  # a cache hit generates nothing
    assert load_or_generate_personas(pop(3), NoCalls(), np.random.default_rng(0), path,
                                     generator_model="ins/x", fallbacks=warm) == ps  # fmt: skip
    assert (warm.size, warm.degraded) == (0, False)


@pytest.mark.parametrize("client", [GarbageClient, MemoriesFail], ids=["all", "memories"])
def test_degraded_generation_is_returned_but_not_cached(tmp_path, client):
    path = tmp_path / "personas.json"
    got = PersonaFallbacks()
    ps = load_or_generate_personas(pop(2), client(), np.random.default_rng(0), path, fallbacks=got)
    assert len(ps) == 2 and got.degraded
    assert not path.exists()
    # without an out-parameter it is not cached either, and the next call generates again
    counting = CountingClient(client())
    assert load_or_generate_personas(pop(2), counting, np.random.default_rng(0), path) == ps
    assert counting.calls > 0 and not path.exists()


def test_degraded_generation_leaves_a_cache_with_another_key_untouched(tmp_path):
    path = tmp_path / "personas.json"
    load_or_generate_personas(pop(2, persona_seed=1), MockLLM("m", 1), np.random.default_rng(0), path)
    before = path.read_bytes()
    got = PersonaFallbacks()
    load_or_generate_personas(pop(2, persona_seed=2), GarbageClient(), np.random.default_rng(0), path, fallbacks=got)
    assert got.degraded and path.read_bytes() == before


def test_fallback_warning_text():
    got = PersonaFallbacks(size=3, worldviews=3, memories=2)
    assert got.warning("runs/x/personas.json", "ins") == (
        "warning: personas for runs/x/personas.json: 3 of 3 got the fallback worldview, 2 of 3 have fewer "
        "than 3 formative memories (model profile 'ins'); not cached, so the next run generates them again")
