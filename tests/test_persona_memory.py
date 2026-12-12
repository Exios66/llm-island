import json
import numpy as np

from llm_island.agents.memory import AssociativeMemory
from llm_island.agents.persona import (
    TRAIT_AXES,
    Persona,
    generate_personas,
    load_or_generate_personas,
    sample_traits,
)
from llm_island.config import PopulationConfig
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


def test_generate_personas_with_mock():
    ps = generate_personas(pop(6), MockLLM("m", 1), np.random.default_rng(0))
    assert [p.id for p in ps] == [f"a0{i}" for i in range(6)]
    assert len({p.name for p in ps}) == 6
    assert all(p.worldview and 18 <= p.age <= 80 for p in ps)
    assert all(3 <= len(p.formative_memories) <= 5 for p in ps)
    assert set(ps[0].traits) == set(TRAIT_AXES)
    assert Persona.from_dict(ps[0].to_dict()) == ps[0]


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
    assert got.index(new_rel) < got.index(new_irr)
    assert len(m) == 3 and m.recent(1) == [new_rel] and len(m.all()) == 3


def test_memory_importance_clamp_ties_and_empty_query():
    m = AssociativeMemory()
    assert m.add(1, "x", importance=5).importance == 1.0
    assert m.add(1, "y", importance=-2).importance == 0.0
    m = AssociativeMemory()
    a = m.add(2, "same words", 0.5)
    b = m.add(2, "same words", 0.5)
    assert m.retrieve("", 2, 2)[0] is b  # tie -> later insertion first
    assert m.retrieve("same", 1, 2) == [b]


def test_unknown_and_nonfinite_explicit_traits():
    p = pop(1, personas=[{"traits": {"agreeableness": 0.5, "charisma": 0.9, "openness": float("nan")}}])
    ps = generate_personas(p, MockLLM("m", 1), np.random.default_rng(0))
    assert set(ps[0].traits) == set(TRAIT_AXES)
    assert ps[0].traits["agreeableness"] == 0.5
    assert ps[0].traits["openness"] == sample_traits(1, 0)[0, 0]
    assert ps[0].extra["traits_unknown"] == {"charisma": 0.9}
