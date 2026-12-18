import copy
import re

import pytest

from llm_island.config import (
    ConfigError,
    ExperimentConfig,
    config_warnings,
    dir_name_problem,
    expand_conditions,
    first_shock_day,
    load_config,
    select_conditions,
    shortened_lines,
)


def build(d):
    return ExperimentConfig.model_validate(d)


def test_load_smoke_config(smoke_path):
    cfg = load_config(smoke_path)
    assert cfg.population.size == 6
    assert cfg.ticks_per_day == 8
    assert cfg.tick_minutes == 120
    assert cfg.start_hour == 7
    assert cfg.conversation.max_participants == 4
    assert cfg.measurement.sociometric_k == 5


CAFE = "rumours: [{id: r1, claim: \"Zoë says the Café is closing\"}]\n"


def test_load_config_reads_utf8_whatever_the_locale(tmp_path, smoke_path, monkeypatch):
    # A locale encoding that is not UTF-8 (cp1252 on Windows): what `read_text()` would use without
    # an explicit encoding. It would read Zoë as ZoÃ«.
    import io

    monkeypatch.setattr(io, "text_encoding", lambda encoding, stacklevel=2: encoding or "cp1252")
    path = tmp_path / "unicode.yaml"
    path.write_bytes(smoke_path.read_bytes() + CAFE.encode("utf-8"))
    assert "ZoÃ«" in path.read_text()  # the simulated locale is in effect
    assert load_config(path).rumours[0]["claim"] == "Zoë says the Café is closing"


@pytest.mark.parametrize("line, reason", [
    ("date: 2024-13-45", "a value YAML cannot build: month must be in 1..12"),  # a ValueError in yaml's constructor
    ("when: 2024-01-01 25:00:00", "a value YAML cannot build: hour must be in 0..23"),
    ("days: !!python/name:os.system x", "could not determine a constructor for the tag"),  # ConstructorError
    # yaml's constructor raises whatever the value's type does:
    ("name: !!bool foo", "a value YAML cannot build: KeyError: 'foo'"),
    ("name: !!timestamp foo", ("a value YAML cannot build: AttributeError: 'NoneType' object has no attribute "
                               "'groupdict'")),
    ("seeds: " + "[" * 3000 + "]" * 3000, "the nesting is too deep to read"),  # RecursionError, from the parser
], ids=["bad-date", "bad-hour", "python-tag", "bool-tag", "timestamp-tag", "deep-nesting"])
def test_load_config_with_a_value_yaml_cannot_build_is_a_config_error(tmp_path, smoke_path, line, reason):
    path = tmp_path / "bad_value.yaml"
    path.write_text(smoke_path.read_text(encoding="utf-8") + line + "\n", encoding="utf-8")
    with pytest.raises(ConfigError) as e:
        load_config(path)
    assert str(e.value).startswith(f"cannot read config {path}: {reason}"), str(e.value)
    if reason.startswith(("a value", "the nesting")):  # one short line
        assert str(e.value) == f"cannot read config {path}: {reason}"


def test_a_saved_config_yaml_cannot_build_reads_as_none(tmp_path):
    from llm_island.config import read_saved_config

    for text in ("name: !!bool foo\n", "name: !!timestamp foo\n", "seeds: " + "[" * 500 + "]" * 500 + "\n"):
        (tmp_path / "config.resolved.yaml").write_text(text, encoding="utf-8")
        assert read_saved_config(tmp_path).identity is None


def test_load_config_that_is_not_utf8_is_a_config_error(tmp_path, smoke_path):
    path = tmp_path / "latin1.yaml"
    path.write_bytes(smoke_path.read_bytes() + CAFE.encode("latin-1"))
    with pytest.raises(ConfigError) as e:
        load_config(path)
    assert re.fullmatch(re.escape(f"cannot read config {path}: not UTF-8 ('utf-8' codec can't decode byte 0xeb ")
                        + r"in position \d+: invalid continuation byte\)", str(e.value)), str(e.value)


def test_load_config_raises_config_error(smoke_dict, tmp_path):
    import yaml

    smoke_dict["shocks"][0]["day"] = 99
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(smoke_dict))
    with pytest.raises(ConfigError):
        load_config(p)


def test_expand_factors_broadcast(smoke_dict):
    smoke_dict["factors"] = {"population.mix[*].logic": ["minimal", "esa"]}
    conds = expand_conditions(build(smoke_dict))
    assert [c.name for c in conds] == ["logic=minimal", "logic=esa"]
    assert all(s.logic == "esa" for s in conds[1].config.population.mix)
    assert conds[1].factor_values == {"population.mix[*].logic": "esa"}


def test_expand_factor_shorthand_and_product(smoke_dict):
    smoke_dict["factors"] = {"logic": ["minimal", "rational"], "days": [2, 3]}
    conds = expand_conditions(build(smoke_dict))
    assert len(conds) == 4
    assert {c.config.days for c in conds} == {2, 3}
    assert len({c.name for c in conds}) == 4


def test_expand_index_path(smoke_dict):
    smoke_dict["factors"] = {"population.mix[0].logic": ["rational"]}
    (c,) = expand_conditions(build(smoke_dict))
    assert [s.logic for s in c.config.population.mix] == ["rational", "esa"]


def test_unknown_factor_path(smoke_dict):
    smoke_dict["factors"] = {"population.nonexistent": [1]}
    with pytest.raises(ConfigError, match="nonexistent"):
        expand_conditions(build(smoke_dict))


def test_factor_value_failing_validation(smoke_dict):
    smoke_dict["factors"] = {"model": ["nope"]}
    with pytest.raises(ConfigError, match="nope"):
        expand_conditions(build(smoke_dict))


def test_no_factors_single_condition(smoke_path):
    conds = expand_conditions(load_config(smoke_path))
    assert [c.name for c in conds] == ["default"]
    assert conds[0].factor_values == {}


# Typos at the top level and in population, budget, conversation, runtime and measurement are
# planted by the chaos generator (typo_key_top, typo_key_nested); these are the other sections.
@pytest.mark.parametrize("mutate, field", [
    (lambda d: d["models"]["mock"].update(temprature=0.1), "temprature"),
    (lambda d: d["shocks"][0].update(parms={}), "shocks.0.parms"),
])
def test_unknown_keys_are_config_errors(smoke_dict, mutate, field):
    mutate(smoke_dict)
    with pytest.raises(ConfigError, match=field.replace(".", r"\.")):
        build(smoke_dict)


def test_empty_factor_values_is_config_error(smoke_dict):
    smoke_dict["factors"] = {"logic": []}
    with pytest.raises(ConfigError, match=r"factors\.logic"):
        build(smoke_dict)


# --- review fixes: impossible and ambiguous input --------------------------------------


@pytest.mark.parametrize("section, key", [("individual", "swls"), ("group", "cohesion")])
def test_explicit_schedule_day_beyond_days_is_config_error(smoke_dict, section, key):
    smoke_dict["measurement"][section][key] = [1, 99]
    with pytest.raises(ConfigError, match=rf"measurement\.{section}\.{key}"):
        build(smoke_dict)


def test_probe_schedule_day_beyond_days_is_config_error(smoke_dict):
    smoke_dict["measurement"]["attitude_probes"][0]["schedule"] = [3]
    with pytest.raises(ConfigError, match=r"attitude_probes\[trust\]\.schedule"):
        build(smoke_dict)


def test_explicit_schedule_up_to_days_is_valid(smoke_dict):
    smoke_dict["measurement"]["individual"]["swls"] = [1, 2]
    assert build(smoke_dict).measurement.individual["swls"] == [1, 2]


@pytest.mark.parametrize("fractions", [[-0.2, 1.2], [float("nan"), 1.0], [1.5, -0.5]])
def test_mix_fraction_outside_unit_interval_is_config_error(smoke_dict, fractions):
    for s, f in zip(smoke_dict["population"]["mix"], fractions):
        s["fraction"] = f
    # pydantic's own errors say mix.0; the finite-number check (NaN) says mix[0], like
    # the other hand-written config errors
    with pytest.raises(ConfigError, match=r"population\.mix(\.\d|\[\d\])\.fraction"):
        build(smoke_dict)


def test_shorthand_and_full_path_factor_collision_is_config_error(smoke_dict):
    smoke_dict["factors"] = {"logic": ["minimal", "esa"], "population.mix[*].logic": ["rational"]}
    with pytest.raises(ConfigError, match=r"logic.*population\.mix\[\*\]\.logic"):
        expand_conditions(build(smoke_dict))


@pytest.mark.parametrize("a, b", [
    ("population.mix[*].logic", "population.mix[0].logic"),
    ("population.mix[1].logic", "population.mix[*].logic"),
    ("logic", "population.mix[0].logic"),
    ("population.mix", "population.mix[0].logic"),
    ("population.mix[0]", "population.mix[0].logic"),
    ("population", "population.mix[1].model"),
    ("population.mix[0].logic", "population.mix[00].logic"),
])
def test_overlapping_factor_paths_are_config_errors(smoke_dict, a, b):
    slices = smoke_dict["population"]["mix"]
    values = {"logic": ["rational"], "population.mix": [slices]}
    smoke_dict["factors"] = {a: values.get(a, ["rational"]), b: ["minimal"]}
    with pytest.raises(ConfigError, match=rf"{re.escape(repr(a))} and {re.escape(repr(b))} overlap"):
        expand_conditions(build(smoke_dict))


FACTOR_REFUSED = {
    "name": ("sets name: it names the experiment's directory under --out, so a factor over it splits one "
             "experiment into several; use one config per name"),
    "seeds": ("sets seeds: every condition runs the config's seeds; set the top-level seeds list, or use "
              "run --seed"),
    "factors": "sets factors: a factor cannot set the factors themselves; list each factor under factors",
}


@pytest.mark.parametrize("key, values, field", [
    ("name", ["a", "b"], "name"),
    ("name[0]", ["a"], "name"),
    ("seeds", [[1], [2]], "seeds"),
    ("seeds", [[1, 2], [4, 4]], "seeds"),  # refused before the repeated seed is noticed
    ("seeds[0]", [1, 2], "seeds"),
    ("seeds[*]", [1, 2], "seeds"),
    ("factors", [{"days": [1]}, {"days": [2]}], "factors"),  # got through: each condition had factors
    ("factors", [{}, {}], "factors"),  # was a repeated condition name
    ("factors.logic", [["esa"]], "factors"),
])
def test_factors_over_name_seeds_or_factors_are_config_errors(smoke_dict, key, values, field):
    smoke_dict["factors"] = {"days": [2, 3], key: values}
    with pytest.raises(ConfigError, match=f"^{re.escape(f'factors: {key!r} {FACTOR_REFUSED[field]}')}$"):
        expand_conditions(build(smoke_dict))


def test_no_factor_shorthand_names_a_refused_path(smoke_dict):
    """With the code's own refusal (its FACTOR_REFUSED, through `_overlap`): no shorthand reaches
    a refused field, and each expands; every refused field has its message here."""
    from llm_island import config

    assert set(config.FACTOR_REFUSED) == set(FACTOR_REFUSED)
    values = {"logic": ["minimal", "esa"], "model": ["mock"]}
    assert set(config.FACTOR_SHORTHAND) == set(values)
    for key, path in config.FACTOR_SHORTHAND.items():
        assert not any(config._overlap(config._parse_path(path), [(f, None)]) for f in config.FACTOR_REFUSED)
        smoke_dict["factors"] = {key: values[key]}
        assert len(expand_conditions(build(smoke_dict))) == len(values[key])


def test_disjoint_factor_paths_on_one_list_are_allowed(smoke_dict):
    smoke_dict["factors"] = {"population.mix[0].logic": ["minimal", "rational"],
                             "population.mix[1].logic": ["esa"],
                             "population.mix[*].model": ["mock"]}
    conds = expand_conditions(build(smoke_dict))
    assert [[s.logic for s in c.config.population.mix] for c in conds] == [
        ["minimal", "esa"], ["rational", "esa"]]


@pytest.mark.parametrize("path, values, setup", [
    ("population.personas[*].age", [30, 40], lambda d: d["population"].update(personas=[])),
    ("structure.groups[*].fraction", [0.2, 0.8], lambda d: d.update(structure={})),
])
def test_wildcard_over_empty_list_is_config_error(smoke_dict, path, values, setup):
    setup(smoke_dict)
    smoke_dict["factors"] = {path: values}
    with pytest.raises(ConfigError, match=re.escape(path)):
        expand_conditions(build(smoke_dict))


@pytest.mark.parametrize("field, value", [
    ("ticks_per_day", 0), ("tick_minutes", 0), ("start_hour", -1), ("start_hour", 24)])
def test_clock_fields_out_of_range_are_config_errors(smoke_dict, field, value):
    smoke_dict["shocks"] = []
    smoke_dict[field] = value
    with pytest.raises(ConfigError, match=field):
        build(smoke_dict)


def test_clock_rejects_zero_ticks_per_day():
    from llm_island.world.clock import Clock

    with pytest.raises(ValueError, match="ticks_per_day"):
        Clock(0)


@pytest.mark.parametrize("field, value", [
    ("max_participants", 1), ("max_turns", 0), ("max_conversations_per_location", -1)])
def test_conversation_bounds_are_config_errors(smoke_dict, field, value):
    smoke_dict["conversation"] = {field: value}
    with pytest.raises(ConfigError, match=rf"conversation.*{field}"):
        build(smoke_dict)


@pytest.mark.parametrize("section, spec, field", [
    ("groups", {"name": "G", "member": ["a00", "a01"]}, r"structure\.groups\.0\.member"),
    ("workplaces", {"name": "W", "sise": 3}, r"structure\.workplaces\.0\.sise"),
    ("households", {"size_rang": [1, 2]}, r"structure\.households\.size_rang"),
])
def test_structure_spec_typos_are_config_errors(smoke_dict, section, spec, field):
    smoke_dict["structure"][section] = [spec] if section != "households" else spec
    with pytest.raises(ConfigError, match=field):
        build(smoke_dict)


@pytest.mark.parametrize("section, spec", [
    ("households", {"size_range": [3, 2]}),
    ("households", {"size_range": [0, 2]}),
    ("workplaces", [{"name": "W", "fraction": 1.5}]),
    ("groups", [{"name": "G", "size": -1}]),
])
def test_structure_spec_values_out_of_range_are_config_errors(smoke_dict, section, spec):
    smoke_dict["structure"][section] = spec
    with pytest.raises(ConfigError, match=rf"structure\.{section}"):
        build(smoke_dict)


@pytest.mark.parametrize("field", ["max_tokens", "structured_max_tokens", "temperature"])
@pytest.mark.parametrize("value", [True, False])
def test_boolean_is_not_a_model_number(smoke_dict, field, value):
    smoke_dict["models"]["mock"][field] = value
    with pytest.raises(ConfigError, match=rf"models\.mock\.{field}: expected a number, not true/false$"):
        build(smoke_dict)


@pytest.mark.parametrize("setup, where", [
    (lambda d: d["population"].update(size=True), r"population\.size"),
    (lambda d: d["population"]["mix"][0].update(fraction=True), r"population\.mix\.0\.fraction"),
    (lambda d: d.update(days=True), r"days"),
    (lambda d: d.update(seeds=[1, True]), r"seeds"),
    (lambda d: d["structure"]["households"].update(size_range=[True, 3]), r"size_range"),
    (lambda d: d["resources"][0].update(quantity=True), r"resources\.0\.quantity"),
    (lambda d: d["shocks"][0].update(tick=False), r"shocks\.0\.tick"),
    (lambda d: d["measurement"]["attitude_probes"][0].update(scale=[True, 7]), r"scale"),
    (lambda d: d["runtime"].update(concurrency=True) if "runtime" in d
     else d.update(runtime={"concurrency": True}), r"runtime\.concurrency"),
])
def test_boolean_is_not_a_number_anywhere(smoke_dict, setup, where):
    setup(smoke_dict)
    with pytest.raises(ConfigError, match=rf"{where}: expected a number, not true/false"):
        build(smoke_dict)


@pytest.mark.parametrize("setup, where", [
    (lambda d: d["measurement"]["individual"].update(swls=True), r"measurement\.individual"),
    (lambda d: d["measurement"]["group"].update(cohesion=[1, False]), r"measurement\.group"),
    (lambda d: d["measurement"]["attitude_probes"][0].update(schedule=True),
     r"measurement\.attitude_probes\.0\.schedule"),
])
def test_boolean_is_not_a_schedule(smoke_dict, setup, where):
    setup(smoke_dict)
    with pytest.raises(ConfigError, match=rf"{where}: expected a list of days or a schedule name, not true/false"):
        build(smoke_dict)


def test_max_tokens_must_be_positive(smoke_dict):
    smoke_dict["models"]["mock"]["max_tokens"] = 0
    with pytest.raises(ConfigError, match=r"models\.mock\.max_tokens: must be >= 1"):
        build(smoke_dict)


def test_whole_numbers_still_accepted_for_float_fields(smoke_dict):
    smoke_dict["models"]["mock"].update(temperature=1, max_tokens=50, structured_max_tokens=1)
    smoke_dict["population"]["mix"][0]["fraction"] = 0.5
    smoke_dict["resources"][0].update(quantity=100, regen_per_day=0)
    m = build(smoke_dict).models["mock"]
    assert m.temperature == 1.0 and isinstance(m.temperature, float) and m.max_tokens == 50


@pytest.mark.parametrize("path, put", [
    ("shocks[0].params.reason",
     lambda d, v: d.update(shocks=[{"type": "job_loss", "day": 1, "params": {"reason": v}}])),
    ("shocks[0].params.effects[0].quantity",
     lambda d, v: d.update(shocks=[{"type": "custom", "day": 1, "params": {
         "text": "x", "effects": [{"op": "set_param", "resource": "r", "quantity": v}]}}])),
    ("models.m.temperature",
     lambda d, v: d["models"].update(m={"backend": "mock", "temperature": v})),
    ("rumours[0].extra",
     lambda d, v: d.update(rumours=[{"id": "r", "claim": "c", "extra": v}])),
    ("factors.x[1]", lambda d, v: d.setdefault("factors", {}).update(x=[1, v])),
])
def test_non_finite_number_anywhere_is_config_error_naming_the_path(smoke_dict, path, put):
    # NaN and Infinity cannot be written as JSON, and no field means anything by them. This pins
    # the path in the message; the chaos generator plants NaN, inf and -inf (non_finite_number).
    put(smoke_dict, float("nan"))
    with pytest.raises(ConfigError, match=re.escape(f"{path}: expected a finite number")):
        build(smoke_dict)


@pytest.mark.parametrize("scalar", ["float16", "float32", "float64"])
def test_non_finite_non_builtin_numbers_are_config_errors(smoke_dict, scalar):
    import numpy as np

    # Only builtin floats were checked: a numpy scalar slipped past into a free-form field.
    smoke_dict["rumours"] = [{"id": "r", "claim": "c", "extra": getattr(np, scalar)("nan")}]
    with pytest.raises(ConfigError, match=re.escape("rumours[0].extra: expected a finite number")):
        build(smoke_dict)


def test_finite_non_builtin_numbers_and_bools_stay_valid(smoke_dict):
    import numpy as np

    smoke_dict["rumours"] = [{"id": "r", "claim": "c", "extra": [np.float32(1.5), True, 3]}]
    build(smoke_dict)


def test_non_finite_number_in_yaml_is_config_error(smoke_path, tmp_path):
    text = smoke_path.read_text() + "\nrumours:\n  - {id: r, claim: c, about: .nan}\n"
    (tmp_path / "c.yaml").write_text(text)
    with pytest.raises(ConfigError, match=r"rumours\[0\]\.about: expected a finite number"):
        load_config(tmp_path / "c.yaml")


# --- names and duplicates that become directories or keys -----------------------------------


@pytest.mark.parametrize("seeds, shown", [([1, 1], "[1]"), ([3, 1, 2, 1, 3], "[1, 3]")])
def test_duplicate_seeds_are_config_errors(smoke_dict, seeds, shown):
    smoke_dict["seeds"] = seeds  # each would write (and pay for) the same seed_<n> directory twice
    with pytest.raises(ConfigError, match=rf"^seeds: seed\(s\) {re.escape(shown)} given more than once"):
        build(smoke_dict)




@pytest.mark.parametrize("seed", [-1, 2**64])
def test_seed_outside_range_is_config_error(smoke_dict, seed):
    # numpy refuses a negative seed mid-run; a huge one makes seed_<n> longer than a file name may be
    smoke_dict["seeds"] = [1, seed]
    with pytest.raises(ConfigError, match=rf"^seeds: seed {seed} is outside 0\.\.{2**64 - 1}"):
        build(smoke_dict)


def test_seed_range_bounds_are_valid(smoke_dict):
    smoke_dict["seeds"] = [0, 2**64 - 1]
    assert build(smoke_dict).seeds == [0, 2**64 - 1]


def test_duplicate_resource_names_are_config_errors(smoke_dict):
    # The run keys resources by name, so the second would silently replace the first.
    smoke_dict["resources"] = [
        {"name": "food", "scope": "town", "quantity": 100},
        {"name": "water", "scope": "town", "quantity": 10},
        {"name": "food", "scope": "group", "scope_id": "g00", "quantity": 5},
    ]
    with pytest.raises(ConfigError, match=r"^resources: name\(s\) \['food'\] given more than once"):
        build(smoke_dict)


def test_duplicate_attitude_probe_ids_are_config_errors(smoke_dict):
    # Probes are keyed by id, so the first question would never be asked.
    probe = {"scale": [1, 7], "schedule": "daily"}
    smoke_dict["measurement"]["attitude_probes"] = [
        {"id": "trust", "question": "Do you trust your neighbours?", **probe},
        {"id": "trust", "question": "Do you trust the council?", **probe},
    ]
    with pytest.raises(ConfigError,
                       match=r"^measurement\.attitude_probes: id\(s\) \['trust'\] given more than once"):
        build(smoke_dict)


@pytest.mark.parametrize("name, why", [
    ("../escape", "path separator"),
    ("runs/demo", "path separator"),
    ("runs\\demo", "path separator"),
    ("/abs", "path separator"),
    ("..", r"'\.\.'"),
    ("a..b", r"'\.\.'"),
    (".", r"'\.'"),
    ("", "empty"),
    ("C:demo", "not allowed in Windows file names"),
    ("what?", "not allowed in Windows file names"),
    ("tab\there", "control"),
    ("nul\x00here", "control"),
    ("trailing.", "end with a dot or a space"),
    ("padded ", "end with a dot or a space"),
    ("con", "reserved"),
    ("LPT1.log", "reserved"),
    ("x" * 256, "longer than 255 bytes"),
    ("ö" * 128, "longer than 255 bytes"),
], ids=lambda v: v[:12] if isinstance(v, str) and len(v) > 12 else None)
def test_unsafe_experiment_name_is_config_error(smoke_dict, name, why):
    # `name` is the experiment's directory under --out: it must be one portable directory name.
    smoke_dict["name"] = name
    with pytest.raises(ConfigError, match=rf"^name: .*{why}"):
        build(smoke_dict)


@pytest.mark.parametrize("name", ["smoke_mock", "my experiment", "kök 2", "v1.2", "x" * 255, "ö" * 127,
                                  "console", "a=b,c", " leading space"],
                         ids=lambda v: v[:12])
def test_safe_experiment_names_stay_valid(smoke_dict, name):
    smoke_dict["name"] = name
    assert build(smoke_dict).name == name


FREE = "shocks[0].params.quantity"  # free-form until the shocks are dry-applied: any value expands
NORMS = "structure.groups[0].norms"  # a free-text field


@pytest.mark.parametrize("factors, name, values", [
    ({"days": [2, 2]}, "days=2", "{'days': 2} and {'days': 2}"),
    ({"logic": ["minimal", "esa", "minimal"]}, "logic=minimal",
     "{'logic': 'minimal'} and {'logic': 'minimal'}"),
    ({"days": [2, "2"]}, "days=2", "{'days': 2} and {'days': '2'}"),  # different values that print alike
    ({FREE: [{"a": 1, "b": 2}, {"b": 2, "a": 1}]}, None,  # equal mappings, shortened alike
     "{'shocks[0].params.quantity': {'a': 1, 'b': 2}} and {'shocks[0].params.quantity': {'b': 2, 'a': 1}}"),
    # A ',' or '=' in a value reads as part of another factor's: both are quantity=1,resource=2,resource=3
    ({FREE: ["1,resource=2", "1"], "shocks[0].params.resource": ["3", "2,resource=3"]},
     "quantity=1,resource=2,resource=3",
     ("{'shocks[0].params.quantity': '1,resource=2', 'shocks[0].params.resource': '3'} and "
      "{'shocks[0].params.quantity': '1', 'shocks[0].params.resource': '2,resource=3'}")),
], ids=["days", "logic", "days-int-and-str", "equal-mappings", "comma-in-a-value"])
def test_repeated_condition_names_are_config_errors_that_show_the_values(smoke_dict, factors, name, values):
    # Both conditions would run into one directory, the second overwriting the first.
    smoke_dict["factors"] = factors
    shown = re.escape(repr(name)) if name else r"'quantity=[0-9a-f]{8}'"
    with pytest.raises(ConfigError) as e:
        expand_conditions(build(smoke_dict))
    assert re.match(rf"^factors: condition name {shown} is given twice, by factor values ", str(e.value))
    assert values in str(e.value)
    assert "a value with ',' or '=' reads as part of another factor's" in str(e.value)
    assert str(e.value).endswith("remove the repeat or change one of the values")


def test_condition_names_differing_only_in_case_are_config_errors(smoke_dict):
    # macOS and Windows treat them as one directory by default.
    smoke_dict["factors"] = {FREE: ["Calm", "calm"]}
    with pytest.raises(ConfigError, match=r"^factors: condition names 'quantity=Calm' and 'quantity=calm', "
                                          r"from factor values .*'Calm'.*'calm'.*, differ only in letter case.*; "
                                          r"rename or change one of the values$"):
        expand_conditions(build(smoke_dict))


@pytest.mark.parametrize("values", [
    ["minimal", "esa"], [2, 3], ["budget cuts", "kök"], ["x" * 64, ""], [[1, 2], 0.5], ["a..b", " lead"],
], ids=lambda v: str(v)[:20])
def test_safe_condition_names_are_unchanged(smoke_dict, values):
    # Names that already make portable directory names keep exactly the form `key=str(value)`.
    smoke_dict["factors"] = {FREE: values}
    assert [c.name for c in expand_conditions(build(smoke_dict))] == [f"quantity={v}" for v in values]


@pytest.mark.parametrize("value", [
    "x" * 65, "meta/llama", "a\\b", "a:b", 'say "hi"', "why?", "tab\there", "dot.", "space ", "ö" * 33,
    {"max_turns": 2}, [{"type": "custom", "day": 1}],
], ids=lambda v: str(v)[:12])
def test_unsafe_factor_values_are_shortened_to_a_digest(smoke_dict, value):
    smoke_dict["factors"] = {FREE: [value, "plain"]}
    unsafe, plain = expand_conditions(build(smoke_dict))
    assert re.fullmatch(r"quantity=[0-9a-f]{8}", unsafe.name), unsafe.name
    assert plain.name == "quantity=plain"
    assert unsafe.factor_values == {FREE: value}  # the full value, logged in run_start


def test_shortened_names_are_stable_and_come_from_the_whole_value(smoke_dict):
    smoke_dict["factors"] = {"conversation": [{"max_turns": 2}, {"max_turns": 4}]}
    names = [c.name for c in expand_conditions(build(smoke_dict))]
    # sha256 of the value as canonical JSON (sorted keys, no spaces), first 8 hex digits
    assert names == ["conversation=1471eaaf", "conversation=9156c083"]


def test_slash_in_a_model_profile_name_does_not_nest_directories(smoke_dict):
    smoke_dict["models"]["meta/llama"] = {"backend": "mock"}
    smoke_dict["factors"] = {"model": ["mock", "meta/llama"]}
    assert [c.name for c in expand_conditions(build(smoke_dict))] == ["model=mock", "model=135e6dc2"]


def test_different_unsafe_values_never_share_a_name(smoke_dict):
    # "a/16989" and "a/112890" share the first 8 hex digits of their digest (ef557233); the
    # names take as many more digits as it needs to tell them apart. A literal value equal to a
    # digest is told apart too, and other digests keep their 8 digits.
    smoke_dict["factors"] = {FREE: ["a/16989", "a/112890", "ef557233", "c/d"]}
    names = [c.name for c in expand_conditions(build(smoke_dict))]
    assert names[:3] == ["quantity=ef55723307b6", "quantity=ef557233a4d7", "quantity=ef557233"]
    assert re.fullmatch(r"quantity=[0-9a-f]{8}", names[3])


def test_literal_value_equal_to_a_digest_is_told_apart(smoke_dict):
    smoke_dict["factors"] = {"conversation": [{"max_turns": 2}]}
    (digest,) = [c.name.split("=")[1] for c in expand_conditions(build(smoke_dict))]
    smoke_dict["factors"] = {FREE: [{"max_turns": 2}, digest]}
    names = [c.name for c in expand_conditions(build(smoke_dict))]
    assert names[1] == f"quantity={digest}" and names[0].startswith(f"quantity={digest}") and len(names[0]) > len(names[1])


def test_condition_name_longer_than_a_file_name_is_config_error(smoke_dict):
    long = "y" * 60  # each part stays short enough to keep; four together are too long
    smoke_dict["factors"] = {NORMS: [long], "structure.groups[0].name": [long],
                             "structure.workplaces[0].name": [long], "structure.groups[0].kind": [long]}
    with pytest.raises(ConfigError, match=r"^factors: condition name 'norms=y+.*\(\d+ characters\) is longer "
                                          r"than 255 bytes"):
        expand_conditions(build(smoke_dict))


def test_literal_value_differing_from_a_digest_only_in_case_is_told_apart(smoke_dict):
    smoke_dict["factors"] = {FREE: ["a/16989", "EF55723307B6"[:8]]}
    names = [c.name for c in expand_conditions(build(smoke_dict))]
    assert names == ["quantity=ef55723307b6", "quantity=EF557233"]


@pytest.mark.parametrize("seed", [-1, 2**64])
def test_persona_seed_outside_range_is_config_error(smoke_dict, seed):
    # A negative one made numpy raise a traceback at validate (the shocks' dry-run builds the town).
    smoke_dict["population"]["persona_seed"] = seed
    with pytest.raises(ConfigError, match=rf"^population\.persona_seed: {seed} is outside 0\.\.{2**64 - 1}"):
        build(smoke_dict)


@pytest.mark.parametrize("name", ["COM0", "lpt0", "COM¹", "LPT².txt", "com³", "CONIN$", "conout$.log",
                                  "Con .txt", "nul.tar.gz", "AUX"])
def test_every_windows_device_name_is_refused(name):
    assert dir_name_problem(name) == "is a reserved device name on Windows"


@pytest.mark.parametrize("name", ["COM10", "LPT⁴", "CONIN", "console", "auxiliary", "nul_"])
def test_names_that_only_look_like_device_names_are_kept(name):
    assert dir_name_problem(name) is None


@pytest.mark.parametrize("a, b", [
    ("caf\u00e9", "cafe\u0301"),  # precomposed e-acute vs e + combining acute: equal once normalized
    ("Stra\u00dfe", "STRASSE"),  # full case folding: sharp s is ss
    ("\u0390", "\u0399\u0308\u0301"),  # small vs capital iota with marks: equal only once NFD comes first
    ("\u03b1\u0345\u0301", "\u03b1\u0301\u0345"),  # marks in either order: equal only if NFD precedes casefold
])
def test_condition_names_equal_under_canonical_caseless_matching_are_config_errors(smoke_dict, a, b):
    # macOS and Windows may store such names as one directory; refuse them rather than guess.
    smoke_dict["factors"] = {FREE: [a, b]}
    with pytest.raises(ConfigError, match=r"differ only in letter case or Unicode normalization"):
        expand_conditions(build(smoke_dict))


_NAMES_SCRIPT = """
import json, sys, yaml
from llm_island.config import ExperimentConfig, expand_conditions
d = yaml.safe_load(open(sys.argv[1]))
d["factors"] = {"shocks[0].params.quantity": [{"x", "y", "z", "w"}, {3: "a", "b": 2, (1, 2): 0}, {"q": {"s", "t", "u"}}]}
from llm_island.config import shortened_lines
conds = expand_conditions(ExperimentConfig.model_validate(d))
print(json.dumps([[c.name, c.label] for c in conds] + shortened_lines(conds)))
"""


def test_shortened_names_do_not_depend_on_the_hash_seed(smoke_path):
    # Sets and mappings with keys of mixed types have no order of their own: the digest, the
    # full-value name and the mapping line must not follow iteration order, which changes with
    # PYTHONHASHSEED.
    import os
    import subprocess
    import sys

    names = set()
    for seed in ("0", "1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run([sys.executable, "-c", _NAMES_SCRIPT, str(smoke_path)], env=env,
                             capture_output=True, text=True, check=True).stdout
        names.add(out)
    assert len(names) == 1, names


def test_mapping_key_order_does_not_change_a_shortened_name(smoke_dict):
    def name(value):
        smoke_dict["factors"] = {FREE: [value]}
        return expand_conditions(build(smoke_dict))[0].name

    assert name({1: "a", "b": 2}) == name({"b": 2, 1: "a"})
    assert name({"b": 2, "a": 1}) == name({"a": 1, "b": 2})


@pytest.mark.parametrize("a, b", [({1: "a"}, {"1": "a"}), ({True: 0}, {1: 0}), ({"s", "t"}, ["s", "t"])],
                         ids=["int-vs-str-key", "bool-vs-int-key", "set-vs-list"])
def test_values_json_would_conflate_get_different_names(smoke_dict, a, b):
    smoke_dict["factors"] = {FREE: [a, b]}
    first, second = (c.name for c in expand_conditions(build(smoke_dict)))
    assert first != second


@pytest.mark.parametrize("value", ["\ud800", "a\udfffb", {"k": "\ud800"}, ["\udc00"]], ids=repr)
def test_lone_surrogate_in_a_factor_value_is_config_error(smoke_dict, value):
    # It cannot be written as UTF-8 (a file name, the logs): refuse it, do not crash.
    smoke_dict["factors"] = {FREE: [value, "x"]}
    with pytest.raises(ConfigError, match=r"^factors\.shocks\[0\]\.params\.quantity: .*lone surrogate"):
        expand_conditions(build(smoke_dict))


def _ollama(smoke_dict):
    smoke_dict["models"]["llama3.1:8b"] = {"backend": "mock"}  # an Ollama-style model name
    smoke_dict["factors"] = {"model": ["mock", "llama3.1:8b"]}
    return expand_conditions(build(smoke_dict))


def test_a_condition_keeps_its_readable_name_beside_its_directory_name(smoke_dict):
    conds = _ollama(smoke_dict)
    assert [(c.name, c.label) for c in conds] == [("model=mock", "model=mock"),
                                                  ("model=79721fc1", "model=llama3.1:8b")]
    assert shortened_lines(conds) == ["model=79721fc1 -> model=llama3.1:8b"]


@pytest.mark.parametrize("asked", ["model=79721fc1", "model=llama3.1:8b"])
def test_select_conditions_takes_the_directory_name_or_the_readable_one(smoke_dict, asked):
    conds = _ollama(smoke_dict)
    assert [c.name for c in select_conditions(conds, [asked])] == ["model=79721fc1"]


def test_unknown_condition_error_lists_the_shortened_values(smoke_dict):
    conds = _ollama(smoke_dict)
    with pytest.raises(ConfigError, match=re.escape(
            "conditions: unknown condition(s) ['model=llama3'] (give a directory name, or the full "
            "value, which validate prints for each shortened one); known: ['model=mock', "
            "'model=79721fc1']; shortened: model=79721fc1 -> model=llama3.1:8b")):
        select_conditions(conds, ["model=llama3"])


def test_long_free_text_is_shortened_but_selectable_by_its_full_text(smoke_dict):
    text = "Members share the harvest equally and settle disputes by a show of hands."  # > 64 bytes
    smoke_dict["factors"] = {NORMS: [text, "none"]}
    conds = expand_conditions(build(smoke_dict))
    assert re.fullmatch(r"norms=[0-9a-f]{8}", conds[0].name) and conds[0].label == f"norms={text}"
    assert select_conditions(conds, [f"norms={text}"]) == conds[:1]
    (line,) = shortened_lines(conds)
    full = f"norms={text}"
    assert line == f"{conds[0].name} -> {full[:60]}... ({len(full)} characters)"  # clipped


def test_shortened_lines_escape_control_characters(smoke_dict):
    smoke_dict["factors"] = {FREE: ["a\tb"]}
    (line,) = shortened_lines(expand_conditions(build(smoke_dict)))
    assert line.endswith(" -> quantity=a\\tb")


def test_a_mapping_and_a_text_that_print_alike_are_config_error(smoke_dict):
    # Both are shortened, to different digests, but both read "quantity={1: 'a'}" in full.
    smoke_dict["factors"] = {FREE: [{1: "a"}, "{1: 'a'}"]}  # a mapping, and a text that prints alike
    with pytest.raises(ConfigError, match=r"two conditions share the full-value name \"quantity=\{1: 'a'\}\""):
        expand_conditions(build(smoke_dict))


def test_a_full_value_name_that_is_another_conditions_directory_name_is_config_error(smoke_dict):
    # "quantity=aaa...,norms=bbb...,norms=z" is the directory name of ("a"*40, "b"*30 + ",norms=z")
    # and the full-value name of (L, "z"): --condition could never pick the former by that name.
    long = "a" * 40 + ",norms=" + "b" * 30  # over 64 bytes: shortened
    smoke_dict["factors"] = {FREE: [long, "a" * 40], NORMS: ["z", "b" * 30 + ",norms=z"]}
    with pytest.raises(ConfigError) as e:
        expand_conditions(build(smoke_dict))
    msg = str(e.value)
    assert msg.startswith(f"factors: the full-value name of one condition, 'quantity={'a' * 40},norms={'b' * 30},"
                          "norms=z', is the directory name of another, by factor values ")
    assert f"{{'{FREE}': '{long}', '{NORMS}': 'z'}}" in msg
    assert f"{{'{FREE}': '{'a' * 40}', '{NORMS}': '{'b' * 30},norms=z'}}" in msg
    assert msg.endswith("change one of the values")


def test_two_conditions_sharing_a_full_value_name_is_config_error(smoke_dict):
    # Both (L, "c"*40) and ("a"*40, B) read "quantity=aaa...,norms=bbb...,norms=ccc..." in full,
    # though their directory names differ: --condition could select neither by that name.
    long = "a" * 40 + ",norms=" + "b" * 30
    other = "b" * 30 + ",norms=" + "c" * 40
    smoke_dict["factors"] = {FREE: [long, "a" * 40], NORMS: ["c" * 40, other]}
    with pytest.raises(ConfigError) as e:
        expand_conditions(build(smoke_dict))
    msg = str(e.value)
    shared = f"quantity={'a' * 40},norms={'b' * 30},norms={'c' * 40}"
    assert msg.startswith(f"factors: two conditions share the full-value name {shared!r}, by factor values ")
    # both conditions' factor values (each clipped at 160 characters)
    assert f"by factor values {{'{FREE}': '{long}', '{NORMS}': 'ccc" in msg
    assert f"characters) and {{'{FREE}': '{'a' * 40}', '{NORMS}': '{'b' * 30},norms=ccc" in msg
    assert msg.endswith("change one of the values")


def test_a_set_printed_like_another_value_kept_as_text_is_config_error(smoke_dict):
    smoke_dict["factors"] = {FREE: [{"x"}, "{'x'}"]}  # the set is shortened, the text is kept
    with pytest.raises(ConfigError, match=r"full-value name of one condition, \"quantity=\{'x'\}\", is the "
                                          r"directory name of another"):
        expand_conditions(build(smoke_dict))


def test_select_conditions_still_refuses_a_name_that_fits_two_conditions():
    # Unreachable from expand_conditions now; select_conditions keeps the check as a guard.
    from llm_island.config import Condition

    a = Condition("k=1a2b3c4d", None, {}, label="k=x")
    b = Condition("k=x", None, {})
    with pytest.raises(ConfigError, match=r"matches more than one condition .*give its directory name"):
        select_conditions([a, b], ["k=x"])


def test_every_condition_with_shortened_values_is_selectable_by_both_names(smoke_dict):
    smoke_dict["models"]["llama3.1:8b"] = {"backend": "mock"}
    smoke_dict["factors"] = {"model": ["mock", "llama3.1:8b"], "conversation": [{"max_turns": 2}, {}],
                             NORMS: ["Members share the harvest equally and settle disputes by a show of hands.",
                                     "none"]}
    conds = expand_conditions(build(smoke_dict))
    assert len(conds) == 8 and sum(c.name != c.label for c in conds) == 7
    for c in conds:
        assert select_conditions(conds, [c.name]) == [c]
        assert select_conditions(conds, [c.label]) == [c]


@pytest.mark.parametrize("value, name", [({}, "quantity={}"), ([{}], "quantity=[{}]"), ([[], {}], "quantity=[[], {}]")],
                         ids=repr)
def test_values_without_a_set_keep_their_text_when_it_is_safe(smoke_dict, value, name):
    # Only a set makes str() depend on the hash seed; these names are as they were before shortening.
    smoke_dict["factors"] = {FREE: [value]}
    assert [c.name for c in expand_conditions(build(smoke_dict))] == [name]


@pytest.mark.parametrize("value", [{"x"}, [{"x"}], {"k": frozenset()}], ids=repr)
def test_values_holding_a_set_are_always_shortened(smoke_dict, value):
    smoke_dict["factors"] = {FREE: [value]}
    (cond,) = expand_conditions(build(smoke_dict))
    assert re.fullmatch(r"quantity=[0-9a-f]{8}", cond.name)


def test_an_empty_mapping_and_its_text_are_one_name(smoke_dict):
    # {} and "{}" both print as quantity={}: refused at validate, so --condition never picks one.
    smoke_dict["factors"] = {FREE: [{}, "{}"]}
    with pytest.raises(ConfigError, match=r"^factors: condition name 'quantity=\{\}' is given twice"):
        expand_conditions(build(smoke_dict))


@pytest.mark.parametrize("value, label", [
    ({"b", "a", "c"}, "quantity={'a', 'b', 'c'}"),
    ([frozenset({2, 1}), set()], "quantity=[frozenset({1, 2}), set()]"),
    ({"k": {"y", "x"}, 1: ("t",)}, "quantity={'k': {'x', 'y'}, 1: ('t',)}"),
], ids=["set", "frozenset-in-list", "set-in-mapping"])
def test_a_set_values_full_value_name_is_printed_sorted(smoke_dict, value, label):
    smoke_dict["factors"] = {FREE: [value]}
    (cond,) = expand_conditions(build(smoke_dict))
    assert cond.label == label
    assert shortened_lines([cond]) == [f"{cond.name} -> {label}"]


def test_a_mapping_shaped_like_a_tag_does_not_collide_with_a_set(smoke_dict):
    # A set is digested as a tagged mapping; a user mapping of that shape (the tag's old spelling,
    # "<set>") must not share its digest. The tag key now holds a lone surrogate, which user
    # values cannot (they are refused), so no user value can be shaped like a tag.
    smoke_dict["factors"] = {FREE: [{"s", "t"}, {"<set>": ["s", "t"]}]}
    first, second = (c.name for c in expand_conditions(build(smoke_dict)))
    assert first != second


def test_a_mapping_key_with_a_lone_surrogate_is_refused(smoke_dict):
    smoke_dict["factors"] = {FREE: [{"\ud800set": ["s", "t"]}]}
    with pytest.raises(ConfigError, match="lone surrogate"):
        expand_conditions(build(smoke_dict))


# --- runtime.retry -------------------------------------------------------------------------


def test_runtime_retry_defaults(smoke_dict):
    retry = build(smoke_dict).runtime.retry
    assert (retry.attempts, retry.base_s, retry.cap_s, retry.retry_after_max_s) == (8, 2.0, 60.0, 300.0)


def test_runtime_retry_takes_its_fields(smoke_dict):
    smoke_dict["runtime"] = {"retry": {"attempts": 1, "base_s": 0.5, "cap_s": 0.5, "retry_after_max_s": 0}}
    retry = build(smoke_dict).runtime.retry
    assert (retry.attempts, retry.base_s, retry.cap_s, retry.retry_after_max_s) == (1, 0.5, 0.5, 0.0)
    assert isinstance(retry.retry_after_max_s, float)


@pytest.mark.parametrize("retry, error", [
    ({"attempts": 0}, "runtime.retry.attempts: must be >= 1"),
    ({"attempts": 2.5}, "runtime.retry.attempts: "),
    ({"attempts": True}, "runtime.retry.attempts: expected a number"),
    ({"base_s": 0}, "runtime.retry.base_s: must be a finite number > 0"),
    ({"base_s": -1.0}, "runtime.retry.base_s: must be a finite number > 0"),
    ({"cap_s": 1.0}, "runtime.retry.cap_s: must be >= base_s (2.0), got 1.0"),
    ({"base_s": 10, "cap_s": 5}, "runtime.retry.cap_s: must be >= base_s (10.0), got 5.0"),
    ({"retry_after_max_s": -0.5}, "runtime.retry.retry_after_max_s: must be a finite number >= 0"),
    ({"retry_after_max_s": "soon"}, "runtime.retry.retry_after_max_s: "),
    ({"cap_s": float("inf")}, "runtime.retry.cap_s: expected a finite number"),
    ({"atempts": 3}, "runtime.retry.atempts: Extra inputs are not permitted"),
    ({"attempts": 101}, "runtime.retry.attempts: must be <= 100, got 101"),
    ({"attempts": 100000000}, "runtime.retry.attempts: must be <= 100"),
    ({"base_s": 86400.5, "cap_s": 90000}, "runtime.retry.base_s: must be a finite number > 0 and <= 86400"),
    ({"cap_s": 86401}, "runtime.retry.cap_s: must be <= 86400, got 86401.0"),
    ({"retry_after_max_s": 1e9}, "runtime.retry.retry_after_max_s: must be a finite number >= 0 and <= 86400"),
])
def test_runtime_retry_bad_values_are_config_errors_naming_the_field(smoke_dict, retry, error):
    smoke_dict["runtime"] = {"retry": retry}
    with pytest.raises(ConfigError, match=re.escape(error)):
        build(smoke_dict)


def test_runtime_retry_upper_bounds_are_allowed(smoke_dict):
    smoke_dict["runtime"] = {"retry": {"attempts": 100, "base_s": 86400, "cap_s": 86400, "retry_after_max_s": 86400}}
    retry = build(smoke_dict).runtime.retry
    assert (retry.attempts, retry.base_s, retry.cap_s, retry.retry_after_max_s) == (100, 86400, 86400, 86400)


def test_runtime_retry_is_written_with_the_resolved_config(smoke_dict):
    dumped = build(smoke_dict).model_dump(mode="json")
    assert dumped["runtime"] == {"concurrency": 1, "retry": {"attempts": 8, "base_s": 2.0, "cap_s": 60.0,
                                                             "retry_after_max_s": 300.0}}


# --- config_warnings: configs that run but measure or time things wrongly --------------------

NO_PRE = "so there is no pre measurement: it is measured once, at the end of the last day (day {days})"


def test_config_warnings_none_on_a_clean_config(smoke_dict):
    assert config_warnings(build(smoke_dict)) == []  # its pre_post probe has a shock on day 2


NO_CALL = ("budget.max_llm_calls: {n} allows no LLM call, so every run stops at its first decision, with "
           "run_end reason budget_exhausted after 0 ticks (persona generation is not budgeted); leave budget "
           "out for no limit")


@pytest.mark.parametrize("n", [0, -1])
def test_config_warnings_a_budget_that_allows_no_call(smoke_dict, n):
    smoke_dict["budget"] = {"max_llm_calls": n}
    assert config_warnings(build(smoke_dict)) == [NO_CALL.format(n=n)]


@pytest.mark.parametrize("budget", [None, {}, {"max_llm_calls": None}, {"max_llm_calls": 1}])
def test_config_warnings_no_budget_warning_for_a_budget_that_allows_a_call(smoke_dict, budget):
    if budget is not None:
        smoke_dict["budget"] = budget
    assert config_warnings(build(smoke_dict)) == []


def test_config_warnings_budget_comes_last_and_names_its_conditions(smoke_dict):
    smoke_dict["shocks"] = []
    smoke_dict["factors"] = {"budget.max_llm_calls": [0, 100]}
    assert config_warnings(build(smoke_dict)) == [
        "measurement.attitude_probes[trust].schedule: pre_post, but there is no shock, " + NO_PRE.format(days=2)
        + " (conditions 'max_llm_calls=0', 'max_llm_calls=100')",
        NO_CALL.format(n=0) + " (condition 'max_llm_calls=0')",
    ]


IGNORED = ("runtime.concurrency: {n} is ignored because budget.max_llm_calls is set: runs with a call budget are "
           "sequential")


@pytest.mark.parametrize("n, budget", [(2, 1000), (8, 1), (4, 0)])
def test_config_warnings_concurrency_with_a_budget_is_ignored(smoke_dict, n, budget):
    # `GameMaster` runs a budgeted run sequentially, so which calls fit the budget never depends on timing.
    smoke_dict["runtime"] = {"concurrency": n}
    smoke_dict["budget"] = {"max_llm_calls": budget}
    assert config_warnings(build(smoke_dict)) == [NO_CALL.format(n=0)] * (budget == 0) + [IGNORED.format(n=n)]


@pytest.mark.parametrize("runtime, budget", [
    ({"concurrency": 1}, {"max_llm_calls": 1000}), ({}, {"max_llm_calls": 1000}),
    ({"concurrency": 4}, {}), ({"concurrency": 4}, {"max_llm_calls": None}),
])
def test_config_warnings_no_concurrency_warning_unless_both_are_set(smoke_dict, runtime, budget):
    smoke_dict["runtime"], smoke_dict["budget"] = runtime, budget
    assert config_warnings(build(smoke_dict)) == []


@pytest.mark.parametrize("factors, budget, warned", [
    ({"budget.max_llm_calls": [None, 100]}, {}, [1]),  # the budget from a factor
    ({"budget": [{}, {"max_llm_calls": 100}]}, {}, [1]),
    ({"budget.max_llm_calls": [None, 100]}, {"max_llm_calls": 5}, [1]),  # the factor lifts it in the first
    ({"logic": ["esa", "minimal"]}, {"max_llm_calls": 100}, [0, 1]),  # neither from a factor: one message
])
def test_config_warnings_concurrency_with_a_budget_per_condition(smoke_dict, factors, budget, warned):
    smoke_dict["runtime"] = {"concurrency": 4}
    smoke_dict["budget"] = budget
    smoke_dict["factors"] = factors
    names = [repr(c.name) for i, c in enumerate(expand_conditions(build(smoke_dict))) if i in warned]
    which = "condition" if len(names) == 1 else "conditions"
    assert config_warnings(build(smoke_dict)) == [IGNORED.format(n=4) + f" ({which} {', '.join(names)})"]


@pytest.mark.parametrize("runtime, budget, factors, says", [
    ({"concurrency": 4}, {"max_llm_calls": 100}, {}, "runtime.concurrency: 4 is ignored"),  # from the config
    ({}, {"max_llm_calls": 100}, {"runtime.concurrency": [1, 4]}, "factors.runtime.concurrency: sets"),
    ({}, {"max_llm_calls": 100}, {"runtime": [{"concurrency": 1}, {"concurrency": 3}]}, "factors.runtime: sets"),
    ({"concurrency": 4}, {}, {"budget.max_llm_calls": [None, 100]}, "runtime.concurrency: 4 is ignored"),
])
def test_config_warnings_say_once_that_a_budget_makes_concurrency_sequential(smoke_dict, runtime, budget, factors,
                                                                             says):
    """Exactly one warning says it, whether the config or a factor sets the concurrency or the budget:
    a factor over concurrency says it about the factor, and the conditions' own warnings are left out."""
    smoke_dict.update(runtime=runtime, budget=budget, factors=factors)
    about = [w for w in config_warnings(build(smoke_dict)) if "concurrency" in w]
    assert len(about) == 1 and about[0].startswith(says), about
    assert "sequential" in about[0]


RUNTIME_FACTOR = {
    "concurrency": ("factors.{key}: sets {path}, which changes no run's output (only wall time and the line order "
                    "of llm_calls.jsonl), so its conditions differ only in how fast they run"),
    "sequential": ("factors.{key}: sets {path}, which changes no run's output, and budget.max_llm_calls makes "
                   "every run sequential whatever runtime.concurrency is, so its conditions do not even differ in "
                   "how fast they run"),
    "retry": ("factors.{key}: sets {path}, which changes no simulation result, only how provider errors are "
              "retried, so its conditions differ in wall time and, when a provider keeps failing, in whether a "
              "run completes or ends with an error"),
    "both": ("factors.{key}: sets {path}, which changes no simulation result, only wall time, the line order of "
             "llm_calls.jsonl and, when a provider keeps failing, whether a run completes or ends with an error"),
}


@pytest.mark.parametrize("key, values, kind", [
    ("runtime.concurrency", [1, 2], "concurrency"),
    ("runtime", [{}, {"concurrency": 2}], "concurrency"),
    ("runtime", [{"concurrency": 2}, {"concurrency": 2, "retry": {"attempts": 8}}], "both"),  # no contrast
    ("runtime.retry", [{}, {"attempts": 2}], "retry"),
    ("runtime.retry.cap_s", [60, 120], "retry"),
    ("runtime", [{}, {"retry": {"attempts": 2}}], "retry"),
    ("runtime", [{"concurrency": 1}, {"concurrency": 2, "retry": {"attempts": 2}}], "both"),
])
def test_config_warnings_a_factor_over_runtime(smoke_dict, key, values, kind):
    smoke_dict["factors"] = {key: values}
    assert config_warnings(build(smoke_dict)) == [RUNTIME_FACTOR[kind].format(key=key, path=key)]


@pytest.mark.parametrize("key, values, kind", [
    ("runtime.concurrency", [1, 2], "sequential"),
    ("runtime", [{}, {"concurrency": 2}], "sequential"),
    ("runtime.retry.attempts", [1, 2], "retry"),  # a budget does not stop retries
    ("runtime", [{"concurrency": 1}, {"concurrency": 2, "retry": {"attempts": 2}}], "both"),
])
def test_config_warnings_a_concurrency_factor_with_a_budget_changes_not_even_the_wall_time(
        smoke_dict, key, values, kind):
    smoke_dict["budget"] = {"max_llm_calls": 1000}
    smoke_dict["factors"] = {key: values}
    conds = expand_conditions(build(smoke_dict))
    # The sequential factor warning stands for each condition's own; one that varies retry too does not say it.
    ignored = [IGNORED.format(n=2) + f" (condition {c.name!r})" for c in conds
               if c.config.runtime.concurrency > 1 and kind != "sequential"]
    assert config_warnings(build(smoke_dict)) == [*ignored, RUNTIME_FACTOR[kind].format(key=key, path=key)]
    smoke_dict["factors"]["budget.max_llm_calls"] = [None, 1000]  # one condition runs in parallel
    assert config_warnings(build(smoke_dict))[-1] == RUNTIME_FACTOR[
        "concurrency" if kind == "sequential" else kind].format(key=key, path=key)


@pytest.mark.parametrize("key, values", [("runtime.concurrency", [2]), ("runtime", [{"concurrency": 4}])])
def test_config_warnings_no_runtime_warning_for_a_factor_of_one_value(smoke_dict, key, values):
    smoke_dict["factors"] = {key: values, "logic": ["esa", "minimal"]}  # sets runtime for all: no contrast
    assert config_warnings(build(smoke_dict)) == []


def test_config_warnings_one_per_runtime_factor_after_the_others(smoke_dict):
    smoke_dict["budget"] = {"max_llm_calls": 0}
    smoke_dict["factors"] = {"runtime.retry.attempts": [1, 2], "days": [2, 3], "runtime.concurrency": [1, 2]}
    conds = expand_conditions(build(smoke_dict))
    runtime = [RUNTIME_FACTOR["retry"].format(key="runtime.retry.attempts", path="runtime.retry.attempts"),
               RUNTIME_FACTOR["sequential"].format(key="runtime.concurrency", path="runtime.concurrency")]
    assert config_warnings(build(smoke_dict)) == [
        NO_CALL.format(n=0) + f" (conditions {', '.join(repr(c.name) for c in conds)})", *runtime]
    # About the factor, not a condition: also with one condition selected.
    assert config_warnings(build(smoke_dict), conds[:1])[1:] == runtime


NOT_SENT = ("models.{name}.temperature: {t} is not sent: current Anthropic SDKs and Claude models accept no "
            "sampling settings, so anthropic profiles use the model's default sampling")


def test_config_warnings_an_anthropic_temperature_is_not_sent(smoke_dict):
    smoke_dict["models"]["claude"] = {"backend": "anthropic", "model": "m", "temperature": 0.2}
    smoke_dict["models"]["haiku"] = {"backend": "anthropic", "model": "m", "temperature": 1}
    assert config_warnings(build(smoke_dict)) == [NOT_SENT.format(name="claude", t=0.2),
                                                  NOT_SENT.format(name="haiku", t=1.0)]


@pytest.mark.parametrize("profile", [
    {"backend": "anthropic", "model": "m"},  # omitted: the default is not the user's choice
    {"backend": "openai_compatible", "base_url": "http://localhost:1/v1", "model": "m", "temperature": 0.2},
    {"backend": "mock", "temperature": 0.2},
])
def test_config_warnings_no_temperature_warning_unless_an_anthropic_profile_sets_it(smoke_dict, profile):
    smoke_dict["models"]["other"] = profile
    assert config_warnings(build(smoke_dict)) == []


V1 = ("models.{name}.base_url: {url} ends in /v1, but the Anthropic SDK adds /v1/messages itself, so requests "
      "would go to {url}/v1/messages; give the gateway's root URL, without /v1")


@pytest.mark.parametrize("url", ["http://gw.local/v1", "http://gw.local/anthropic/v1/", "https://gw.local/V1"])
def test_config_warnings_an_anthropic_base_url_ending_in_v1(smoke_dict, url):
    smoke_dict["models"]["claude"] = {"backend": "anthropic", "model": "m", "base_url": url, "temperature": 0.2}
    assert config_warnings(build(smoke_dict)) == [NOT_SENT.format(name="claude", t=0.2),
                                                  V1.format(name="claude", url=url.rstrip("/"))]


@pytest.mark.parametrize("profile", [
    {"backend": "anthropic", "model": "m", "base_url": "http://gw.local/anthropic"},
    {"backend": "anthropic", "model": "m", "base_url": "http://gw.local/v1beta"},
    {"backend": "openai_compatible", "base_url": "http://localhost:8000/v1", "model": "m"},
])
def test_config_warnings_no_base_url_warning_without_v1_or_off_anthropic(smoke_dict, profile):
    smoke_dict["models"]["other"] = profile
    assert config_warnings(build(smoke_dict)) == []


def test_config_warnings_a_v1_base_url_from_a_factor_names_its_condition(smoke_dict):
    smoke_dict["models"]["claude"] = {"backend": "anthropic", "model": "m"}
    smoke_dict["factors"] = {"models.claude.base_url": ["http://gw.local", "http://gw.local/v1"]}
    warned = config_warnings(build(smoke_dict))
    assert len(warned) == 1 and warned[0].startswith(V1.format(name="claude", url="http://gw.local/v1") + " (condition ")


def test_config_warnings_an_anthropic_temperature_from_a_factor_names_its_conditions(smoke_dict):
    """A condition's config is rebuilt from a full dump, so what the profile gives is read from the
    config as loaded and the factor's values, as for structure lists."""
    smoke_dict["budget"] = {"max_llm_calls": 0}
    smoke_dict["models"]["claude"] = {"backend": "anthropic", "model": "m"}
    smoke_dict["factors"] = {"models.claude.temperature": [0.2, 0.5], "runtime.concurrency": [1, 2]}
    conds = [c.name for c in expand_conditions(build(smoke_dict))]
    assert config_warnings(build(smoke_dict)) == [  # after the budget, before the runtime factor
        NO_CALL.format(n=0) + f" (conditions {', '.join(map(repr, conds))})",
        NOT_SENT.format(name="claude", t=0.2) + " (conditions 'temperature=0.2,concurrency=1', "
                                                "'temperature=0.2,concurrency=2')",
        NOT_SENT.format(name="claude", t=0.5) + " (conditions 'temperature=0.5,concurrency=1', "
                                                "'temperature=0.5,concurrency=2')",
        RUNTIME_FACTOR["sequential"].format(key="runtime.concurrency", path="runtime.concurrency"),
    ]
    smoke_dict["factors"] = {"models.claude": [{"backend": "anthropic", "model": "m"},
                                               {"backend": "anthropic", "model": "n", "temperature": 0.3}]}
    smoke_dict["models"]["claude"]["temperature"] = 0.9  # replaced by each value
    del smoke_dict["budget"]
    named = config_warnings(build(smoke_dict))
    assert len(named) == 1 and named[0].startswith(NOT_SENT.format(name="claude", t=0.3) + " (condition ")
    smoke_dict["factors"] = {"models.claude.backend": ["anthropic", "openai_compatible"]}
    smoke_dict["models"]["claude"]["base_url"] = "http://localhost:1"
    assert config_warnings(build(smoke_dict)) == [NOT_SENT.format(name="claude", t=0.9)
                                                  + " (condition 'backend=anthropic')"]


def test_config_warnings_no_runtime_warning_without_a_runtime_factor(smoke_dict):
    smoke_dict["runtime"] = {"concurrency": 2}
    smoke_dict["factors"] = {"days": [2, 3], "conversation.max_turns": [2, 3]}
    assert config_warnings(build(smoke_dict)) == []


def test_config_warnings_pre_post_with_the_first_shock_on_day_1(smoke_dict):
    smoke_dict["shocks"][0]["day"] = 1
    smoke_dict["measurement"]["individual"]["bfi2s"] = "pre_post"
    smoke_dict["measurement"]["group"]["perceived_support"] = "pre_post"
    tail = "pre_post, but the first shock is on day 1, " + NO_PRE.format(days=2)
    assert config_warnings(build(smoke_dict)) == [
        f"measurement.individual.bfi2s: {tail}",
        f"measurement.group.perceived_support: {tail}",
        f"measurement.attitude_probes[trust].schedule: {tail}",
    ]


def test_config_warnings_pre_post_without_a_shock(smoke_dict):
    smoke_dict["shocks"] = []
    smoke_dict["days"] = 5
    assert config_warnings(build(smoke_dict)) == [
        "measurement.attitude_probes[trust].schedule: pre_post, but there is no shock, " + NO_PRE.format(days=5),
    ]


def test_config_warnings_use_the_earliest_shock_as_the_run_does(smoke_dict):
    second = {"type": "resource_scarcity", "day": 1, "tick": 3, "params": {"resource": "food", "quantity": 40}}
    smoke_dict["shocks"].append(second)  # listed after the day-2 shock, but it comes first
    cfg = build(smoke_dict)
    assert first_shock_day(cfg) == 1
    assert config_warnings(cfg) == ["measurement.attitude_probes[trust].schedule: pre_post, but the first shock "
                                    "is on day 1, " + NO_PRE.format(days=2)]


def test_config_warnings_respect_each_conditions_shock_day(smoke_dict):
    smoke_dict["days"] = 4
    smoke_dict["factors"] = {"shocks[0].day": [1, 3, 2]}
    smoke_dict["measurement"]["individual"]["bfi2s"] = "pre_post"
    tail = "pre_post, but the first shock is on day 1, " + NO_PRE.format(days=4)
    assert config_warnings(build(smoke_dict)) == [
        f"measurement.individual.bfi2s: {tail} (condition 'day=1')",
        f"measurement.attitude_probes[trust].schedule: {tail} (condition 'day=1')",
    ]


def test_config_warnings_list_the_conditions_a_warning_holds_for(smoke_dict):
    smoke_dict["shocks"] = []
    smoke_dict["factors"] = {"days": [2, 3], "logic": ["minimal", "esa"]}
    base = "measurement.attitude_probes[trust].schedule: pre_post, but there is no shock, "
    assert config_warnings(build(smoke_dict)) == [
        base + NO_PRE.format(days=2) + " (conditions 'days=2,logic=minimal', 'days=2,logic=esa')",
        base + NO_PRE.format(days=3) + " (conditions 'days=3,logic=minimal', 'days=3,logic=esa')",
    ]
    # Only the conditions given, as `run --condition` selects them.
    chosen = select_conditions(expand_conditions(build(smoke_dict)), ["days=3,logic=esa"])
    assert config_warnings(build(smoke_dict), chosen) == [
        base + NO_PRE.format(days=3) + " (condition 'days=3,logic=esa')"]


WRAP = ("ticks_per_day x tick_minutes is {tpd} x {m} = {day} minutes, more than 24 hours (1440): each day "
        "runs past midnight under one day number, and the next day starts at {start} again{what}; each day "
        "shows the times {times}")
EARLIER = "; within a day, some ticks show an earlier time than the tick before them"
REPEAT = ", and some times repeat"
MIDNIGHT = ("start_hour {h} with ticks_per_day x tick_minutes {tpd} x {m}: the day runs past midnight, "
            "and its ticks after midnight keep the day's number, so each day shows the times {times}")


def _no_meetings_or_work(smoke_dict):
    """No meeting days and no workdays, so that a day of 1 to 3 ticks, which has no tick for the
    smoke config's meeting (tick 3) or for work (ticks 1..4 that are neither its first nor its
    last), warns only about its clock."""
    del smoke_dict["structure"]["groups"][0]["meeting_days"]
    smoke_dict["structure"]["workplaces"][0]["workdays"] = []


def test_config_warnings_clock_wraps_with_the_times_it_shows(smoke_dict):
    smoke_dict.update(ticks_per_day=12, tick_minutes=180)
    times = "07:00, 10:00, 13:00, 16:00, 19:00, 22:00, 01:00, 04:00, 07:00, 10:00, 13:00, 16:00"
    assert config_warnings(build(smoke_dict)) == [WRAP.format(tpd=12, m=180, day=2160, start="07:00",
                                                              what=EARLIER + REPEAT, times=times)]


@pytest.mark.parametrize("tpd, minutes, start, what, times", [
    (12, 121, 0, "", "00:00, 02:01, 04:02, 06:03, 08:04, 10:05, 12:06, 14:07, 16:08, 18:09, 20:10, 22:11"),
    (12, 121, 7, EARLIER, "07:00, 09:01, 11:02, 13:03, 15:04, 17:05, 19:06, 21:07, 23:08, 01:09, 03:10, 05:11"),
    (2, 1000, 7, "", "07:00, 23:40"),
    (3, 1000, 7, EARLIER, "07:00, 23:40, 16:20"),
    # A tick of a day or more: past midnight but not earlier, or the same time again.
    (2, 1500, 0, "", "00:00, 01:00"),
    (3, 1500, 0, "", "00:00, 01:00, 02:00"),
    (2, 2000, 0, "", "00:00, 09:20"),
    (2, 1440, 0, "; within a day, some times repeat", "00:00, 00:00"),
], ids=["12x121min-at0", "12x121min-at7", "2x1000min-at7", "3x1000min-at7", "2x1500min-at0", "3x1500min-at0",
        "2x2000min-at0", "2x1440min-at0"])
def test_config_warnings_clock_wrap_says_only_what_the_times_show(smoke_dict, tpd, minutes, start, what, times):
    smoke_dict["measurement"]["individual"]["esm_affect"] = "daily"  # twice_daily warns in a short day
    # Past 24 hours a day always runs past midnight; its ticks show earlier times only when one
    # starts after midnight, and times repeat only when two ticks are 24 hours apart.
    smoke_dict.update(ticks_per_day=tpd, tick_minutes=minutes, start_hour=start)
    smoke_dict["shocks"][0]["tick"] = 0
    _no_meetings_or_work(smoke_dict)
    assert config_warnings(build(smoke_dict)) == [WRAP.format(tpd=tpd, m=minutes, day=tpd * minutes,
                                                              start=f"{start:02d}:00", what=what, times=times)]


@pytest.mark.parametrize("tpd, minutes, warns", [(10, 144, False), (11, 131, True), (1, 1440, False), (1, 1441, True)])
def test_config_warnings_clock_wrap_boundary_is_exact(smoke_dict, tpd, minutes, warns):
    smoke_dict["measurement"]["individual"]["esm_affect"] = "daily"  # twice_daily warns in a short day
    smoke_dict.update(ticks_per_day=tpd, tick_minutes=minutes, start_hour=0)
    smoke_dict["shocks"][0]["tick"] = 0
    _no_meetings_or_work(smoke_dict)
    warnings = config_warnings(build(smoke_dict))
    assert len(warnings) == warns
    if warns:
        assert warnings[0].startswith(f"ticks_per_day x tick_minutes is {tpd} x {minutes} = {tpd * minutes} minutes")


@pytest.mark.parametrize("start, warns", [(9, False), (10, True)])
def test_config_warnings_day_past_midnight(smoke_dict, start, warns):
    smoke_dict["start_hour"] = start  # 8 ticks of 120 minutes: the last at start + 14 h
    times = ", ".join(f"{(start + 2 * k) % 24:02d}:00" for k in range(8))
    expected = [MIDNIGHT.format(h=start, tpd=8, m=120, times=times)] if warns else []
    assert config_warnings(build(smoke_dict)) == expected
    if warns:
        assert times.endswith("22:00, 00:00")


def test_config_warnings_long_days_show_their_first_and_last_times(smoke_dict):
    smoke_dict.update(ticks_per_day=30, tick_minutes=60, start_hour=6)
    times = "06:00, 07:00, 08:00, 09:00, 10:00, 11:00, ..., 06:00, 07:00, 08:00, 09:00, 10:00, 11:00"
    assert config_warnings(build(smoke_dict)) == [WRAP.format(tpd=30, m=60, day=1800, start="06:00",
                                                              what=EARLIER + REPEAT, times=times)]


def test_config_warnings_clock_first_then_measurements(smoke_dict):
    smoke_dict.update(ticks_per_day=12, tick_minutes=180)
    smoke_dict["shocks"][0]["day"] = 1
    warnings = config_warnings(build(smoke_dict))
    assert [w.split(" ", 1)[0] for w in warnings] == ["ticks_per_day", "measurement.attitude_probes[trust].schedule:"]


def test_config_warnings_never_reject_a_config(smoke_dict):
    smoke_dict.update(ticks_per_day=12, tick_minutes=180)
    smoke_dict["shocks"] = []
    cfg = build(smoke_dict)  # still a valid config
    assert len(config_warnings(cfg)) == 2


def test_config_warnings_of_the_example_configs():
    from pathlib import Path

    configs = Path(__file__).parent.parent / "configs"
    warned = {p.stem: config_warnings(load_config(p)) for p in sorted(configs.glob("*.yaml"))}
    tail = "pre_post, but there is no shock, " + NO_PRE.format(days=10)
    assert {k: v for k, v in warned.items() if v} == {"baseline": [
        f"measurement.individual.bfi2s: {tail}",
        f"measurement.individual.mems: {tail}",
        f"measurement.group.perceived_support: {tail}",
        f"measurement.group.sociometric: {tail}",
    ]}


def test_config_warnings_put_the_clock_first_across_conditions(smoke_dict):
    smoke_dict["factors"] = {"shocks[0].day": [1, 2], "tick_minutes": [120, 180]}
    warnings = config_warnings(build(smoke_dict))  # the first condition has only a pre_post warning
    assert [w.split(" ", 1)[0] for w in warnings] == ["start_hour", "measurement.attitude_probes[trust].schedule:"]
    assert warnings[0].endswith("04:00 (conditions 'day=1,tick_minutes=180', 'day=2,tick_minutes=180')")
    assert warnings[1].endswith("(conditions 'day=1,tick_minutes=120', 'day=1,tick_minutes=180')")


def test_config_warnings_names_an_individual_instrument_the_group_one_replaces(smoke_dict):
    # The run keys instruments by name, the group schedule replacing the individual one, so only
    # the schedule it uses is judged.
    smoke_dict["shocks"][0]["day"] = 1
    smoke_dict["measurement"] = {"individual": {"swls": "pre_post"}, "group": {"swls": "daily"}}
    shadowed = ("measurement.individual.swls: swls is also in measurement.group, and the run measures it once, "
                "on the group schedule ({group}); this schedule ({individual}) is ignored")
    assert config_warnings(build(smoke_dict)) == [shadowed.format(group="daily", individual="pre_post")]
    smoke_dict["measurement"] = {"individual": {"swls": "daily"}, "group": {"swls": "pre_post"}}
    assert config_warnings(build(smoke_dict)) == [
        shadowed.format(group="pre_post", individual="daily"),
        "measurement.group.swls: pre_post, but the first shock is on day 1, " + NO_PRE.format(days=2)]


def test_config_warnings_name_each_condition_once(smoke_dict):
    # Two groups may share a name, and then share a message; each condition is named once.
    smoke_dict["structure"]["groups"].append(dict(smoke_dict["structure"]["groups"][0]))
    _garden(smoke_dict, meeting_tick=0)
    smoke_dict["structure"]["groups"][1]["meeting_tick"] = 7
    smoke_dict["structure"]["groups"].append(dict(smoke_dict["structure"]["groups"][0]))
    smoke_dict["factors"] = {"days": [2, 3]}
    assert config_warnings(build(smoke_dict)) == [
        AT_HOME.format(t=0, which="first", time="07:00", need=UP_TO_6) + " (conditions 'days=2', 'days=3')",
        AT_HOME.format(t=7, which="last", time="21:00", need=UP_TO_6) + " (conditions 'days=2', 'days=3')",
    ]


def test_config_warnings_quote_condition_names_that_hold_commas(smoke_dict):
    smoke_dict["shocks"] = []
    smoke_dict["factors"] = {"days": [2], "logic": ["minimal", "esa"]}
    [warning] = config_warnings(build(smoke_dict))
    assert warning.endswith(" (conditions 'days=2,logic=minimal', 'days=2,logic=esa')")


# --- config_warnings: structure, sociometric and shock settings that can never take effect ------

def _garden(smoke_dict, **fields):
    """The smoke config's one group (Garden Club, Monday and Tuesday) with `fields` set (None removes)."""
    group = smoke_dict["structure"]["groups"][0]
    for key, value in fields.items():
        if value is None:
            group.pop(key, None)
        else:
            group[key] = value
    return smoke_dict


AT_HOME = ("structure.groups[Garden Club].meeting_tick: {t} is the {which} tick of the day, when the schedule "
           "sends agents home, so the meeting never happens, though its members are told it meets on Monday, "
           "Tuesday at {time}; a meeting needs {need}")
OUTSIDE = ("structure.groups[Garden Club].meeting_tick: {t} is outside the day's ticks 0..{last}, so the meeting "
           "never happens, though its members are told it meets on Monday, Tuesday at {time}; a meeting needs "
           "{need}")
UP_TO_6 = "a tick in 1..6"


@pytest.mark.parametrize("tpd", [8, 5, 3])
def test_config_warnings_none_for_a_meeting_tick_left_out(smoke_dict, tpd):
    smoke_dict["measurement"]["individual"]["esm_affect"] = "daily"  # twice_daily warns in a short day
    # Left out, the group meets at ticks_per_day - 2, the last tick before home (`build_structure`).
    smoke_dict["ticks_per_day"] = tpd
    _garden(smoke_dict, meeting_tick=None)
    assert config_warnings(build(smoke_dict)) == []


def test_config_warnings_meeting_tick_0_given(smoke_dict):
    _garden(smoke_dict, meeting_tick=0)
    assert config_warnings(build(smoke_dict)) == [AT_HOME.format(t=0, which="first", time="07:00", need=UP_TO_6)]


def test_a_meeting_tick_left_out_is_resolved_per_condition_and_saved_as_null(smoke_dict):
    # A factor over ticks_per_day must give each condition its own default, so the config keeps
    # None (config.resolved.yaml: null) and the run's structure resolves it (`build_structure`).
    import yaml

    from llm_island.config import config_identity, resolved_config_yaml

    _garden(smoke_dict, meeting_tick=None)
    smoke_dict["factors"] = {"ticks_per_day": [8, 5]}
    for c in expand_conditions(build(smoke_dict)):
        assert c.config.structure.groups[0].meeting_tick is None
        saved = yaml.safe_load(resolved_config_yaml(c.config))
        assert saved["structure"]["groups"][0]["meeting_tick"] is None
        # A run saved when the default was 0 is not the same config: its meetings never happened.
        old = yaml.safe_load(resolved_config_yaml(c.config))
        old["structure"]["groups"][0]["meeting_tick"] = 0
        assert config_identity(old) != config_identity(saved)


@pytest.mark.parametrize("tick, warning", [
    (7, AT_HOME.format(t=7, which="last", time="21:00", need=UP_TO_6)),
    (8, OUTSIDE.format(t=8, last=7, time="07:00", need=UP_TO_6)),
    (11, OUTSIDE.format(t=11, last=7, time="13:00", need=UP_TO_6)),
    (-1, OUTSIDE.format(t=-1, last=7, time="21:00", need=UP_TO_6)),
    (1, None), (6, None),  # the first and the last tick a meeting can use
], ids=["tick7-at-home", "tick8-outside", "tick11-outside", "tick-1-outside", "tick1-ok", "tick6-ok"])
def test_config_warnings_meeting_tick_agents_spend_at_home_or_never_reach(smoke_dict, tick, warning):
    _garden(smoke_dict, meeting_tick=tick)
    assert config_warnings(build(smoke_dict)) == ([warning] if warning else [])


@pytest.mark.parametrize("tpd, tick, which", [
    (2, 1, "last"), (1, 0, "only"),
    (2, None, "first"), (1, None, "only"),  # left out: no tick before home, so tick 0
])
def test_config_warnings_meeting_tick_in_a_day_with_no_tick_free(smoke_dict, tpd, tick, which):
    smoke_dict["measurement"]["individual"]["esm_affect"] = "daily"  # twice_daily warns in a short day
    smoke_dict["ticks_per_day"] = tpd
    smoke_dict["structure"]["workplaces"][0]["workdays"] = []  # no work warning
    _garden(smoke_dict, meeting_tick=tick)
    time = "09:00" if tick else "07:00"
    what = f"{tick} is" if tick is not None else "left out, it is 0,"
    assert config_warnings(build(smoke_dict)) == [
        (f"structure.groups[Garden Club].meeting_tick: {what} the {which} tick of the day, when the schedule "
         f"sends agents home, so the meeting never happens, though its members are told it meets on Monday, "
         f"Tuesday at {time}; with ticks_per_day {tpd} no tick can hold a meeting "
         "(the schedule sends agents home at the first and last tick of each day): a meeting needs ticks_per_day "
         "of at least 3")]


def test_config_warnings_meeting_tick_of_a_group_without_meeting_days(smoke_dict):
    # Members are not told of meetings, and none is scheduled: nothing to warn about.
    _garden(smoke_dict, meeting_days=None, meeting_tick=None)
    assert config_warnings(build(smoke_dict)) == []


@pytest.mark.parametrize("days, warning", [
    ([9], ("entries [9] are outside 0..6 (0 is Monday, 6 is Sunday) and never match a day, so the meeting never "
           "happens on them, though its members are told it meets on Wednesday")),
    ([0, -1, 7], ("entries [-1, 7] are outside 0..6 (0 is Monday, 6 is Sunday) and never match a day, so the "
                  "meeting never happens on them, though its members are told it meets on Sunday, Monday")),
    ([6], None), ([0, 6], None),
], ids=["day9-outside", "day-1-and-7-outside", "day6-ok", "days0-and-6-ok"])
def test_config_warnings_meeting_days_outside_the_week(smoke_dict, days, warning):
    _garden(smoke_dict, meeting_days=days)
    expected = [f"structure.groups[Garden Club].meeting_days: {warning}"] if warning else []
    assert config_warnings(build(smoke_dict)) == expected


@pytest.mark.parametrize("days, warning", [
    ([-1, 12], ("entries [-1, 12] are outside 0..6 (0 is Monday, 6 is Sunday) and never match a day, so the "
                "schedule never sends members to work on them")),
    ([6, 7], ("entries [7] are outside 0..6 (0 is Monday, 6 is Sunday) and never match a day, so the schedule "
              "never sends members to work on them")),
    ([6], None), ([0, 1, 2, 3, 4, 5, 6], None), ([], None),
], ids=["day-1-and-12-outside", "day7-outside", "day6-ok", "whole-week-ok", "no-days-ok"])
def test_config_warnings_workdays_outside_the_week(smoke_dict, days, warning):
    smoke_dict["structure"]["workplaces"][0]["workdays"] = days
    expected = [f"structure.workplaces[Island Shop].workdays: {warning}"] if warning else []
    assert config_warnings(build(smoke_dict)) == expected


NO_WORK = ("{where}: with ticks_per_day {tpd} each tick is the first or the last of the day, when the schedule "
           "sends agents home, so it never sends members to work (work is at ticks 1..4 of a workday)")


@pytest.mark.parametrize("tpd, warns", [(1, True), (2, True), (3, False)])
def test_config_warnings_work_never_happens_in_a_day_of_at_most_2_ticks(smoke_dict, tpd, warns):
    smoke_dict["measurement"]["individual"]["esm_affect"] = "daily"  # twice_daily warns in a short day
    smoke_dict["ticks_per_day"] = tpd
    smoke_dict["shocks"][0]["tick"] = 0
    _garden(smoke_dict, meeting_days=None)
    expected = [NO_WORK.format(where="structure.workplaces[Island Shop]", tpd=tpd)] if warns else []
    assert config_warnings(build(smoke_dict)) == expected


BUILT_IN = 'structure.{kind} (built-in default "{name}")'
BUILT_IN_AT_HOME = ("{where}.meeting_tick: {t} is the last tick of the day, when the schedule sends agents home, "
                    "so the meeting never happens, though its members are told it meets on {day} at {time}; a "
                    "meeting needs a tick in 1..{hi}; give structure.groups to set it")
BUILT_IN_OUTSIDE = ("{where}.meeting_tick: {t} is outside the day's ticks 0..{last}, so the meeting never happens, "
                    "though its members are told it meets on {day} at {time}; {fix}")
NEEDS_3 = ("with ticks_per_day {tpd} no tick can hold a meeting (the schedule sends agents home at the first and "
           "last tick of each day): a meeting needs ticks_per_day of at least 3")
GARDEN = BUILT_IN.format(kind="groups", name="Community Garden Club")
NEIGHBOURS = BUILT_IN.format(kind="groups", name="Neighbourhood Association")


def test_config_warnings_built_in_groups_that_never_meet(smoke_dict):
    del smoke_dict["structure"]["groups"]  # the built-in groups meet at ticks 3 and 6
    smoke_dict["ticks_per_day"] = 4
    smoke_dict["shocks"][0]["tick"] = 0
    assert config_warnings(build(smoke_dict)) == [
        BUILT_IN_AT_HOME.format(where=GARDEN, t=3, day="Saturday", time="13:00", hi=2),
        BUILT_IN_OUTSIDE.format(where=NEIGHBOURS, t=6, last=3, day="Wednesday", time="11:00",
                                fix="a meeting needs a tick in 1..2; give structure.groups to set it"),
    ]
    smoke_dict["ticks_per_day"] = 7  # the Neighbourhood Association's tick 6 is the last
    assert config_warnings(build(smoke_dict)) == [
        BUILT_IN_AT_HOME.format(where=NEIGHBOURS, t=6, day="Wednesday", time="19:00", hi=5)]
    smoke_dict["ticks_per_day"] = 8
    assert config_warnings(build(smoke_dict)) == []


def test_config_warnings_built_in_groups_in_a_day_with_no_tick_free(smoke_dict):
    smoke_dict["measurement"]["individual"]["esm_affect"] = "daily"  # twice_daily warns in a short day
    # No meeting_tick works in a day of 2 ticks, so giving structure.groups would not help.
    del smoke_dict["structure"]["groups"]
    smoke_dict["structure"]["workplaces"][0]["workdays"] = []  # no work warning
    smoke_dict["ticks_per_day"] = 2
    smoke_dict["shocks"][0]["tick"] = 0
    assert config_warnings(build(smoke_dict)) == [
        BUILT_IN_OUTSIDE.format(where=GARDEN, t=3, last=1, day="Saturday", time="09:00", fix=NEEDS_3.format(tpd=2)),
        BUILT_IN_OUTSIDE.format(where=NEIGHBOURS, t=6, last=1, day="Wednesday", time="07:00",
                                fix=NEEDS_3.format(tpd=2)),
    ]


def test_config_warnings_built_in_workplaces_where_no_one_works(smoke_dict):
    smoke_dict["measurement"]["individual"]["esm_affect"] = "daily"  # twice_daily warns in a short day
    smoke_dict["structure"] = {"groups": smoke_dict["structure"]["groups"]}
    _garden(smoke_dict, meeting_days=None)
    smoke_dict["ticks_per_day"] = 2
    smoke_dict["shocks"][0]["tick"] = 0
    assert config_warnings(build(smoke_dict)) == [
        NO_WORK.format(where=BUILT_IN.format(kind="workplaces", name=name), tpd=2)
        for name in ("Harbour Logistics", "Island Clinic", "Island Market Co-op")]


EMPTY_GROUPS = ("structure.groups: an empty list means the built-in defaults, not none: the run has the groups "
                '"Community Garden Club" and "Neighbourhood Association"')
EMPTY_WORKPLACES = ("structure.workplaces: an empty list means the built-in defaults, not none: the run has the "
                    'workplaces "Harbour Logistics", "Island Clinic" and "Island Market Co-op"')


def test_config_warnings_an_explicit_empty_list_gives_the_built_in_defaults(smoke_dict):
    smoke_dict["structure"].update(workplaces=[], groups=[])
    assert config_warnings(build(smoke_dict)) == [EMPTY_WORKPLACES, EMPTY_GROUPS]
    del smoke_dict["structure"]["workplaces"]  # omitted: the defaults, as asked for
    assert config_warnings(build(smoke_dict)) == [EMPTY_GROUPS]
    del smoke_dict["structure"]["groups"]
    assert config_warnings(build(smoke_dict)) == []
    del smoke_dict["structure"]
    assert config_warnings(build(smoke_dict)) == []


def test_config_warnings_an_explicit_empty_list_as_a_factor_level(smoke_dict):
    garden = smoke_dict["structure"]["groups"]
    smoke_dict["factors"] = {"structure.groups": [[], garden]}
    conds = expand_conditions(build(smoke_dict))
    assert config_warnings(build(smoke_dict)) == [f"{EMPTY_GROUPS} (condition {conds[0].name!r})"]
    # Explicit in the base config, replaced by a factor in one condition.
    smoke_dict["structure"]["groups"] = []
    smoke_dict["factors"] = {"days": [2, 3], "structure.groups": [garden, []]}
    names = [c.name for c in expand_conditions(build(smoke_dict))]
    assert config_warnings(build(smoke_dict)) == [f"{EMPTY_GROUPS} (conditions {names[1]!r}, {names[3]!r})"]


def test_config_warnings_an_explicit_empty_list_in_a_structure_factor(smoke_dict):
    smoke_dict["structure"]["groups"] = []  # replaced in both conditions by the factor
    groups_only = {"groups": []}  # workplaces omitted: the defaults, as asked for
    smoke_dict["factors"] = {"structure": [groups_only, {"workplaces": [], "groups": [{"name": "G", "size": 2}]}]}
    names = [c.name for c in expand_conditions(build(smoke_dict))]
    assert config_warnings(build(smoke_dict)) == [f"{EMPTY_GROUPS} (condition {names[0]!r})",
                                                  f"{EMPTY_WORKPLACES} (condition {names[1]!r})"]


def test_config_warnings_follow_each_conditions_ticks_per_day(smoke_dict):
    smoke_dict["measurement"]["individual"]["esm_affect"] = "daily"  # twice_daily warns in a short day
    smoke_dict["shocks"][0]["tick"] = 0
    smoke_dict["factors"] = {"ticks_per_day": [4, 8, 3]}
    assert config_warnings(build(smoke_dict)) == [
        AT_HOME.format(t=3, which="last", time="13:00", need="a tick in 1..2") + " (condition 'ticks_per_day=4')",
        OUTSIDE.format(t=3, last=2, time="07:00", need="tick 1") + " (condition 'ticks_per_day=3')",
    ]


SOCIO = "measurement.group.sociometric, daily"


@pytest.mark.parametrize("k, cap, warning", [
    (5, 0, (f"measurement.sociometric_max_targets: 0, so no agent has anyone to rate: sociometric ({SOCIO}) "
            "records nothing")),
    (0, -1, (f"measurement.sociometric_max_targets: -1, so no agent has anyone to rate: sociometric ({SOCIO}) "
             "records nothing")),
    (0, 10, (f"measurement.sociometric_k: 0, so sociometric ({SOCIO}) rates no one for being familiar: each "
             "agent rates only fellow members of its household, workplace and groups, at most 10")),
    (-2, 3, (f"measurement.sociometric_k: -2 is negative, so sociometric ({SOCIO}) does not rate the most "
             "familiar agents: each agent rates everyone it is familiar with but the 2 least familiar, then "
             "fellow members of its household, workplace and groups, at most 3 in all")),
    (1, 1, None),
], ids=["cap0", "cap-1", "k0", "k-2", "k1-cap1-ok"])
def test_config_warnings_sociometric_settings(smoke_dict, k, cap, warning):
    smoke_dict["measurement"].update(sociometric_k=k, sociometric_max_targets=cap)
    assert config_warnings(build(smoke_dict)) == ([warning] if warning else [])


def test_config_warnings_sociometric_settings_follow_the_instruments_level(smoke_dict, monkeypatch):
    # The run picks targets for every dyadic instrument (`inst.level == "dyadic"`), not by name.
    import dataclasses

    from llm_island.measures.instruments import Instrument

    real = Instrument.load.__func__
    level = {"sociometric": "group", "cohesion": "dyadic"}

    def load(cls, name):
        inst = real(cls, name)
        return dataclasses.replace(inst, level=level.get(name, inst.level))

    monkeypatch.setattr(Instrument, "load", classmethod(load))
    smoke_dict["measurement"]["sociometric_max_targets"] = 0
    assert config_warnings(build(smoke_dict)) == [
        ("measurement.sociometric_max_targets: 0, so no agent has anyone to rate: cohesion "
         "(measurement.group.cohesion, daily) records nothing")]
    level["sociometric"] = "dyadic"  # both: one warning names both
    assert config_warnings(build(smoke_dict)) == [
        ("measurement.sociometric_max_targets: 0, so no agent has anyone to rate: cohesion "
         "(measurement.group.cohesion, daily) and sociometric (measurement.group.sociometric, daily) record "
         "nothing")]


def test_config_warnings_sociometric_settings_only_when_it_is_measured(smoke_dict):
    smoke_dict["measurement"].update(sociometric_k=0, sociometric_max_targets=0)
    del smoke_dict["measurement"]["group"]["sociometric"]
    assert config_warnings(build(smoke_dict)) == []
    smoke_dict["measurement"]["individual"]["sociometric"] = [2]  # its level is dyadic, whatever the section
    assert config_warnings(build(smoke_dict)) == [
        ("measurement.sociometric_max_targets: 0, so no agent has anyone to rate: sociometric "
         "(measurement.individual.sociometric, [2]) records nothing")]


def _mugging(smoke_dict, targets, **shock):
    smoke_dict["shocks"].append({"type": "mugging", "day": 2, "targets": targets, **shock})
    return smoke_dict


NOBODY = "shocks[1].targets: {why}, so the {type} shock on day 2 targets nobody: {what}"


@pytest.mark.parametrize("targets, why", [
    ({"agents": []}, "agents is []"),
    ({"fraction": 0}, "fraction 0 of 6 agents rounds to 0"),
    ({"fraction": 0.05}, "fraction 0.05 of 6 agents rounds to 0"),
    ({"fraction": 0.08}, "fraction 0.08 of 6 agents rounds to 0"),  # round(0.48)
    ({"agents": ["a01"], "fraction": 0.5}, "fraction 0.5 of 1 agent rounds to 0"),  # round half to even
    ({"exclude": ["a00", "a01", "a02", "a03", "a04", "a05"]}, "exclude lists every agent"),
    ({"agents": ["a01", "a02"], "exclude": ["a02", "a01"]}, "exclude lists every agent in agents"),
    ({"exclude": ["a00", "a01", "a02", "a03"], "fraction": 0.2}, "fraction 0.2 of 2 agents rounds to 0"),
    ({"fraction": "0.05"}, "fraction 0.05 of 6 agents rounds to 0"),  # text, read as a number as the run does
])
def test_config_warnings_a_shock_that_targets_nobody(smoke_dict, targets, why):
    _mugging(smoke_dict, targets)
    assert config_warnings(build(smoke_dict)) == [NOBODY.format(why=why, type="mugging", what="nobody is mugged")]


@pytest.mark.parametrize("targets", [
    {"fraction": 0.09},  # round(0.54) = 1
    {"agents": ["a01"], "fraction": 0.6},
    {"agents": ["a01", "a02"], "fraction": 0.5},  # round(1.0)
    {"exclude": ["a00", "a01", "a02", "a03", "a04"]},
    {"agents": ["a01", "a02"], "exclude": ["a01"]},
    {"fraction": 1}, {}, {"scope": {"kind": "group", "id": "g00"}},
])
def test_config_warnings_a_shock_that_targets_someone(smoke_dict, targets):
    _mugging(smoke_dict, targets)
    assert config_warnings(build(smoke_dict)) == []


@pytest.mark.parametrize("type, params, what", [
    ("job_loss", {}, "nobody is laid off"),
    ("resource_scarcity", {"resource": "food", "quantity": 5}, "the resource still changes, but nobody is told"),
    ("resource_scarcity", {"resource": "food", "regen_per_day": 0}, "the resource still changes, but nobody is told"),
    ("resource_scarcity", {"resource": "food"}, "nothing changes, and nobody is told"),  # sets nothing
    ("resource_scarcity", {"resource": "food", "quantity": None}, "nothing changes, and nobody is told"),
    ("rumour", {"claim": "x"}, "nobody hears the rumour"),
    ("exclusion", {"agent": "a00", "scope": {"kind": "group", "id": "g00"}},
     "the agent is still excluded, but no other member is told"),
    ("leader_change", {"agent": "a00", "scope": {"kind": "group", "id": "g00"}},
     "the leader still changes, but nobody is told"),
    ("betrayal", {"agent": "a00", "resource": "food", "amount": 1},
     "the resource is still taken, but nobody finds out"),
    ("custom", {"text": "x"}, "nobody is told"),
    ("custom", {"text": "x", "effects": [{"op": "set_param", "resource": "food", "quantity": 1}]},
     "nobody is told, though its effects still apply"),
])
def test_config_warnings_say_what_a_shock_that_targets_nobody_still_does(smoke_dict, type, params, what):
    smoke_dict["shocks"].append({"type": type, "day": 2, "targets": {"agents": []}, "params": params})
    assert config_warnings(build(smoke_dict)) == [NOBODY.format(why="agents is []", type=type, what=what)]


def test_config_warnings_a_shock_fraction_of_a_pool_known_only_at_run_time(smoke_dict):
    # job_loss draws from the employed and exclusion from the scope's members: the run decides
    # who they are, so only the whole population bounds the pool ("at most"), and a fraction
    # that rounds to 0 only for the smaller pool is not warned about.
    smoke_dict["shocks"].append({"type": "job_loss", "day": 2, "targets": {"fraction": 0.08}})
    smoke_dict["shocks"].append({"type": "job_loss", "day": 2, "targets": {"fraction": 0.1}})  # 1 of 6, 0 of 3
    smoke_dict["shocks"].append({"type": "mugging", "day": 2,
                                 "targets": {"scope": {"kind": "group", "id": "g00"}, "fraction": 0.05}})
    # job_loss keeps only the employed of the agents named.
    smoke_dict["shocks"].append({"type": "job_loss", "day": 2, "targets": {"agents": ["a01", "a02"], "fraction": 0.2}})
    assert config_warnings(build(smoke_dict)) == [
        NOBODY.format(why="fraction 0.08 of at most 6 agents rounds to 0", type="job_loss",
                      what="nobody is laid off"),
        ("shocks[3].targets: fraction 0.05 of at most 6 agents rounds to 0, so the mugging shock on day 2 targets "
         "nobody: nobody is mugged"),
        ("shocks[4].targets: fraction 0.2 of at most 2 agents rounds to 0, so the job_loss shock on day 2 targets "
         "nobody: nobody is laid off")]


def test_config_warnings_a_shock_fraction_per_condition_population(smoke_dict):
    _mugging(smoke_dict, {"fraction": 0.1})
    smoke_dict["population"]["mix"] = [{"fraction": 1.0, "model": "mock", "logic": "minimal"}]
    smoke_dict["structure"]["groups"][0]["size"] = 2
    smoke_dict["structure"]["workplaces"][0]["size"] = 2
    smoke_dict["factors"] = {"population.size": [4, 5, 20]}  # 0.4 and 0.5 round to 0, 2.0 to 2
    assert config_warnings(build(smoke_dict)) == [
        NOBODY.format(why="fraction 0.1 of 4 agents rounds to 0", type="mugging", what="nobody is mugged")
        + " (condition 'size=4')",
        NOBODY.format(why="fraction 0.1 of 5 agents rounds to 0", type="mugging", what="nobody is mugged")
        + " (condition 'size=5')",
    ]


@pytest.mark.parametrize("targets", [
    {"exclude": [["a01"]]}, {"exclude": [{"a": 1}]}, {"agents": [["a01"]], "fraction": 0},
    {"agents": [1, 2]}, {"agents": None}, {"exclude": "a01"}, {"fraction": "half"}, {"fraction": [0]},
    {"agents": None, "fraction": 0.01},  # null is not "omitted": validation rejects it
])
def test_config_warnings_never_raise_on_targets_that_fail_validation(smoke_dict, targets):
    # The run's checks (`validate_run_config`) reject these with a ConfigError; the warnings,
    # which may be asked for first, say nothing about them rather than raise.
    _mugging(smoke_dict, targets)
    assert config_warnings(build(smoke_dict)) == []


def test_config_warnings_planted_agent_ids_count_for_exclude(smoke_dict):
    smoke_dict["population"]["personas"] = [{"id": "zed"}]
    _mugging(smoke_dict, {"exclude": ["a01", "a02", "a03", "a04", "a05"]})
    assert config_warnings(build(smoke_dict)) == []  # zed (in a00's place) is left
    smoke_dict["shocks"][1]["targets"]["exclude"].append("zed")
    assert config_warnings(build(smoke_dict)) == [
        NOBODY.format(why="exclude lists every agent", type="mugging", what="nobody is mugged")]


UNTOLD = ("rumours: nobody is told these; the tone rater may recognise them in what agents say. Use a rumour "
          "shock to spread one")


def test_config_warnings_top_level_rumours_are_told_to_nobody(smoke_dict):
    # The run only registers them with the tone rater (`GameMaster`); a rumour shock also tells its targets.
    smoke_dict["rumours"] = [{"id": "r1", "claim": "the well is dry"}, {"id": "r2", "claim": "the mayor lies"}]
    assert config_warnings(build(smoke_dict)) == [UNTOLD]


@pytest.mark.parametrize("rumours", [None, []])
def test_config_warnings_no_rumours_warning_without_top_level_rumours(smoke_dict, rumours):
    if rumours is not None:
        smoke_dict["rumours"] = rumours
    smoke_dict["shocks"].append({"type": "rumour", "day": 2, "params": {"claim": "x", "id": "r1"}})
    assert config_warnings(build(smoke_dict)) == []


def test_config_warnings_top_level_rumours_from_a_factor_name_their_condition(smoke_dict):
    smoke_dict["factors"] = {"rumours": [[], [{"id": "r1", "claim": "x"}]]}
    conds = expand_conditions(build(smoke_dict))
    assert config_warnings(build(smoke_dict)) == [UNTOLD + f" (condition {conds[1].name!r})"]


TWICE = "{path}: twice_daily with ticks_per_day {tpd} measures {at}"


@pytest.mark.parametrize("tpd, at", [
    (1, "once a day, at tick 0 (the last tick), not also at mid-day"),
    (2, "at ticks 0 and 1: the first is tick 0, not mid-day"),
    (3, "at ticks 0 and 2: the first is tick 0, not mid-day"),
])
def test_config_warnings_twice_daily_in_a_short_day(smoke_dict, tpd, at):
    # `due_instruments` measures twice_daily at ticks ticks_per_day // 2 - 1 and the last.
    smoke_dict["ticks_per_day"] = tpd
    smoke_dict["shocks"][0]["tick"] = 0
    smoke_dict["structure"]["groups"][0].pop("meeting_tick")  # no meeting warnings
    smoke_dict["structure"]["workplaces"] = [{"name": "Island Shop", "size": 3, "workdays": []}]
    smoke_dict["measurement"]["attitude_probes"].append(
        {"id": "fair", "question": "Fair?", "scale": [1, 5], "schedule": "twice_daily"})
    smoke_dict["measurement"]["group"]["belonging"] = "twice_daily"
    assert [w for w in config_warnings(build(smoke_dict)) if "twice_daily" in w] == [
        TWICE.format(path=path, tpd=tpd, at=at) for path in (
            "measurement.individual.esm_affect", "measurement.group.belonging",
            "measurement.attitude_probes[fair].schedule")]


@pytest.mark.parametrize("tpd", [4, 5, 8])
def test_config_warnings_no_twice_daily_warning_from_4_ticks(smoke_dict, tpd):
    smoke_dict["ticks_per_day"] = tpd
    assert not [w for w in config_warnings(build(smoke_dict)) if "twice_daily" in w]


def test_config_warnings_twice_daily_ticks_are_those_the_run_measures_at():
    from llm_island.measures.instruments import due_instruments

    for tpd in (1, 2, 3):
        due = [t for t in range(tpd) if due_instruments({"x": "twice_daily"}, 1, t, tpd, None, 5)]
        assert due == {1: [0], 2: [0, 1], 3: [0, 2]}[tpd]


def test_config_warnings_twice_daily_from_a_factor_names_its_condition(smoke_dict):
    smoke_dict["factors"] = {"ticks_per_day": [8, 3]}
    smoke_dict["structure"]["groups"][0]["meeting_tick"] = 1
    smoke_dict["structure"]["workplaces"] = [{"name": "Island Shop", "size": 3, "workdays": []}]
    assert config_warnings(build(smoke_dict)) == [
        TWICE.format(path="measurement.individual.esm_affect", tpd=3, at="at ticks 0 and 2: the first is tick 0, not mid-day")
        + " (condition 'ticks_per_day=3')"]


def test_config_warnings_twice_daily_only_on_the_schedule_the_run_uses(smoke_dict):
    smoke_dict["ticks_per_day"] = 3
    smoke_dict["structure"]["groups"][0]["meeting_tick"] = 1
    smoke_dict["structure"]["workplaces"] = [{"name": "Island Shop", "size": 3, "workdays": []}]
    smoke_dict["measurement"]["group"]["esm_affect"] = "daily"  # replaces the individual schedule
    assert not [w for w in config_warnings(build(smoke_dict)) if "twice_daily with" in w]


SAME_NAME = ("population.personas: {name} is given to {k} personas; the tone rater cannot tell them apart, so "
             "blame, gossip and mentions naming them are dropped")


def test_config_warnings_planted_personas_that_share_a_name(smoke_dict):
    # `rate_conversation` maps a name that two agents share (after strip and lower) to no one.
    smoke_dict["population"]["personas"] = [
        {"name": "Sam Lee"}, {"name": "Ana"}, {"name": " sam lee "}, {}, {"name": "ANA"}, {"name": "SAM LEE"}]
    assert config_warnings(build(smoke_dict)) == [SAME_NAME.format(name='"Sam Lee"', k=3),
                                                  SAME_NAME.format(name='"Ana"', k=2)]
    smoke_dict["population"]["personas"] = [{"name": "  "}, {"name": " "}]  # kept as given (`generate_personas`)
    assert config_warnings(build(smoke_dict)) == [SAME_NAME.format(name='"  "', k=2)]


@pytest.mark.parametrize("personas", [
    [{"name": "Sam Lee"}, {"name": "Sam Leigh"}],
    [{"name": "Sam Lee"}, {}, {"id": "zed"}],  # generated names never repeat a planted one
    [{"name": ""}, {"name": ""}],  # an empty name is generated
])
def test_config_warnings_no_name_warning_without_a_shared_planted_name(smoke_dict, personas):
    smoke_dict["population"]["personas"] = personas
    assert config_warnings(build(smoke_dict)) == []


def test_config_warnings_planted_names_follow_each_conditions_population(smoke_dict):
    smoke_dict["population"]["personas"] = [{"name": "Sam"}, {"name": "Kim"}]
    smoke_dict["factors"] = {"population.personas[1].name": ["Kim", "sam"]}
    assert config_warnings(build(smoke_dict)) == [SAME_NAME.format(name='"Sam"', k=2) + " (condition 'name=sam')"]


def test_config_warnings_order_clock_structure_shocks_measurements(smoke_dict):
    smoke_dict.update(ticks_per_day=3, tick_minutes=600)  # a day of 30 hours; twice_daily at ticks 0 and 2
    smoke_dict["shocks"][0]["day"] = 1
    smoke_dict["measurement"]["sociometric_max_targets"] = 0
    smoke_dict["structure"]["groups"] = []
    _mugging(smoke_dict, {"agents": []})
    smoke_dict["rumours"] = [{"id": "r1", "claim": "x"}]
    smoke_dict["budget"] = {"max_llm_calls": 0}
    smoke_dict["runtime"] = {"concurrency": 2}
    smoke_dict["models"]["local"] = {"backend": "openai_compatible", "model": "m"}
    smoke_dict["population"]["personas"] = [{"name": "Sam"}, {"name": "Sam"}]
    warnings = config_warnings(build(smoke_dict))
    assert [w.split(" ", 1)[0] for w in warnings] == [
        "ticks_per_day", "population.personas:", "structure.groups:", *["structure.groups"] * 2, "shocks[1].targets:", "rumours:",
        "measurement.attitude_probes[trust].schedule:", "measurement.individual.esm_affect:",
        "measurement.sociometric_max_targets:", "budget.max_llm_calls:", "runtime.concurrency:",
        "models.local.base_url"]


def test_target_count_is_the_rounding_select_targets_uses():
    from types import SimpleNamespace

    import numpy as np

    from llm_island.config import target_count
    from llm_island.sim.shocks import select_targets

    world = SimpleNamespace(agents={f"a{i}": None for i in range(6)})  # all select_targets reads without a scope
    for frac in (0, 0.05, 0.08, 0.09, 0.25, 0.5, 0.75, 1):
        picked = select_targets(world, {"fraction": frac}, np.random.default_rng(0))
        assert len(picked) == target_count(frac, 6)
    assert [target_count(0.5, n) for n in (1, 2, 3, 5)] == [0, 1, 2, 2]  # half to even, as round()


# --- model profile checks: errors -------------------------------------------------------------

MODEL_REQUIRED = ("models.{name}.model is required for backend {backend} (the model name the server expects, "
                  "e.g. {example})")
KEY_NOT_SHOWN = ("models.{name}.api_key_env must name an environment variable (letters, digits and _, not "
                 "starting with a digit), not hold the key itself; the value given is not shown")
NETWORK = [("anthropic", "claude-sonnet-5-5"), ("openai_compatible", "gemma-3-27b")]


@pytest.mark.parametrize("backend, example", NETWORK)
def test_a_network_profile_without_model_is_refused(smoke_dict, backend, example):
    """The default model, "mock", is no name a server knows. A factor may give it, so each condition
    is checked."""
    smoke_dict["models"]["remote"] = {"backend": backend, "base_url": "http://localhost:1"}
    cfg = build(smoke_dict)
    with pytest.raises(ConfigError) as e:
        expand_conditions(cfg)
    assert str(e.value) == MODEL_REQUIRED.format(name="remote", backend=backend, example=example)
    smoke_dict["models"]["remote"]["model"] = "m"
    assert expand_conditions(build(smoke_dict))[0].config.models["remote"].model == "m"


@pytest.mark.parametrize("backend", ["mock", "chaos"])
def test_mock_and_chaos_keep_the_mock_model(smoke_dict, backend):
    smoke_dict["models"]["m"] = {"backend": backend}
    [c] = expand_conditions(build(smoke_dict))
    assert c.config.models["m"].model == "mock"


def test_a_model_given_or_left_out_by_a_factor(smoke_dict):
    remote = {"backend": "openai_compatible", "base_url": "http://localhost:1/v1"}
    left_out = MODEL_REQUIRED.format(name="remote", backend="openai_compatible", example="gemma-3-27b")
    smoke_dict["models"]["remote"] = dict(remote)
    smoke_dict["factors"] = {"models.remote.model": ["a", "b"]}
    assert [c.config.models["remote"].model for c in expand_conditions(build(smoke_dict))] == ["a", "b"]
    smoke_dict["factors"] = {"models.remote": [{**remote, "model": "a"}, {"backend": "mock"}]}
    assert len(expand_conditions(build(smoke_dict))) == 2
    smoke_dict["factors"] = {"models.remote": [{**remote, "model": "a"}, remote]}  # one value leaves it out
    with pytest.raises(ConfigError, match=f"^{re.escape(left_out)}$"):
        expand_conditions(build(smoke_dict))
    smoke_dict["models"]["remote"] = {"backend": "mock"}  # a factor makes it a network profile
    smoke_dict["factors"] = {"models.remote.backend": ["mock", "openai_compatible"],
                             "models.remote.base_url": ["http://localhost:1/v1"]}
    with pytest.raises(ConfigError, match=f"^{re.escape(left_out)}$"):
        expand_conditions(build(smoke_dict))
    smoke_dict["models"]["remote"]["model"] = "m"
    assert len(expand_conditions(build(smoke_dict))) == 2


def test_a_saved_resolved_config_validates_with_no_new_error(smoke_dict):
    """config.resolved.yaml always holds `model` (the default too), so it validates as it did."""
    import yaml

    from llm_island.config import config_identity, resolved_config_yaml

    smoke_dict["models"]["remote"] = {"backend": "openai_compatible", "model": "m", "api_key_env": "TEAM_KEY"}
    smoke_dict["models"]["claude"] = {"backend": "anthropic", "model": "c", "base_url": "HTTPS://gw.local"}
    smoke_dict["factors"] = {"models.remote.temperature": [0, 2]}
    for c in expand_conditions(build(smoke_dict)):
        saved = yaml.safe_load(resolved_config_yaml(c.config))
        assert config_identity(saved).valid
        assert [d.config for d in expand_conditions(build(saved))] == [c.config]


@pytest.mark.parametrize("backend", ["anthropic", "openai_compatible"])
@pytest.mark.parametrize("url", ["127.0.0.1:18001/v1", "localhost:8000", "ftp://host/v1", "", " http://x"])
def test_a_base_url_must_be_http_or_https(smoke_dict, backend, url):
    smoke_dict["models"]["remote"] = {"backend": backend, "model": "m", "base_url": url}
    with pytest.raises(ConfigError) as e:
        build(smoke_dict)
    assert str(e.value) == f"models.remote.base_url must start with http:// or https://, got {url!r}"


def test_a_base_url_is_checked_where_it_is_used_and_in_any_case(smoke_dict):
    smoke_dict["models"]["a"] = {"backend": "anthropic", "model": "m", "base_url": "HTTP://gw.local"}
    smoke_dict["models"]["o"] = {"backend": "openai_compatible", "model": "m", "base_url": "Https://x/v1"}
    smoke_dict["models"]["m"] = {"backend": "mock", "base_url": "not used"}
    build(smoke_dict)
    smoke_dict["factors"] = {"models.o.base_url": ["http://x/v1", "x/v1"]}
    with pytest.raises(ConfigError, match=re.escape("models.o.base_url must start with http:// or https://, "
                                                    "got 'x/v1'")):
        expand_conditions(build(smoke_dict))


SECRET = "sk-abc123secretkey"


@pytest.mark.parametrize("backend", ["mock", "anthropic", "openai_compatible"])
@pytest.mark.parametrize("value", [SECRET, "9KEY", "TEAM KEY", "", "KEY\n", "KEY-B"])
def test_api_key_env_must_name_a_variable_and_the_value_is_never_shown(smoke_dict, backend, value):
    smoke_dict["models"]["p"] = {"backend": backend, "model": "m", "api_key_env": value}
    with pytest.raises(ConfigError) as e:
        build(smoke_dict)
    assert str(e.value) == KEY_NOT_SHOWN.format(name="p")


@pytest.mark.parametrize("value", ["TEAM_B_KEY", "_k", "a1", "ANTHROPIC_API_KEY"])
def test_api_key_env_names_are_accepted(smoke_dict, value):
    smoke_dict["models"]["mock"]["api_key_env"] = value
    assert build(smoke_dict).models["mock"].api_key_env == value


def test_api_key_env_from_a_factor_and_in_a_saved_config(smoke_dict):
    from llm_island.config import models_config

    smoke_dict["factors"] = {"models.mock.api_key_env": ["KEY_A", SECRET]}
    with pytest.raises(ConfigError) as e:
        expand_conditions(build(smoke_dict))
    assert str(e.value) == KEY_NOT_SHOWN.format(name="mock")
    del smoke_dict["factors"]
    # A saved config written before the check: refused when the audit builds that profile.
    smoke_dict["models"]["net"] = {"backend": "anthropic", "model": "m", "api_key_env": SECRET}
    with pytest.raises(ConfigError) as e:
        models_config(smoke_dict, "config.resolved.yaml", "net")
    assert str(e.value) == KEY_NOT_SHOWN.format(name="net")
    cfg, note = models_config(smoke_dict, "config.resolved.yaml")  # the instrument profile, mock
    assert set(cfg.models) == {"mock", "net"} and KEY_NOT_SHOWN.format(name="net") in note
    assert SECRET not in note


@pytest.mark.parametrize("factor", [
    {"models.net.api_key_env": [SECRET, SECRET]},  # a repeated condition name
    {"models.net.api_key_env": [SECRET, SECRET.upper()]},  # names that differ only in case
    {"models.net.api_key_env": [SECRET + "/x", "GOOD"]},  # a value shortened in the name
    {"models.net": [{"backend": "mock", "api_key_env": SECRET}] * 2},  # a repeated profile
    {"models": [{"mock": {"backend": "mock"}, "net": {"backend": "mock", "api_key_env": SECRET}}] * 2},
])
def test_a_key_in_a_factor_is_refused_before_any_condition_name_can_show_it(smoke_dict, factor):
    smoke_dict["models"]["net"] = {"backend": "mock", "api_key_env": "GOOD"}
    smoke_dict["factors"] = factor
    with pytest.raises(ConfigError) as e:
        expand_conditions(build(smoke_dict))
    assert str(e.value) == KEY_NOT_SHOWN.format(name="net")


# --- a key pasted anywhere in a config ---------------------------------------------------------

PASTED = "sk-ant-FAKEFAKEFAKEFAKEFAKE0000"
PASTED_ADVICE = "Put the key in an environment variable and name that variable in the profile's api_key_env"


def pasted(path: str, why: str = "sk-ant-") -> str:
    return f"{path} looks like an API key (starts with {why!r}); its value is not shown. {PASTED_ADVICE}"


def pasted_name(path: str, why: str = "sk-ant-") -> str:
    return f"{path} has a key that looks like an API key (starts with {why!r}); it is not shown. {PASTED_ADVICE}"


BODY = "Ab3_x-Yz9" * 4  # 36 characters of [A-Za-z0-9_-]


@pytest.mark.parametrize("prefix", ["sk-ant-", "sk-proj-", "sk-", "AIza", "hf_", "gsk_", "xai-", "ghp_", "gho_",
                                    "github_pat_", "glpat-", "r8_", "pplx-", "AKIA", "xoxb-", "xoxp-", "xoxa-",
                                    "xoxs-", "sk_live_", "rk_live_"])
def test_looks_like_api_key_says_the_prefix_only(prefix):
    from llm_island.config import looks_like_api_key

    assert looks_like_api_key(prefix + BODY) == f"starts with {prefix!r}"


def test_looks_like_api_key_bounds():
    from llm_island.config import looks_like_api_key

    assert looks_like_api_key("sk-ant-" + "a" * 13) == "starts with 'sk-ant-'"  # 20 characters
    assert looks_like_api_key("sk-ant-" + "a" * 12) is None  # 19
    assert looks_like_api_key(f" {PASTED}\n") == "starts with 'sk-ant-'"  # a pasted line's ends
    assert looks_like_api_key("AKIAABCDEFGHIJKLMNOP") == "starts with 'AKIA'"  # an AWS access key id


@pytest.mark.parametrize("text", [
    "claude-sonnet-5-5", "claude-haiku-5-5", "gpt-4o-mini", "gpt-4o-mini-2024-07-18-long-name",
    "meta-llama/Llama-3.3-70B-Instruct", "gemma-3-27b", "sk", "skipper-7b", "skipper-7b-instruct-v2-long",
    "", "A" * 3000, "sk-ant-FAKE FAKEFAKEFAKEFAKE00", "sk-ant-FAKE.FAKEFAKEFAKEFAKE00", "sk-ant-FAKE/FAKEFAKE00000",
    f"my key is {PASTED}", "SK-ANT-FAKEFAKEFAKEFAKEFAKE0000", "akiaabcdefghijklmnop", "xoxz-" + BODY,
    "http://localhost:8000/v1", "ANTHROPIC_API_KEY_FOR_THE_TEAM",
], ids=lambda t: t[:40])
def test_looks_like_api_key_passes_model_names_and_other_text(text):
    from llm_island.config import looks_like_api_key

    assert looks_like_api_key(text) is None


def _paste(d: dict, where: str) -> str:
    """Paste PASTED at `where` in the smoke config `d`; the path the error names."""
    if where == "base_url":
        d["models"]["net"] = {"backend": "openai_compatible", "model": "m", "base_url": PASTED}
        return "models.net.base_url"
    if where == "model":
        d["models"]["net"] = {"backend": "anthropic", "model": PASTED}
        return "models.net.model"
    if where == "api_key_env":
        d["models"]["mock"]["api_key_env"] = PASTED
        return "models.mock.api_key_env"
    if where == "instrument_model":
        d["instrument_model"] = PASTED
        return "instrument_model"
    if where == "mix_model":
        d["population"]["mix"][1]["model"] = PASTED
        return "population.mix[1].model"
    if where == "name":
        d["name"] = PASTED
        return "name"
    if where == "days":
        d["days"] = PASTED
        return "days"
    if where == "rumour":
        d["rumours"] = [{"id": "r1", "claim": PASTED}]
        return "rumours[0].claim"
    if where == "persona":
        d["population"]["personas"] = [{"name": "Ann", "worldview": PASTED}]
        return "population.personas[0].worldview"
    if where == "probe":
        d["measurement"]["attitude_probes"][0]["question"] = PASTED
        return "measurement.attitude_probes[0].question"
    if where == "unknown_key":
        d["notes"] = [PASTED]
        return "notes[0]"
    if where == "factor":
        d["factors"] = {"models.mock.model": [PASTED, "b"]}
        return "factors.models.mock.model[0]"
    if where == "factor_profile":
        d["factors"] = {"models.mock": [{"backend": "mock"}, {"backend": "mock", "model": PASTED}]}
        return "factors.models.mock[1].model"
    raise AssertionError(where)


PASTED_WHERE = ["base_url", "model", "api_key_env", "instrument_model", "mix_model", "name", "days", "rumour",
                "persona", "probe", "unknown_key", "factor", "factor_profile"]


@pytest.mark.parametrize("where", PASTED_WHERE)
def test_a_key_pasted_anywhere_is_refused_and_never_shown(smoke_dict, where):
    path = _paste(smoke_dict, where)
    with pytest.raises(ConfigError) as e:
        build(smoke_dict)
    assert str(e.value) == pasted(path)
    assert "FAKE" not in str(e.value)


@pytest.mark.parametrize("edit, path", [
    (lambda d: d["models"].update({PASTED: {"backend": "mock"}}), "models"),
    (lambda d: d.update({PASTED: 1}), "the config"),
    (lambda d: d.update(factors={PASTED: [1, 2]}), "factors"),
    (lambda d: d.update(factors={"models.mock": [{"backend": "mock", PASTED: 1}]}), "factors.models.mock[0]"),
    (lambda d: d["population"]["mix"][0].update({PASTED: 1}), "population.mix[0]"),
    # A key with other text after a `.`, `:` or space is no key as a whole, but would be shown in the
    # path of any error below it (here a second key), so a mapping key holding one is refused itself.
    (lambda d: d["models"].update({f"{PASTED}.x": {"backend": "mock", "model": PASTED}}), "models"),
    (lambda d: d["models"].update({f"team: {PASTED}": {"backend": "mock"}}), "models"),
], ids=["profile", "top", "factor", "factor_profile", "mix", "key_then_dot", "text_then_key"])
def test_a_key_pasted_as_a_mapping_key_is_refused_and_never_shown(smoke_dict, edit, path):
    edit(smoke_dict)
    with pytest.raises(ConfigError) as e:
        build(smoke_dict)
    assert str(e.value) == pasted_name(path)
    assert "FAKE" not in str(e.value)


def test_a_key_is_refused_before_the_base_url_check_that_shows_its_value(smoke_dict):
    """The base_url check shows the value, which helps with a typo; a key never reaches it."""
    smoke_dict["models"]["net"] = {"backend": "openai_compatible", "model": "m", "base_url": "htp://host/v1"}
    with pytest.raises(ConfigError) as e:
        build(smoke_dict)
    assert str(e.value) == "models.net.base_url must start with http:// or https://, got 'htp://host/v1'"
    smoke_dict["models"]["net"]["base_url"] = PASTED
    with pytest.raises(ConfigError) as e:
        build(smoke_dict)
    assert str(e.value) == pasted("models.net.base_url")


def test_a_key_in_a_config_file_and_the_first_one_is_named(tmp_path, smoke_dict):
    import yaml

    smoke_dict["models"]["net"] = {"backend": "openai_compatible", "model": "m", "base_url": "ghp_" + BODY}
    smoke_dict["rumours"] = [{"id": "r1", "claim": PASTED}]
    path = tmp_path / "pasted.yaml"
    path.write_text(yaml.safe_dump(smoke_dict, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError) as e:
        load_config(path)
    assert str(e.value) == pasted("models.net.base_url", "ghp_")
    assert BODY not in str(e.value)


@pytest.mark.parametrize("text, where", [
    ("models:\n  x: {base_url: KEY\n", "line 3"),  # a flow mapping left open: yaml quotes the line
    ("a: 1\nb: KEY: x\n", "line 2"),  # mapping values are not allowed here
    ("a: !!int KEY\n", None),  # a value YAML cannot build: int() shows it
    ("a: !KEY x\n", None),  # an unknown tag, the key in the tag
], ids=["open-flow", "mapping-value", "int-tag", "tag"])
def test_a_yaml_error_never_quotes_a_key(tmp_path, text, where):
    path = tmp_path / "broken.yaml"
    path.write_text(text.replace("KEY", PASTED), encoding="utf-8")
    with pytest.raises(ConfigError) as e:
        load_config(path)
    message = str(e.value)
    assert "FAKE" not in message and "looks like an API key (starts with 'sk-ant-')" in message, message
    assert where is None or where in message, message
    path.write_text(text.replace("KEY", "plain"), encoding="utf-8")  # without a key: as before
    with pytest.raises(ConfigError) as e:
        load_config(path)
    assert "looks like an API key" not in str(e.value)


def test_a_key_in_a_saved_config_is_refused_by_the_audit_reader_wherever_it_is(smoke_dict):
    """The audit sends shock details (config text) to its model and writes them to report.md, so
    a key anywhere in the saved config is refused, not only in the profile it builds."""
    from llm_island.config import models_config

    for where in ("rumour", "base_url", "persona"):
        d = copy.deepcopy(smoke_dict)
        path = _paste(d, where)
        with pytest.raises(ConfigError) as e:
            models_config(d, "config.resolved.yaml")
        assert str(e.value) == pasted(path)
    smoke_dict["models"]["unused"] = {"backend": "mock", PASTED: 1}  # a mapping key; never built
    with pytest.raises(ConfigError) as e:
        models_config(smoke_dict, "config.resolved.yaml")
    assert str(e.value) == pasted_name("models.unused")


@pytest.mark.parametrize("t", [-0.1, 2.5, 7, 1e9, 2.0000001])
def test_temperature_outside_0_to_2_is_refused(smoke_dict, t):
    smoke_dict["models"]["mock"]["temperature"] = t
    with pytest.raises(ConfigError) as e:
        build(smoke_dict)
    assert str(e.value) == f"models.mock.temperature must be in [0, 2], got {float(t)!r}"


def test_temperature_bounds_are_accepted_and_a_factor_is_checked(smoke_dict):
    for t in (0, 2, 0.8):
        smoke_dict["models"]["mock"]["temperature"] = t
        build(smoke_dict)
    smoke_dict["factors"] = {"models.mock.temperature": [1, 3]}
    with pytest.raises(ConfigError, match=re.escape("models.mock.temperature must be in [0, 2], got 3.0")):
        expand_conditions(build(smoke_dict))


# --- model profile checks: warnings -----------------------------------------------------------

NO_BASE_URL = ("models.{name}.base_url is not set, so openai_compatible sends requests to OPENAI_BASE_URL or else "
               "https://api.openai.com/v1; set base_url for a local or other server")
CHAOS_IGNORED = "models.{name}.chaos is ignored: only backend chaos uses it"


def test_config_warnings_openai_compatible_without_base_url(smoke_dict):
    smoke_dict["models"]["local"] = {"backend": "openai_compatible", "model": "m"}
    smoke_dict["models"]["claude"] = {"backend": "anthropic", "model": "m"}  # the SDK's default is right there
    assert config_warnings(build(smoke_dict)) == [NO_BASE_URL.format(name="local")]


def test_config_warnings_chaos_settings_on_another_backend(smoke_dict):
    """`chaos` is None when left out or null; any mapping, {} included, is settings."""
    smoke_dict["models"]["mock"]["chaos"] = {}
    smoke_dict["models"]["c"] = {"backend": "chaos", "chaos": {"rate": 0.5}}
    smoke_dict["models"]["n"] = {"backend": "mock", "chaos": None}
    smoke_dict["models"]["a"] = {"backend": "anthropic", "model": "m", "chaos": {"rate": 0.1}}
    assert config_warnings(build(smoke_dict)) == [CHAOS_IGNORED.format(name="mock"), CHAOS_IGNORED.format(name="a")]


def test_config_warnings_of_profiles_in_models_order_each_after_its_anthropic_ones(smoke_dict):
    smoke_dict["models"] = {
        "local": {"backend": "openai_compatible", "model": "m", "chaos": {}},
        "claude": {"backend": "anthropic", "model": "m", "temperature": 0.2, "base_url": "http://gw/v1",
                   "chaos": {}},
        "mock": {"backend": "mock"},
    }
    assert config_warnings(build(smoke_dict)) == [
        NO_BASE_URL.format(name="local"), CHAOS_IGNORED.format(name="local"),
        NOT_SENT.format(name="claude", t=0.2), V1.format(name="claude", url="http://gw/v1"),
        CHAOS_IGNORED.format(name="claude"),
    ]


def test_config_warnings_of_profile_settings_from_a_factor_name_their_conditions(smoke_dict):
    smoke_dict["models"]["local"] = {"backend": "openai_compatible", "model": "m"}
    smoke_dict["factors"] = {"models.local.base_url": [None, "http://localhost:1/v1"]}
    assert config_warnings(build(smoke_dict)) == [NO_BASE_URL.format(name="local") + " (condition 'base_url=None')"]
    del smoke_dict["models"]["local"]
    smoke_dict["models"]["mock"]["chaos"] = {"rate": 1.0}
    smoke_dict["factors"] = {"models.mock.backend": ["mock", "chaos"]}
    assert config_warnings(build(smoke_dict)) == [CHAOS_IGNORED.format(name="mock") + " (condition 'backend=mock')"]


PROFILE_WITH_KEY = {"backend": "openai_compatible", "model": "m", "base_url": "http://x/v1", "api_key_env": SECRET}


@pytest.mark.parametrize("factor, where", [
    ({"models.net.api_key_env[0]": [SECRET, SECRET]}, "models.net.api_key_env"),
    ({"models.net[0]": [PROFILE_WITH_KEY] * 2}, "models.net.api_key_env"),
    ({"models[*]": [{"net": PROFILE_WITH_KEY}] * 2}, "models.net.api_key_env"),
    # a mix slice has no api_key_env (an extra field), but a key there is refused unshown all the same
    ({"population.mix[0]": [{"fraction": 1.0, "model": "mock", "logic": "minimal", "api_key_env": SECRET}] * 2},
     "population.mix.api_key_env"),
    ({"shocks[0].params": [{"nested": [{"api_key_env": SECRET}]}] * 2}, "shocks.params.nested.api_key_env"),
])
def test_a_key_anywhere_in_a_factor_value_is_refused_whatever_the_path(smoke_dict, factor, where):
    """Paths the factor expansion refuses later (an index on a mapping) still reach the condition
    names first, whose errors show the values: every api_key_env is checked before."""
    smoke_dict["models"]["net"] = {"backend": "mock", "api_key_env": "GOOD"}
    smoke_dict["factors"] = factor
    with pytest.raises(ConfigError) as e:
        expand_conditions(build(smoke_dict))
    assert str(e.value) == KEY_NOT_SHOWN.replace("models.{name}.api_key_env", where)


@pytest.mark.parametrize("name", ["e", "TEAM_KEY"])
def test_condition_name_errors_show_an_api_key_env_name_as_given(smoke_dict, name):
    """Only variable names get this far (any other value is refused first), and a name is no
    secret: a repeated one is shown as it is, however short."""
    smoke_dict["models"]["net"] = {"backend": "mock", "api_key_env": "GOOD"}
    smoke_dict["factors"] = {"models.net.api_key_env": [name, name]}
    with pytest.raises(ConfigError) as e:
        expand_conditions(build(smoke_dict))
    assert str(e.value).startswith(f"factors: condition name 'api_key_env={name}' is given twice, by factor "
                                   f"values {{'models.net.api_key_env': {name!r}}} and ")
    assert "<not shown>" not in str(e.value)


def test_audit_reads_an_anthropic_temperature_it_never_sends(smoke_dict):
    """A saved anthropic audit profile with a temperature outside [0, 2] was only warned about
    (it is not sent); openai_compatible sends it, so there it is refused."""
    from llm_island.config import models_config

    smoke_dict["models"]["aud"] = {"backend": "anthropic", "model": "claude-x", "temperature": 2.5}
    cfg, note = models_config(smoke_dict, "config.resolved.yaml", "aud")
    assert cfg.models["aud"].temperature == 2.5 and "got 2.5" in note
    smoke_dict["models"]["aud"]["base_url"] = "localhost:1"  # its other checks still apply
    with pytest.raises(ConfigError, match=r"^models\.aud\.base_url must start"):
        models_config(smoke_dict, "config.resolved.yaml", "aud")
    smoke_dict["models"]["aud"] = {"backend": "openai_compatible", "model": "m", "base_url": "http://x/v1",
                                   "temperature": 2.5}
    with pytest.raises(ConfigError, match=re.escape("models.aud.temperature must be in [0, 2], got 2.5")):
        models_config(smoke_dict, "config.resolved.yaml", "aud")


# --- the same config: only what can change a run ---------------------------------------------


def _used_and_unused(smoke_dict):
    """Agents on `agents`, the instrument on `inst`, and `audit`, which no run uses."""
    smoke_dict["models"] = {
        "agents": {"backend": "openai_compatible", "model": "a", "base_url": "http://a.local/v1", "api_key_env": "A_KEY"},
        "inst": {"backend": "anthropic", "model": "i", "api_key_env": "I_KEY"},
        "audit": {"backend": "openai_compatible", "model": "x", "base_url": "http://x.local/v1"},
    }
    smoke_dict["instrument_model"] = "inst"
    for s in smoke_dict["population"]["mix"]:
        s["model"] = "agents"
    return smoke_dict


def _digest(data):
    from llm_island.config import config_identity

    identity = config_identity(data)
    assert identity.valid
    return identity.digest


SAME_RUN = {
    "unused profile added": lambda d: d["models"].update(extra={"backend": "mock", "temperature": 0.0}),
    "unused profile removed": lambda d: d["models"].pop("audit"),
    "unused profile edited": lambda d: d["models"]["audit"].update(model="y", base_url="http://y/v1", max_tokens=9),
    "used api_key_env renamed": lambda d: d["models"]["agents"].update(api_key_env="TEAM_KEY"),
    "instrument api_key_env renamed": lambda d: d["models"]["inst"].update(api_key_env="OTHER_KEY"),
    "used api_key_env left out": lambda d: d["models"]["inst"].pop("api_key_env"),
    "unused api_key_env given": lambda d: d["models"]["audit"].update(api_key_env="AUDIT_KEY"),
}
OTHER_RUN = {
    "agent model": lambda d: d["models"]["agents"].update(model="b"),
    "agent base_url": lambda d: d["models"]["agents"].update(base_url="http://b.local/v1"),
    "agent temperature": lambda d: d["models"]["agents"].update(temperature=0.2),
    "agent max_tokens": lambda d: d["models"]["agents"].update(max_tokens=900),
    "agent structured_max_tokens": lambda d: d["models"]["agents"].update(structured_max_tokens=2000),
    "agent backend": lambda d: d["models"]["agents"].update(backend="anthropic"),
    "instrument model": lambda d: d["models"]["inst"].update(model="j"),
    "instrument base_url": lambda d: d["models"]["inst"].update(base_url="https://gw.local"),
    "instrument_model elsewhere": lambda d: d.update(instrument_model="audit"),
    "instrument_model to the agents'": lambda d: d.update(instrument_model="agents"),
    "a mix slice's model": lambda d: d["population"]["mix"][1].update(model="audit"),
}


@pytest.mark.parametrize("edit", SAME_RUN.values(), ids=SAME_RUN.keys())
def test_config_identity_leaves_out_unused_profiles_and_api_key_env(smoke_dict, edit):
    """Neither can change what a run writes (`run_profiles` are the only profiles it builds, and
    a key's variable name is not sent), so `--skip-completed` does not re-pay for them."""
    base = _digest(_used_and_unused(smoke_dict))
    edit(smoke_dict)
    assert _digest(smoke_dict) == base


@pytest.mark.parametrize("edit", OTHER_RUN.values(), ids=OTHER_RUN.keys())
def test_config_identity_keeps_what_the_used_profiles_send(smoke_dict, edit):
    base = _digest(_used_and_unused(smoke_dict))
    edit(smoke_dict)
    assert _digest(smoke_dict) != base


def test_config_identity_of_a_chaos_profile_keeps_its_settings(smoke_dict):
    smoke_dict["models"]["mock"] = {"backend": "chaos", "chaos": {"rate": 0.3}}
    base = _digest(smoke_dict)
    smoke_dict["models"]["mock"]["chaos"]["rate"] = 0.5
    assert _digest(smoke_dict) != base


def test_config_identity_covers_the_profiles_of_each_condition(smoke_dict):
    """A factor that switches the agents' profile: each condition's identity covers its own
    profiles, so editing one condition's profile changes only that condition's identity."""
    from llm_island.config import current_config_identity

    _used_and_unused(smoke_dict)
    smoke_dict["factors"] = {"model": ["agents", "audit"]}

    def identities(d):
        return {c.name: current_config_identity(c.config).digest for c in expand_conditions(build(d))}

    base = identities(smoke_dict)
    assert list(base) == ["model=agents", "model=audit"]
    smoke_dict["models"]["audit"]["model"] = "y"
    edited = identities(smoke_dict)
    assert edited["model=agents"] == base["model=agents"] and edited["model=audit"] != base["model=audit"]
    smoke_dict["models"]["agents"]["model"] = "b"
    again = identities(smoke_dict)
    assert again["model=agents"] != base["model=agents"] and again["model=audit"] == edited["model=audit"]


def test_config_identity_of_a_config_that_no_longer_validates_keeps_every_profile(smoke_dict):
    """The fallback cannot know which profiles a run used: the mapping as written, without
    `seeds` only (WRITTEN_IGNORED_KEYS), as before."""
    import hashlib
    import json

    from llm_island.config import config_identity

    invalid = {**_used_and_unused(smoke_dict), "days": 0}
    for edit in SAME_RUN.values():
        edited = json.loads(json.dumps(invalid))
        edit(edited)
        identity = config_identity(edited)
        written = json.dumps({k: v for k, v in edited.items() if k != "seeds"}, sort_keys=True, separators=(",", ":"))
        assert identity.valid is False and identity.digest == hashlib.sha256(written.encode()).hexdigest()
        assert identity != config_identity(invalid)


def test_ignored_profile_changes_names_each_profile_that_differs(smoke_dict):
    """What `run --skip-completed` notes for a run it leaves alone: how the current profiles
    differ from the saved config's, which `audit` reads."""
    import copy

    from llm_island.config import ignored_profile_changes

    saved = build(_used_and_unused(smoke_dict))
    assert ignored_profile_changes(saved, saved) == []
    for edits, changes in [
        (["unused profile added", "used api_key_env renamed", "unused profile removed"],
         ["api_key_env of 'agents' changed", "profile 'extra' added", "profile 'audit' removed"]),
        (["unused profile edited", "unused api_key_env given"], ["profile 'audit' edited"]),
        (["unused api_key_env given"], ["api_key_env of 'audit' changed"]),
    ]:
        now = copy.deepcopy(smoke_dict)
        for edit in edits:
            SAME_RUN[edit](now)
        assert ignored_profile_changes(saved, build(now)) == changes
