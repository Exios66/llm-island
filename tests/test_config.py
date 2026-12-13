import pytest

from llm_island.config import ConfigError, ExperimentConfig, expand_conditions, load_config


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


def test_fractions_must_sum_to_one(smoke_dict):
    smoke_dict["population"]["mix"][1]["fraction"] = 0.3
    with pytest.raises(ConfigError, match="fractions"):
        build(smoke_dict)


def test_unknown_model_profile(smoke_dict):
    smoke_dict["population"]["mix"][0]["model"] = "nope"
    with pytest.raises(ConfigError, match="nope"):
        build(smoke_dict)


def test_unknown_instrument_model(smoke_dict):
    smoke_dict["instrument_model"] = "ghost"
    with pytest.raises(ConfigError, match="ghost"):
        build(smoke_dict)


def test_shock_day_out_of_range(smoke_dict):
    smoke_dict["shocks"][0]["day"] = 99
    with pytest.raises(ConfigError, match="day"):
        build(smoke_dict)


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


@pytest.mark.parametrize("mutate, field", [
    (lambda d: d.update(shockz=d.pop("shocks")), "shockz"),
    (lambda d: d["population"].update(sizee=6), "population.sizee"),
    (lambda d: d["models"]["mock"].update(temprature=0.1), "temprature"),
    (lambda d: d["shocks"][0].update(parms={}), "shocks.0.parms"),
    (lambda d: d["conversation"].update(max_turn=3), "max_turn"),
])
def test_unknown_keys_are_config_errors(smoke_dict, mutate, field):
    mutate(smoke_dict)
    with pytest.raises(ConfigError, match=field.replace(".", r"\.")):
        build(smoke_dict)


def test_empty_factor_values_is_config_error(smoke_dict):
    smoke_dict["factors"] = {"logic": []}
    with pytest.raises(ConfigError, match=r"factors\.logic"):
        build(smoke_dict)
