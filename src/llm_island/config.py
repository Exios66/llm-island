"""Experiment configuration schema, loading, and factorial condition expansion."""

from __future__ import annotations

import copy
import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from llm_island.chaos import MODES


class ConfigError(ValueError):
    """Raised for any invalid experiment configuration."""


SCHEDULE_NAMES = ("daily", "twice_daily", "pre_post")
FRACTION_TOLERANCE = 0.01


def _check_schedule(value: Any, where: str) -> None:
    if isinstance(value, str):
        if value not in SCHEDULE_NAMES:
            raise ValueError(f"{where}: unknown schedule {value!r}; expected one of {SCHEDULE_NAMES} or a list of days")
    elif isinstance(value, list):
        if not all(isinstance(d, int) and d >= 1 for d in value):
            raise ValueError(f"{where}: explicit schedule must be a list of day numbers >= 1")
    else:
        raise ValueError(f"{where}: invalid schedule {value!r}")


class _Strict(BaseModel):
    """Base for every config model: unknown keys (typos) are errors, not silently ignored."""

    model_config = ConfigDict(extra="forbid")


class ChaosSettings(_Strict):
    """How a `chaos` backend misbehaves (see llm_island.chaos)."""

    rate: float = 0.3
    modes: dict[str, float] = {}
    permanent_error_share: float = 0.0

    @model_validator(mode="after")
    def _check(self) -> ChaosSettings:
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError("chaos.rate must be in [0, 1]")
        if not 0.0 <= self.permanent_error_share <= 1.0:
            raise ValueError("chaos.permanent_error_share must be in [0, 1]")
        allowed = tuple(m for m in MODES if m != "ok")
        for name, weight in self.modes.items():
            if name not in allowed:
                raise ValueError(f"chaos.modes: unknown mode {name!r}; expected one of {allowed}")
            if not weight >= 0:
                raise ValueError(f"chaos.modes[{name}]: weight must be >= 0")
        if self.modes and sum(self.modes.values()) <= 0:
            raise ValueError("chaos.modes: at least one weight must be > 0")
        return self


class ModelProfile(_Strict):
    backend: Literal["anthropic", "openai_compatible", "mock", "chaos"]
    model: str = "mock"
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.8
    max_tokens: int = 600
    chaos: ChaosSettings | None = None


class PopulationSlice(_Strict):
    fraction: float
    model: str
    logic: Literal["minimal", "rational", "esa"]


class PopulationConfig(_Strict):
    size: int
    persona_seed: int = 0
    persona_cache: str | None = None
    mix: list[PopulationSlice]
    personas: list[dict] = []

    @model_validator(mode="after")
    def _check(self) -> PopulationConfig:
        if self.size < 1:
            raise ValueError("population.size must be >= 1")
        if not self.mix:
            raise ValueError("population.mix must not be empty")
        total = sum(s.fraction for s in self.mix)
        if abs(total - 1.0) > FRACTION_TOLERANCE:
            raise ValueError(f"population.mix fractions must sum to 1 (+/-{FRACTION_TOLERANCE}), got {total:g}")
        if len(self.personas) > self.size:
            raise ValueError("population.personas has more entries than population.size")
        return self


class StructureConfig(_Strict):
    households: dict = {}
    workplaces: list[dict] = []
    groups: list[dict] = []


class ResourceConfig(_Strict):
    name: str
    scope: Literal["household", "workplace", "group", "town"]
    scope_id: str | None = None
    quantity: float
    regen_per_day: float = 0.0
    capacity: float | None = None


KNOWN_SHOCKS = ("job_loss", "mugging", "resource_scarcity", "rumour", "exclusion",
                "leader_change", "betrayal", "custom")


class ShockConfig(_Strict):
    type: str
    day: int
    tick: int = 0
    targets: dict = {}
    params: dict = {}


class AttitudeProbe(_Strict):
    id: str
    question: str
    scale: tuple[int, int]
    schedule: str | list[int]

    @model_validator(mode="after")
    def _check(self) -> AttitudeProbe:
        _check_schedule(self.schedule, f"attitude_probes[{self.id}].schedule")
        if self.scale[0] >= self.scale[1]:
            raise ValueError(f"attitude_probes[{self.id}].scale must be (low, high) with low < high")
        return self


class MeasurementConfig(_Strict):
    individual: dict[str, str | list[int]] = {}
    group: dict[str, str | list[int]] = {}
    attitude_probes: list[AttitudeProbe] = []
    sociometric_k: int = 5
    sociometric_max_targets: int = 10

    @model_validator(mode="after")
    def _check(self) -> MeasurementConfig:
        for section in ("individual", "group"):
            for name, sched in getattr(self, section).items():
                _check_schedule(sched, f"measurement.{section}.{name}")
        return self


class ConversationConfig(_Strict):
    max_conversations_per_location: int = 1
    max_participants: int = 4
    max_turns: int = 6


class Budget(_Strict):
    max_llm_calls: int | None = None


class RuntimeConfig(_Strict):
    """How a run executes; never changes what is simulated.

    `concurrency` > 1 runs the independent LLM calls of a step (agents' decisions,
    per-location narrations, questionnaires) on that many threads; results are applied
    and logged in the sequential order, so events and measures are unchanged.
    """

    concurrency: int = 1

    @model_validator(mode="after")
    def _check(self) -> RuntimeConfig:
        if self.concurrency < 1:
            raise ValueError("runtime.concurrency must be >= 1")
        return self


class ExperimentConfig(_Strict):
    name: str
    seeds: list[int]
    days: int
    ticks_per_day: int = 8
    start_hour: int = 7
    tick_minutes: int = 120
    models: dict[str, ModelProfile]
    instrument_model: str
    population: PopulationConfig
    structure: StructureConfig = StructureConfig()
    resources: list[ResourceConfig] = []
    shocks: list[ShockConfig] = []
    measurement: MeasurementConfig = MeasurementConfig()
    conversation: ConversationConfig = ConversationConfig()
    budget: Budget = Budget()
    runtime: RuntimeConfig = RuntimeConfig()
    rumours: list[dict] = []
    factors: dict[str, list] = {}

    def __init__(self, **data: Any) -> None:
        try:
            super().__init__(**data)
        except ValidationError as e:
            raise ConfigError(_format_errors(e)) from e

    @classmethod
    def model_validate(cls, obj: Any, **kwargs: Any) -> ExperimentConfig:  # type: ignore[override]
        try:
            return super().model_validate(obj, **kwargs)
        except ValidationError as e:
            raise ConfigError(_format_errors(e)) from e

    @model_validator(mode="after")
    def _check(self) -> ExperimentConfig:
        if self.days < 1:
            raise ValueError("days must be >= 1")
        if not self.seeds:
            raise ValueError("seeds must not be empty")
        if self.instrument_model not in self.models:
            raise ValueError(f"instrument_model: unknown model profile {self.instrument_model!r}")
        for i, s in enumerate(self.population.mix):
            if s.model not in self.models:
                raise ValueError(f"population.mix[{i}].model: unknown model profile {s.model!r}")
        for factor, values in self.factors.items():
            if not isinstance(values, list) or not values:
                raise ValueError(f"factors.{factor}: needs a non-empty list of values")
        for i, sh in enumerate(self.shocks):
            if sh.type not in KNOWN_SHOCKS:
                raise ValueError(
                    f"shocks[{i}].type: unknown shock {sh.type!r}; known: {list(KNOWN_SHOCKS)}")
            if not 1 <= sh.day <= self.days:
                raise ValueError(f"shocks[{i}].day: {sh.day} is outside 1..{self.days}")
            if not 0 <= sh.tick < self.ticks_per_day:
                raise ValueError(f"shocks[{i}].tick: {sh.tick} is outside 0..{self.ticks_per_day - 1}")
        return self


def _format_errors(e: ValidationError) -> str:
    parts = []
    for err in e.errors():
        loc = ".".join(str(p) for p in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"cannot read config {path}: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"config {path} must be a YAML mapping")
    return ExperimentConfig.model_validate(raw)


# --- factorial expansion -----------------------------------------------------

FACTOR_SHORTHAND = {
    "logic": "population.mix[*].logic",
    "model": "population.mix[*].model",
}

_SEGMENT = re.compile(r"^([A-Za-z_]\w*)(?:\[(\*|\d+)\])?$")


@dataclass
class Condition:
    name: str
    config: ExperimentConfig
    factor_values: dict[str, Any]


def _parse_path(path: str) -> list[tuple[str, str | None]]:
    segs = []
    for part in path.split("."):
        m = _SEGMENT.match(part)
        if not m:
            raise ConfigError(f"factors: malformed path {path!r}")
        segs.append((m.group(1), m.group(2)))
    return segs


def _set_path(data: Any, segs: list[tuple[str, str | None]], value: Any, path: str) -> None:
    key, idx = segs[0]
    if not isinstance(data, dict) or key not in data:
        raise ConfigError(f"factors: unknown path {path!r} (no field {key!r})")
    last = len(segs) == 1
    if idx is None:
        if last:
            data[key] = copy.deepcopy(value)
        else:
            _set_path(data[key], segs[1:], value, path)
        return
    seq = data[key]
    if not isinstance(seq, list):
        raise ConfigError(f"factors: path {path!r}: field {key!r} is not a list")
    if idx == "*":
        targets = range(len(seq))
    else:
        if int(idx) >= len(seq):
            raise ConfigError(f"factors: path {path!r}: index {idx} out of range for {key!r}")
        targets = [int(idx)]
    for i in targets:
        if last:
            seq[i] = copy.deepcopy(value)
        else:
            _set_path(seq[i], segs[1:], value, path)


def expand_conditions(cfg: ExperimentConfig) -> list[Condition]:
    """Full-factorial product of ``cfg.factors``; one default condition if none."""
    if not cfg.factors:
        return [Condition("default", cfg, {})]
    paths = {FACTOR_SHORTHAND.get(k, k): vals for k, vals in cfg.factors.items()}
    parsed = {p: _parse_path(p) for p in paths}
    base = cfg.model_dump(mode="python")
    base["factors"] = {}
    conditions = []
    for combo in itertools.product(*paths.values()):
        data = copy.deepcopy(base)
        values = dict(zip(paths, combo))
        for path, value in values.items():
            _set_path(data, parsed[path], value, path)
        name = ",".join(f"{parsed[p][-1][0]}={v}" for p, v in values.items())
        conditions.append(Condition(name, ExperimentConfig.model_validate(data), values))
    return conditions
