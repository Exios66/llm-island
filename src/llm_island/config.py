"""Experiment configuration schema, loading, and factorial condition expansion."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import numbers
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from llm_island.chaos import MODES
from llm_island.world.clock import DAY_NAMES, Clock


class ConfigError(ValueError):
    """Raised for any invalid experiment configuration."""


SCHEDULE_NAMES = ("daily", "twice_daily", "pre_post")
FRACTION_TOLERANCE = 0.01
MAX_SEED = 2**64 - 1  # numpy takes no negative seed; the bound keeps `seed_<n>` a short name


# --- directory names ----------------------------------------------------------------------

MAX_NAME_BYTES = 255  # a file name's limit: bytes on Linux, UTF-16 units (never more) on macOS/Windows
_SEPARATORS = frozenset("/\\")
_NOT_ON_WINDOWS = frozenset('<>:"|?*')
# Device names Windows reserves, with any extension: COM and LPT take 0-9 and the superscripts 1-3.
_WINDOWS_DEVICES = frozenset(["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
                              *(f"{d}{i}" for d in ("COM", "LPT") for i in "0123456789\u00b9\u00b2\u00b3")])


def _shown(text: str, most: int = 40) -> str:
    return repr(text) if len(text) <= most else f"{text[:most]!r}... ({len(text)} characters)"


def dir_name_problem(name: str) -> str | None:
    """Why `name` is not a single directory name that works the same on Linux, macOS and
    Windows, or None: no path separator, `.` or `..`, character Windows refuses (or any
    control or invisible one), trailing dot or space (Windows drops them), Windows device
    name, or more than MAX_NAME_BYTES bytes of UTF-8."""
    if not name:
        return "is empty"
    if name in (".", ".."):
        return f"is {name!r}"
    if _SEPARATORS & set(name):
        return "contains a path separator ('/' or '\\')"
    bad = "".join(sorted(_NOT_ON_WINDOWS & set(name)))
    if bad:
        return f"contains {bad!r}, not allowed in Windows file names"
    if not name.isprintable():
        return "contains a control or other non-printable character"
    if name[-1] in " .":
        return "must not end with a dot or a space (Windows drops them)"
    if name.split(".")[0].rstrip(" ").upper() in _WINDOWS_DEVICES:
        return "is a reserved device name on Windows"
    if len(name.encode()) > MAX_NAME_BYTES:
        return f"is longer than {MAX_NAME_BYTES} bytes"
    return None


def _repeated(values: list) -> list:
    """The values that occur more than once in `values`, sorted (each listed once)."""
    return sorted(v for v, n in Counter(values).items() if n > 1)


def seeds_problem(seeds: list[int]) -> str | None:
    """Why a list of run seeds cannot be run, or None. Each seed is one run directory
    (`seed_<n>`), so a seed given twice would run, and be paid for, twice into one directory."""
    for seed in seeds:
        if not 0 <= seed <= MAX_SEED:
            return f"seed {seed} is outside 0..{MAX_SEED}"
    repeated = _repeated(seeds)
    if repeated:
        return f"seed(s) {repeated} given more than once; each seed is one run directory (seed_<n>)"
    return None


def check_seeds(seeds: list[int] | None) -> None:
    """A ConfigError if `seeds` (when given, e.g. to replace a config's) could not be run."""
    problem = None if seeds is None else seeds_problem(list(seeds))
    if problem:
        raise ConfigError(f"seeds: {problem}")


def _check_schedule(value: Any, where: str) -> None:
    if isinstance(value, str):
        if value not in SCHEDULE_NAMES:
            raise ValueError(f"{where}: unknown schedule {value!r}; expected one of {SCHEDULE_NAMES} or a list of days")
    elif isinstance(value, list):
        if not all(isinstance(d, int) and d >= 1 for d in value):
            raise ValueError(f"{where}: explicit schedule must be a list of day numbers >= 1")
    else:  # ValueError, not TypeError: pydantic turns only the former into a validation error
        raise ValueError(f"{where}: invalid schedule {value!r}")  # noqa: TRY004


def _has_number(annotation: Any) -> bool:
    """Whether a field annotation is, or contains, int or float (e.g. `int | None`, `list[int]`)."""
    if annotation in (int, float):
        return True
    return any(_has_number(arg) for arg in get_args(annotation))


def _takes_text(annotation: Any) -> bool:
    """Whether `annotation` has a union that also takes text (a schedule: a name or days)."""
    if get_origin(annotation) in (Union, UnionType) and str in get_args(annotation):
        return True
    return any(_takes_text(arg) for arg in get_args(annotation))


def _has_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, dict):
        value = list(value.values())
    return isinstance(value, (list, tuple)) and any(_has_bool(v) for v in value)


class _Strict(BaseModel):
    """Base for every config model: unknown keys (typos) are errors, not silently ignored.

    YAML `true`/`false` are not numbers either: pydantic would read them as 1/0, so a boolean
    where a number (or a list or mapping of numbers) is expected is an error. Whole numbers
    are still accepted for float fields (`temperature: 1`).
    """

    model_config = ConfigDict(extra="forbid")

    @field_validator("*", mode="before")
    @classmethod
    def _no_booleans_for_numbers(cls, value: Any, info: ValidationInfo) -> Any:
        field = cls.model_fields.get(info.field_name or "")
        if field is not None and _has_number(field.annotation) and _has_bool(value):
            wanted = ("a list of days or a schedule name" if _takes_text(field.annotation)
                      else "a number")
            where = "" if isinstance(value, bool) else f" (in {value!r})"
            raise ValueError(f"expected {wanted}, not true/false{where}")
        return value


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
            if not (math.isfinite(weight) and weight >= 0):
                raise ValueError(f"chaos.modes[{name}]: weight must be a finite number >= 0")
        if self.modes and sum(self.modes.values()) <= 0:
            raise ValueError("chaos.modes: at least one weight must be > 0")
        return self


# The backends that send requests to a server: they use `model`, `base_url` and `api_key_env`.
NETWORK_BACKENDS = ("anthropic", "openai_compatible")
# An example `model` per network backend, for the error when a profile leaves it out.
MODEL_EXAMPLES = {"anthropic": "claude-sonnet-5-5", "openai_compatible": "gemma-3-27b"}
TEMPERATURE_RANGE = (0.0, 2.0)
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def api_key_env_problem(name: str, value: Any, where: str | None = None) -> str | None:
    """Why a profile's `api_key_env` is not the name of an environment variable, or None. The
    message, about `where` (default `models.<name>.api_key_env`), never holds the value: one that
    is not a name is most likely the key itself."""
    if value is None or (isinstance(value, str) and _ENV_NAME.fullmatch(value)):
        return None
    return (f"{where or f'models.{name}.api_key_env'} must name an environment variable (letters, digits and _, "
            "not starting with a digit), not hold the key itself; the value given is not shown")


# The prefixes of well-known API key formats, for `looks_like_api_key`: a guard against a key pasted
# into a config by mistake, not a secret scanner (a key of another format, or inside other text,
# passes). `xox[bpas]-` is Slack's, `AKIA` an AWS access key id.
API_KEY_PREFIXES = ("sk-ant-", "sk-proj-", "sk-", "AIza", "hf_", "gsk_", "xai-", "ghp_", "gho_", "github_pat_",
                    "glpat-", "r8_", "pplx-", "AKIA", "xoxb-", "xoxp-", "xoxa-", "xoxs-", "sk_live_", "rk_live_")
API_KEY_MIN_LENGTH = 20
_LONGEST_PREFIX_FIRST = sorted(API_KEY_PREFIXES, key=len, reverse=True)
_KEY_CHARACTERS = re.compile(r"[A-Za-z0-9_-]*")
PASTED_KEY_ADVICE = "Put the key in an environment variable and name that variable in the profile's api_key_env"


def looks_like_api_key(text: str) -> str | None:
    """Why `text` looks like an API key, as `starts with '<prefix>'` (never more of it), or None:
    it starts with one of API_KEY_PREFIXES, has at least API_KEY_MIN_LENGTH characters, and
    after the prefix only letters, digits, `_` and `-` (so no whitespace). Its ends are stripped
    first, as a pasted line's may not be. Model names such as `gpt-4o-mini` pass."""
    text = text.strip()
    if len(text) < API_KEY_MIN_LENGTH:
        return None
    for prefix in _LONGEST_PREFIX_FIRST:
        if text.startswith(prefix) and _KEY_CHARACTERS.fullmatch(text, len(prefix)):
            return f"starts with {prefix!r}"
    return None


def pasted_key_problem(data: Any, path: str = "") -> str | None:
    """The error for the first string in `data`, a config as loaded, that looks like an API key
    (`looks_like_api_key`), or None: any value at any depth, in lists and in `factors` too, and
    any mapping key, searched in order. It names the string's path (`models.x.base_url`,
    `factors.models.mock.model[0]`) and never shows the string. Checked before anything else, so
    no other message (one that shows a value, a condition name) can hold a key. A mapping key is
    refused when any run of letters, digits, `_` and `-` in it looks like a key (`_key_in_text`),
    not only the whole key: every message about what lies below it shows it in a path."""
    if isinstance(data, str):
        why = looks_like_api_key(data)
        if why is None:
            return None
        return f"{path} looks like an API key ({why}); its value is not shown. {PASTED_KEY_ADVICE}"
    if isinstance(data, dict):
        for key, value in data.items():
            why = _key_in_text(key) if isinstance(key, str) else None
            if why is not None:
                return (f"{path or 'the config'} has a key that looks like an API key ({why}); it is not shown. "
                        f"{PASTED_KEY_ADVICE}")
            problem = pasted_key_problem(value, f"{path}.{key}" if path else str(key))
            if problem:
                return problem
    elif isinstance(data, (list, tuple)):
        for i, value in enumerate(data):
            problem = pasted_key_problem(value, f"{path}[{i}]")
            if problem:
                return problem
    return None


class ModelProfile(_Strict):
    backend: Literal["anthropic", "openai_compatible", "mock", "chaos"]
    model: str = "mock"
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.8
    max_tokens: int = 600
    # Output limit for long structured replies (tone ratings, questionnaires, audit); when unset,
    # max(max_tokens, 1500) for the simulation and 4096 for the audit.
    structured_max_tokens: int | None = None
    chaos: ChaosSettings | None = None

    @field_validator("max_tokens", "structured_max_tokens")
    @classmethod
    def _positive_tokens(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError(f"must be >= 1, got {value}")
        return value

    def problem(self, name: str, temperature: bool = True) -> str | None:
        """What is wrong with this profile, named `name`, that its fields alone do not catch, or
        None: a `base_url` of a network backend that is not http(s), an `api_key_env` that is not a
        variable name (`api_key_env_problem`), a `temperature` outside TEMPERATURE_RANGE (unless
        `temperature` is False). A `model` left out is checked per condition (`expand_conditions`),
        since a factor may give it."""
        url = self.base_url
        if self.backend in NETWORK_BACKENDS and url is not None and not url.lower().startswith(("http://", "https://")):
            return f"models.{name}.base_url must start with http:// or https://, got {_display(url, 200)!r}"
        problem = api_key_env_problem(name, self.api_key_env)
        if problem:
            return problem
        lo, hi = TEMPERATURE_RANGE
        if temperature and not lo <= self.temperature <= hi:
            return f"models.{name}.temperature must be in [{lo:g}, {hi:g}], got {self.temperature!r}"
        return None


def _check_fraction(value: float | None) -> float | None:
    if value is not None and not (math.isfinite(value) and 0.0 <= value <= 1.0):
        raise ValueError(f"must be a finite number in [0, 1], got {value!r}")
    return value


def _check_size(value: int | None) -> int | None:
    if value is not None and value < 0:
        raise ValueError(f"must be >= 0, got {value}")
    return value


def _check_days(schedule: Any, days: int, where: str) -> None:
    """An explicit schedule (list of days) must not name a day after the run's last day."""
    if isinstance(schedule, list):
        late = [d for d in schedule if d > days]
        if late:
            raise ValueError(f"{where}: day(s) {late} are after the last day ({days})")


class PopulationSlice(_Strict):
    fraction: float
    model: str
    logic: Literal["minimal", "rational", "esa"]

    _fraction = field_validator("fraction")(_check_fraction)


TRAIT_RANGE = (-1.0, 1.0)


def check_planted_traits(personas: list[dict]) -> None:
    """Planted trait overrides must be finite numbers on the trait scale (-1..1).

    In-range values are used as given (not clamped or rounded). The range test compares
    without converting to float, so a huge integer is an error and not an OverflowError.
    """
    lo, hi = TRAIT_RANGE
    for i, spec in enumerate(personas):
        traits = spec.get("traits") if isinstance(spec, dict) else None
        if traits is None:
            continue
        if not isinstance(traits, dict):
            raise ConfigError(f"population.personas[{i}].traits: expected a mapping of trait -> number")
        for name, value in traits.items():
            where = f"population.personas[{i}].traits.{name}"
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"{where}: expected a number in {lo:g}..{hi:g}, got {value!r}")
            if not lo <= value <= hi:  # also false for NaN and +-inf
                shown = repr(value) if len(str(value)) <= 30 else f"{str(value)[:20]}... ({len(str(value))} digits)"
                raise ConfigError(f"{where}: {shown} is outside the trait range {lo:g}..{hi:g}")


class PopulationConfig(_Strict):
    size: int
    persona_seed: int = 0
    persona_cache: str | None = None
    mix: list[PopulationSlice]
    personas: list[dict] = []

    @field_validator("persona_seed")
    @classmethod
    def _seed_range(cls, value: int) -> int:
        if not 0 <= value <= MAX_SEED:  # numpy takes no negative seed
            raise ValueError(f"{value} is outside 0..{MAX_SEED}")
        return value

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
        check_planted_traits(self.personas)
        return self


class HouseholdsSpec(_Strict):
    size_range: list[int] = [1, 4]

    @model_validator(mode="after")
    def _check(self) -> HouseholdsSpec:
        if len(self.size_range) != 2 or not 1 <= self.size_range[0] <= self.size_range[1]:
            raise ValueError(f"size_range must be [low, high] with 1 <= low <= high, got {self.size_range}")
        return self


class WorkplaceSpec(_Strict):
    name: str
    size: int | None = None
    fraction: float | None = None
    leader: str | None = None
    workdays: list[int] | None = None

    _size = field_validator("size")(_check_size)
    _fraction = field_validator("fraction")(_check_fraction)


class GroupSpec(_Strict):
    name: str
    kind: str = "club"
    size: int | None = None
    fraction: float | None = None
    members: list[str] | None = None
    leader: str | None = None
    venue: str = "town_square"
    meeting_days: list[int] = []
    # None (left out): the last tick before agents go home, resolved per run (`meeting_tick_in`).
    meeting_tick: int | None = None
    norms: str = ""

    _size = field_validator("size")(_check_size)
    _fraction = field_validator("fraction")(_check_fraction)

    def meeting_tick_in(self, ticks_per_day: int) -> int:
        """The tick of day the group meets at in a day of `ticks_per_day` ticks: `meeting_tick` as
        given, else `ticks_per_day - 2`, the last tick before the schedule sends agents home (0 in a
        day of at most 2 ticks, which has no such tick). Resolved where the run's structure is built,
        not at load, so a factor over `ticks_per_day` gives each condition its own tick."""
        return self.meeting_tick if self.meeting_tick is not None else max(ticks_per_day - 2, 0)


class StructureConfig(_Strict):
    households: HouseholdsSpec = HouseholdsSpec()
    workplaces: list[WorkplaceSpec] = []
    groups: list[GroupSpec] = []


class ResourceConfig(_Strict):
    name: str
    scope: Literal["household", "workplace", "group", "town"]
    scope_id: str | None = None
    quantity: float
    regen_per_day: float = 0.0
    capacity: float | None = None

    @field_validator("quantity", "regen_per_day")
    @classmethod
    def _non_negative(cls, value: float) -> float:
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(f"must be a finite number >= 0, got {value!r}")
        return value

    @field_validator("capacity")
    @classmethod
    def _positive(cls, value: float | None) -> float | None:
        if value is not None and not (math.isfinite(value) and value > 0):
            raise ValueError(f"must be a finite number > 0, got {value!r}")
        return value

    @model_validator(mode="after")
    def _within_capacity(self) -> ResourceConfig:
        if self.capacity is not None and self.quantity > self.capacity:
            raise ValueError(f"quantity {self.quantity:g} exceeds capacity {self.capacity:g}")
        return self


KNOWN_SHOCKS = ("job_loss", "mugging", "resource_scarcity", "rumour", "exclusion",
                "leader_change", "betrayal", "custom")


class ShockConfig(_Strict):
    type: str
    day: int
    tick: int = 0
    targets: dict = {}
    params: dict = {}


def target_count(fraction: float, pool: int) -> int:
    """How many of `pool` agents a shock's `targets.fraction` picks: `round(fraction * pool)`,
    halves to even, as `sim.shocks.select_targets` draws them."""
    return round(fraction * pool)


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

    @model_validator(mode="after")
    def _check(self) -> ConversationConfig:
        if self.max_conversations_per_location < 0:
            raise ValueError("max_conversations_per_location must be >= 0")
        if self.max_participants < 2:
            raise ValueError("max_participants must be >= 2 (a conversation needs two people)")
        if self.max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        return self


class Budget(_Strict):
    max_llm_calls: int | None = None


MAX_RETRY_ATTEMPTS = 100
MAX_RETRY_SECONDS = 86400  # a day: the most any one retry wait setting may be


class RetryPolicy(_Strict):
    """How a provider client (`anthropic`, `openai_compatible`) retries transient errors.

    A call is tried up to `attempts` times in all. Before retry k (0-based) it waits
    min(`cap_s`, `base_s` * 2**k) times a jitter in [0.5, 1), or longer when the provider asked
    for longer (Retry-After), but never more than `retry_after_max_s` for that. The defaults wait
    2+4+8+16+32+60+60 s at most, about 3 minutes (2.3 on average), before the call fails; with
    Retry-After a call can stall up to (attempts - 1) x max(cap_s, retry_after_max_s), 35 minutes
    by default. `attempts` is at most 100 and each seconds field at most 86400 (a day).
    """

    attempts: int = 8
    base_s: float = 2.0
    cap_s: float = 60.0
    retry_after_max_s: float = 300.0

    @field_validator("attempts")
    @classmethod
    def _attempts_in_range(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"must be >= 1, got {value}")
        if value > MAX_RETRY_ATTEMPTS:
            raise ValueError(f"must be <= {MAX_RETRY_ATTEMPTS}, got {value}")
        return value

    @field_validator("base_s")
    @classmethod
    def _positive(cls, value: float) -> float:
        if not (math.isfinite(value) and 0 < value <= MAX_RETRY_SECONDS):
            raise ValueError(f"must be a finite number > 0 and <= {MAX_RETRY_SECONDS}, got {value!r}")
        return value

    @field_validator("cap_s")
    @classmethod
    def _not_below_base(cls, value: float, info: ValidationInfo) -> float:
        base = info.data.get("base_s")  # absent if base_s itself was refused
        if base is not None and not value >= base:
            raise ValueError(f"must be >= base_s ({base}), got {value!r}")
        if not value <= MAX_RETRY_SECONDS:
            raise ValueError(f"must be <= {MAX_RETRY_SECONDS}, got {value!r}")
        return value

    @field_validator("retry_after_max_s")
    @classmethod
    def _non_negative(cls, value: float) -> float:
        if not (math.isfinite(value) and 0 <= value <= MAX_RETRY_SECONDS):
            raise ValueError(f"must be a finite number >= 0 and <= {MAX_RETRY_SECONDS}, got {value!r}")
        return value


class RuntimeConfig(_Strict):
    """How a run executes; never changes what is simulated.

    `concurrency` > 1 runs the independent LLM calls of a step (agents' decisions,
    per-location narrations, questionnaires) on that many threads; results are applied
    and logged in the sequential order, so events and measures are unchanged.

    `retry` is the provider clients' retry policy (`RetryPolicy`).
    """

    concurrency: int = 1
    retry: RetryPolicy = RetryPolicy()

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

    @field_validator("name")
    @classmethod
    def _one_directory(cls, name: str) -> str:
        """The experiment's directory under --out: one portable name, so output stays inside it."""
        problem = dir_name_problem(name) or ("contains '..'" if ".." in name else None)
        if problem:
            raise ValueError(f"{_shown(name)} {problem}; it names the experiment's directory under --out")
        return name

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

    @model_validator(mode="before")
    @classmethod
    def _finite_numbers(cls, data: Any) -> Any:
        """No NaN or infinity anywhere in the config, free-form sections included: no field means
        anything by them, and the run logs (strict JSON) could not record them."""
        bad = _non_finite(data, "")
        if bad is not None:
            path, value = bad
            raise ValueError(f"{path}: expected a finite number, got {value!r}")
        return data

    @model_validator(mode="before")
    @classmethod
    def _no_pasted_keys(cls, data: Any) -> Any:
        """No string that looks like an API key anywhere (`pasted_key_problem`). Defined last, so
        it runs first (pydantic runs `before` validators last-defined first), and before every
        field's check: none of their messages, nor a condition name, can show a key."""
        problem = pasted_key_problem(data)
        if problem:
            raise ValueError(problem)
        return data

    @model_validator(mode="after")
    def _check(self) -> ExperimentConfig:
        if self.days < 1:
            raise ValueError("days must be >= 1")
        if self.ticks_per_day < 1:
            raise ValueError("ticks_per_day must be >= 1")
        if self.tick_minutes < 1:
            raise ValueError("tick_minutes must be >= 1")
        if not 0 <= self.start_hour <= 23:
            raise ValueError("start_hour must be in 0..23")
        for section in ("individual", "group"):
            for name, sched in getattr(self.measurement, section).items():
                _check_days(sched, self.days, f"measurement.{section}.{name}")
        for probe in self.measurement.attitude_probes:
            _check_days(probe.schedule, self.days, f"measurement.attitude_probes[{probe.id}].schedule")
        # Both are keyed by name or id in the run, so a repeated one would silently replace another.
        repeated = _repeated([p.id for p in self.measurement.attitude_probes])
        if repeated:
            raise ValueError(f"measurement.attitude_probes: id(s) {repeated} given more than once")
        repeated = _repeated([r.name for r in self.resources])
        if repeated:
            raise ValueError(f"resources: name(s) {repeated} given more than once")
        if not self.seeds:
            raise ValueError("seeds must not be empty")
        problem = seeds_problem(self.seeds)
        if problem:
            raise ValueError(f"seeds: {problem}")
        for name, profile in self.models.items():
            problem = profile.problem(name)
            if problem:
                raise ValueError(problem)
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


def first_shock_day(cfg: ExperimentConfig) -> int | None:
    """The day of the run's first shock, None if it has none. A `pre_post` instrument is
    measured at the end of the day before it, and at the end of the last day."""
    return min((s.day for s in cfg.shocks), default=None)


def agent_ids(cfg: ExperimentConfig) -> list[str]:
    """The population's agent ids, known without generating personas (sorted)."""
    explicit = cfg.population.personas
    return sorted(
        (explicit[i].get("id") if i < len(explicit) else None) or f"a{i:02d}"
        for i in range(cfg.population.size)
    )


def _non_finite(value: Any, path: str) -> tuple[str, float] | None:
    """The first NaN or infinite float in `value` (mappings and lists searched in order), with
    its path in the style of the other hand-written config errors, like
    `shocks[0].params.reason`; None if there is none."""
    if isinstance(value, numbers.Real) and not isinstance(value, (bool, numbers.Integral)):
        # numpy floats too; integers are finite, and float() of a huge one overflows
        return None if math.isfinite(float(value)) else (path, float(value))
    if isinstance(value, dict):
        for k, v in value.items():
            found = _non_finite(v, f"{path}.{k}" if path else str(k))
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            found = _non_finite(v, f"{path}[{i}]")
            if found is not None:
                return found
    return None


def _format_errors(e: ValidationError) -> str:
    parts = []
    for err in e.errors():
        loc = ".".join(str(p) for p in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def models_config(raw: Any, path: str | Path, used: str | None = None) -> tuple[ExperimentConfig, str | None]:
    """The config saved with a finished run (`path`, parsed as `raw`), for reading the run with
    its own model profiles (the audit), and None; or, if it no longer passes the current checks
    (it may predate them), a config holding only its validated `models` and `instrument_model`,
    with a note that says why. Broken models or instrument_model are still a ConfigError.
    `ModelProfile.problem`'s checks, which postdate some runs, apply only to the profile `used`
    (default `instrument_model`), the one the audit builds, and only if it is of a network
    backend, without the temperature range for anthropic: other profiles are never built, mock and
    chaos never read those fields, and anthropic sends no temperature. A string anywhere in `raw`
    that looks like an API key (`pasted_key_problem`) is a ConfigError too, whichever part holds
    it: the audit sends shock details (config text) to its model and writes them to report.md."""
    problem = pasted_key_problem(raw)
    if problem:
        raise ConfigError(problem)
    try:
        return ExperimentConfig.model_validate(raw), None
    except ConfigError as e:
        reason = str(e)
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), dict) or not raw["models"]:
        raise ConfigError("models: needs a mapping of model profiles")
    profiles = {}
    for name, spec in raw["models"].items():
        try:
            profiles[str(name)] = ModelProfile.model_validate(spec)
        except ValidationError as e:
            raise ConfigError("; ".join(f"models.{name}.{part}" for part in _format_errors(e).split("; "))) from e
    instrument = raw.get("instrument_model")
    if instrument not in profiles:
        raise ConfigError(f"instrument_model: unknown model profile {instrument!r}")
    used = instrument if used is None else used
    profile = profiles.get(used)
    # An anthropic profile sends no temperature (`config_warnings` says so), so its range is not checked.
    problem = (profile.problem(used, temperature=profile.backend != "anthropic")
               if profile is not None and profile.backend in NETWORK_BACKENDS else None)
    if problem:
        raise ConfigError(problem)
    note = f"note: {path} no longer validates ({_display(reason, 300)}); audit uses only its model profiles"
    return ExperimentConfig.model_construct(models=profiles, instrument_model=instrument), note


YAML_VALUE = "a value YAML cannot build"


def read_yaml_file(path: Path) -> Any:
    """The YAML document in `path`, read as UTF-8 whatever the locale (as the package writes every
    file). A ConfigError, its message the reason alone, if the file cannot be read or parsed (a
    RecursionError from yaml's parser, for lists nested hundreds deep, is "the nesting is too deep
    to read"), or holds a value YAML cannot build: yaml's constructor raises what the value's type
    does (a ValueError for 2024-13-45, a KeyError for `!!bool foo`, an AttributeError for
    `!!timestamp foo`), so any other exception from `yaml.safe_load` is one, and only from that
    call."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise ConfigError(f"not UTF-8 ({e})") from e
    except OSError as e:
        raise ConfigError(str(e)) from e
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as e:  # includes ConstructorError (an unknown tag)
        why = _key_in_text(text)
        raise ConfigError(str(e) if why is None else _unquoted(e, why)) from e
    except RecursionError as e:
        raise ConfigError("the nesting is too deep to read") from e
    except Exception as e:  # whatever the constructor raised
        why = _key_in_text(text)
        if why is not None:
            raise ConfigError(f"{YAML_VALUE}; {KEY_IN_FILE.format(why=why)}") from e
        reason = str(e) if isinstance(e, (ValueError, OverflowError)) else f"{type(e).__name__}: {e}"
        raise ConfigError(f"{YAML_VALUE}: {_display(' '.join(reason.split()), 200)}") from e


_KEY_RUN = re.compile(rf"[A-Za-z0-9_-]{{{API_KEY_MIN_LENGTH},}}")
KEY_IN_FILE = "the file holds text that looks like an API key ({why}), so no text of the file is shown"


def _key_in_text(text: str) -> str | None:
    """`looks_like_api_key` of the first run of letters, digits, `_` and `-` in `text` that looks
    like a key, or None. For an error about a file that could not be parsed, so has no values to
    walk (`pasted_key_problem`)."""
    for run in _KEY_RUN.finditer(text):
        why = looks_like_api_key(run.group())
        if why is not None:
            return why
    return None


def _unquoted(e: yaml.YAMLError, why: str) -> str:
    """yaml's message for `e` without the lines of the file it quotes, which may hold a key
    (`_key_in_text` found one, `why`): each part with its line and column only, and a part whose
    own text holds the key (an unknown tag's name) as "an error"."""
    parts = []
    if isinstance(e, yaml.MarkedYAMLError):
        for what, mark in ((e.context, e.context_mark), (e.problem, e.problem_mark)):
            if what:
                what = "an error" if _key_in_text(what) else what
                parts.append(what if mark is None else f"{what} at line {mark.line + 1}, column {mark.column + 1}")
    return "; ".join([*(parts or ["a YAML error"]), KEY_IN_FILE.format(why=why)])


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    try:
        raw = read_yaml_file(path)
    except ConfigError as e:
        raise ConfigError(f"cannot read config {path}: {e}") from e.__cause__
    if not isinstance(raw, dict):
        raise ConfigError(f"config {path} must be a YAML mapping")
    return ExperimentConfig.model_validate(raw)


# --- the same config ---------------------------------------------------------

def run_profiles(cfg: ExperimentConfig) -> list[str]:
    """The profiles a run uses, in `cfg.models` order: those of `population.mix` (the agents) and
    `instrument_model` (personas, narration, tone, questionnaires). Other profiles, such as one
    kept for `audit --model`, are never built by a run."""
    used = {s.model for s in cfg.population.mix} | {cfg.instrument_model}
    return [name for name in cfg.models if name in used]


# Left out when two runs' configs are compared (`config_identity`): `seeds` (one config, many
# runs; `--seed` replaces the seeds run) and `runtime` (concurrency and retry change only the wall
# time and the line order of llm_calls.jsonl, never what a completed run wrote). So are the
# profiles a run never builds (not in `run_profiles`) and the used profiles'
# IDENTITY_IGNORED_PROFILE_KEYS (`api_key_env` only names the variable that holds the key).
IDENTITY_IGNORED_KEYS = ("seeds", "runtime")
IDENTITY_IGNORED_PROFILE_KEYS = ("api_key_env",)
# What was left out before configs were read with today's defaults: the fallback for a saved
# config that no longer validates.
WRITTEN_IGNORED_KEYS = ("seeds",)


@dataclass(frozen=True)
class ConfigIdentity:
    """Which config a run was made with: `digest` (SHA-256 hex) and whether it was `valid`."""

    digest: str
    valid: bool


def _json_digest(data: dict, ignored: tuple[str, ...]) -> str:
    text = json.dumps({k: v for k, v in data.items() if k not in ignored}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolved_config_yaml(cfg: ExperimentConfig) -> str:
    """The text of the config.resolved.yaml a run of `cfg` writes."""
    return yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=True)


def _identity_and_config(data: Any) -> tuple[ConfigIdentity | None, ExperimentConfig | None]:
    """`config_identity(data)` and the config `data` validates to (None if it does not): one
    validation for both."""
    if not isinstance(data, dict):
        return None, None
    try:
        cfg = ExperimentConfig.model_validate(data)
    except (ConfigError, ValueError, TypeError, RecursionError):
        try:
            return ConfigIdentity(_json_digest(data, WRITTEN_IGNORED_KEYS), False), None
        except (ValueError, TypeError, RecursionError):
            return None, None
    data = cfg.model_dump(mode="json")
    profiles = data["models"]
    data["models"] = {name: {k: v for k, v in profiles[name].items() if k not in IDENTITY_IGNORED_PROFILE_KEYS}
                      for name in run_profiles(cfg)}  # fmt: skip
    return ConfigIdentity(_json_digest(data, IDENTITY_IGNORED_KEYS), True), cfg


def config_identity(data: Any) -> ConfigIdentity | None:
    """The one notion of "the same config", for `run --skip-completed` and analyze's `config_sha`.

    `data` is a config as read from a config.resolved.yaml. If it validates (as `load_config`
    validates), its resolved form, every field added since it was written taking today's default,
    is digested as sorted-key compact JSON (1, 1.0 and true stay distinct) without
    `IDENTITY_IGNORED_KEYS`, and with only the profiles a run uses (`run_profiles`), each without
    `IDENTITY_IGNORED_PROFILE_KEYS`; `valid` is True. If it no longer validates, the mapping as
    written is digested without `seeds` only (which profiles a run used cannot be known), so runs
    saved with different such configs still differ; `valid` is False. None if `data` is not a
    mapping or cannot be written as JSON.
    """
    return _identity_and_config(data)[0]


def ignored_profile_changes(saved: ExperimentConfig, cfg: ExperimentConfig) -> list[str]:
    """How the model profiles of `cfg` differ from those of `saved`, a run's saved config: each
    profile added, edited or removed, or only its `api_key_env` changed (in `cfg.models` order, then
    the removed ones). When their identities are equal (`config_identity`), these are differences
    the identity leaves out, which the run's saved config, read by `audit`, does not have."""
    old = {name: p.model_dump(mode="json") for name, p in saved.models.items()}
    new = {name: p.model_dump(mode="json") for name, p in cfg.models.items()}

    def keyless(profile: dict) -> dict:
        return {k: v for k, v in profile.items() if k not in IDENTITY_IGNORED_PROFILE_KEYS}

    changes = []
    for name, profile in new.items():
        if name not in old:
            changes.append(f"profile {name!r} added")
        elif profile != old[name]:
            same = keyless(profile) == keyless(old[name])
            changes.append(f"api_key_env of {name!r} changed" if same else f"profile {name!r} edited")
    return changes + [f"profile {name!r} removed" for name in old if name not in new]


def current_config_identity(cfg: ExperimentConfig) -> ConfigIdentity:
    """`config_identity` of the config.resolved.yaml a run of `cfg` would write, read back."""
    identity = config_identity(yaml.safe_load(resolved_config_yaml(cfg)))
    assert identity is not None and identity.valid, "a run's own config must validate"
    return identity


def _saved_config_data(run_dir: str | Path) -> Any:
    """The run's config.resolved.yaml as parsed YAML; None if it is missing or not YAML."""
    try:
        return read_yaml_file(Path(run_dir) / "config.resolved.yaml")
    except ConfigError:
        return None


@dataclass(frozen=True)
class SavedConfig:
    """What a run's config.resolved.yaml says, read and validated once (`read_saved_config`):
    its `identity` (`config_identity`), its `seeds` as the config loader reads them (a run
    started with `--seed` records the config's full list, not the seeds it ran; None unless the
    file validates) and the `config` it validates to (None unless it does)."""

    identity: ConfigIdentity | None
    seeds: list[int] | None
    config: ExperimentConfig | None = None


def read_saved_config(run_dir: str | Path) -> SavedConfig:
    """The run's `SavedConfig`; both None if the file is missing or unreadable (not YAML, or not a
    mapping)."""
    identity, cfg = _identity_and_config(_saved_config_data(run_dir))
    return SavedConfig(identity, list(cfg.seeds) if cfg is not None else None, cfg)


def saved_config_identity(run_dir: str | Path) -> ConfigIdentity | None:
    """`config_identity` of the run's config.resolved.yaml; None if it is missing or unreadable
    (not YAML, or not a mapping)."""
    return read_saved_config(run_dir).identity


def saved_config_seeds(run_dir: str | Path) -> list[int] | None:
    """The `seeds` of the run's config.resolved.yaml (`SavedConfig.seeds`). None if the file is
    missing, unreadable (not YAML, not a mapping) or no longer validates."""
    return read_saved_config(run_dir).seeds


# --- factorial expansion -----------------------------------------------------

FACTOR_SHORTHAND = {
    "logic": "population.mix[*].logic",
    "model": "population.mix[*].model",
}

_SEGMENT = re.compile(r"^([A-Za-z_]\w*)(?:\[(\*|\d+)\])?$")

# Fields no factor may set, or any part of (`_overlap`), and why: each condition would mean nothing
# a condition should (`expand_conditions`).
FACTOR_REFUSED = {
    "name": ("it names the experiment's directory under --out, so a factor over it splits one experiment into "
             "several; use one config per name"),
    "seeds": "every condition runs the config's seeds; set the top-level seeds list, or use run --seed",
    "factors": "a factor cannot set the factors themselves; list each factor under factors",
}


@dataclass
class Condition:
    """One combination of factor values. `name` is its directory name (`key=value,...`, with
    values shortened where needed); `label` is the same built from the full values (`str(value)`,
    with a set's members sorted), the name before values were shortened, which `--condition` also
    accepts. `shortened` maps each shortened `key=<digest>` part of `name` to its full `key=value`
    part."""

    name: str
    config: ExperimentConfig
    factor_values: dict[str, Any]
    label: str = ""
    shortened: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.label = self.label or self.name


def _parse_path(path: str) -> list[tuple[str, str | None]]:
    segs = []
    for part in path.split("."):
        m = _SEGMENT.match(part)
        if not m:
            raise ConfigError(f"factors: malformed path {path!r}")
        segs.append((m.group(1), m.group(2)))
    return segs


def _overlap(a: list[tuple[str, str | None]], b: list[tuple[str, str | None]]) -> bool:
    """Whether two factor paths can set the same field (one would overwrite the other).

    They overlap when, over their common prefix, every key is the same and every pair of
    indices may name the same element: equal, either one `*`, or either one absent (the whole
    list). `mix[0].logic` and `mix[1].logic` do not overlap; `mix[*].logic` and `mix[0].logic`,
    or `mix` and `mix[0].logic`, do.
    """
    for (key_a, idx_a), (key_b, idx_b) in zip(a, b):
        if key_a != key_b:
            return False
        if None not in (idx_a, idx_b) and "*" not in (idx_a, idx_b) and int(idx_a) != int(idx_b):
            return False
    return True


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
        if not seq:
            raise ConfigError(f"factors: path {path!r}: {key!r} is empty, so [*] would change nothing")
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


MAX_VALUE_BYTES = 64  # UTF-8 bytes of str(value) itself (not of `key=value`) above which a value is shortened
MIN_DIGEST, DIGEST_STEP = 8, 4  # hex digits of a shortened value: 8, more only to tell two apart


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _order(x: Any) -> tuple[str, str]:
    """Sort key for members of a set or keys of a mixed mapping: (type name, canonical JSON)."""
    return type(x).__name__, _json(_canonical(x))


_TAG = "\ud800"  # starts every tag key: a lone surrogate, which no accepted user value holds


def _canonical(value: Any) -> Any:
    """`value` as plain JSON data that does not depend on order or on PYTHONHASHSEED.

    Mappings with text keys stay JSON objects (their keys are sorted when written). Anything JSON
    would conflate or could not order is tagged: a mapping with other keys becomes
    `{TAG + "mapping": [[key, value], ...]}`, a set `{TAG + "set": [...]}`, both sorted by
    `_order`; any other non-JSON value `{TAG + type name: str(value)}`. TAG is a lone surrogate,
    which user values may not contain (`_lone_surrogate`), so no user mapping looks like a tag.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value):
            return {k: _canonical(v) for k, v in value.items()}
        return {f"{_TAG}mapping": [[_canonical(k), _canonical(value[k])] for k in sorted(value, key=_order)]}
    if isinstance(value, (set, frozenset)):
        return {f"{_TAG}set": [_canonical(v) for v in sorted(value, key=_order)]}
    return {f"{_TAG}{type(value).__name__}": str(value)}


def _lone_surrogate(value: Any) -> str | None:
    """The first lone surrogate in `value` (texts, mapping keys, set members, and the text of
    any other value), or None."""
    if isinstance(value, dict):
        items: Any = [x for kv in value.items() for x in kv]
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
    else:
        text = value if isinstance(value, str) else str(value)
        return next((c for c in text if "\ud800" <= c <= "\udfff"), None)
    return next((found for x in items if (found := _lone_surrogate(x)) is not None), None)


def _digest(value: Any, where: str) -> str:
    """SHA-256 (hex) of `value` as canonical JSON (`_canonical`; sorted keys, no spaces, UTF-8,
    the tags' lone surrogates written as `surrogatepass` does). A lone surrogate in the value
    itself cannot be written as UTF-8 (a name, the logs) and is a ConfigError."""
    found = _lone_surrogate(value)
    if found is not None:
        raise ConfigError(f"{where}: value {_shown(str(value))} contains a lone surrogate "
                          f"({found!r}), which cannot be written as UTF-8")
    return hashlib.sha256(_json(_canonical(value)).encode("utf-8", "surrogatepass")).hexdigest()


def _sorted_repr(value: Any) -> str:
    """repr(value) with every set's members in `_order`, so it does not follow PYTHONHASHSEED."""
    if isinstance(value, (set, frozenset)):
        inner = ", ".join(_sorted_repr(v) for v in sorted(value, key=_order))
        if isinstance(value, frozenset):
            return f"frozenset({{{inner}}})" if value else "frozenset()"
        return f"{{{inner}}}" if value else "set()"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_sorted_repr(k)}: {_sorted_repr(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(_sorted_repr(v) for v in value) + "]"
    if isinstance(value, tuple):
        return "(" + ", ".join(_sorted_repr(v) for v in value) + ("," if len(value) == 1 else "") + ")"
    return repr(value)


def _full_text(value: Any) -> str:
    """How a value reads in a condition's full-value name: `str(value)`, with sets sorted."""
    return _sorted_repr(value) if _has_set(value) else str(value)


def _has_set(value: Any) -> bool:
    """Whether `value` holds a set anywhere (keys included): only a set makes `str()` depend on
    PYTHONHASHSEED (its order), so only such a value is never kept as text."""
    if isinstance(value, (set, frozenset)):
        return True
    if isinstance(value, dict):
        return any(_has_set(k) or _has_set(v) for k, v in value.items())
    return isinstance(value, (list, tuple)) and any(_has_set(v) for v in value)


def _value_texts(path: str, key: str, values: list) -> list[str]:
    """How each value of one factor (field `key`) appears in condition names.

    `str(value)` when the value holds no set (`_has_set`), `key=str(value)` is a portable
    directory name (dir_name_problem) and `str(value)` itself is at most MAX_VALUE_BYTES bytes
    of UTF-8: such names are as they were before values were shortened. Any other value (one
    holding a set, or whose text is unsafe or long, as any non-empty mapping's is, with its ':')
    is shortened to the first 8 hex digits of its digest, or more where 8 would give two
    different values (or a kept value) the same text: different values never share one.
    """
    texts: list[str | None] = []
    for v in values:
        text = str(v)
        # (a lone surrogate is not printable, so it fails dir_name_problem before the encode)
        safe = (not _has_set(v) and dir_name_problem(f"{key}={text}") is None
                and len(text.encode()) <= MAX_VALUE_BYTES)
        texts.append(text if safe else None)
    kept = {_folded(t) for t in texts if t is not None}  # as macOS and Windows compare names
    where = f"factors.{path}"
    digests = {_digest(v, where) for v, t in zip(values, texts) if t is None}
    out = []
    for v, text in zip(values, texts):
        if text is None:
            full, n = _digest(v, where), MIN_DIGEST
            while n < len(full) and (full[:n] in kept
                                     or any(d != full and d[:n] == full[:n] for d in digests)):
                n += DIGEST_STEP
            text = full[:n]
        out.append(text)
    return out


def _folded(name: str) -> str:
    """`name` for canonical caseless matching (Unicode D145: NFD, full case folding, NFD), the
    strictest of the ways macOS and Windows compare names: two names equal here may be stored as
    one directory (Straße and STRASSE, é and e + U+0301)."""
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", name).casefold())


def _clipped(text: str, most: int = 160) -> str:
    return text if len(text) <= most else f"{text[:most]}... ({len(text)} characters)"


def _check_names(named: list[tuple[str, dict[str, Any]]]) -> None:
    """Every condition is its own directory: no name twice (letter case and Unicode
    normalization aside, see `_folded`), none too long. `named` holds each condition's name and
    factor values (keyed as the config gives the factors), which the errors show."""
    seen: dict[str, tuple[str, dict[str, Any]]] = {}
    for name, values in named:
        other, other_values = seen.setdefault(_folded(name), (name, values))
        if other_values is values:
            continue
        both = f"{_clipped(repr(other_values))} and {_clipped(repr(values))}"
        if other == name:
            raise ConfigError(
                f"factors: condition name {name!r} is given twice, by factor values {both} (each condition "
                "is one directory): a factor repeats a value, two values print alike, or a value with ',' "
                "or '=' reads as part of another factor's; remove the repeat or change one of the values")
        raise ConfigError(
            f"factors: condition names {other!r} and {name!r}, from factor values {both}, differ only in "
            "letter case or Unicode normalization, so macOS and Windows may write them to one directory; "
            "rename or change one of the values")
    for name, _ in named:
        if len(name.encode()) > MAX_NAME_BYTES:
            raise ConfigError(f"factors: condition name {_shown(name)} is longer than {MAX_NAME_BYTES} bytes, "
                              "too long for a directory name; use fewer factors or shorter values")


def _check_labels(named: list[tuple[str, str, dict[str, Any]]]) -> None:
    """No condition's full-value name (label) may be another condition's directory name or
    another condition's label, or `--condition` could not select them by that name. `named`
    holds each condition's name, label and factor values."""
    by_name = {name: values for name, _, values in named}
    for name, label, values in named:
        other = by_name.get(label)
        if label != name and other is not None:
            raise ConfigError(
                f"factors: the full-value name of one condition, {label!r}, is the directory name of another, "
                f"by factor values {_clipped(repr(values))} and {_clipped(repr(other))}, so --condition could "
                "not tell them apart: a value with ',' or '=' reads as part of another factor's, or a "
                "shortened value prints like another value; change one of the values")
    by_label: dict[str, dict[str, Any]] = {}
    for _, label, values in named:
        other = by_label.setdefault(label, values)
        if other is not values:
            raise ConfigError(
                f"factors: two conditions share the full-value name {label!r}, by factor values "
                f"{_clipped(repr(other))} and {_clipped(repr(values))}, so --condition could not tell them "
                "apart: a value with ',' or '=' reads as part of another factor's, or a shortened value "
                "prints like another value; change one of the values")


def expand_conditions(cfg: ExperimentConfig) -> list[Condition]:
    """Full-factorial product of ``cfg.factors``; one default condition if none.

    A factor over `name`, `seeds` or `factors`, or any part of them, is a ConfigError
    (`FACTOR_REFUSED`). A condition is named `key=value` for each factor, joined by commas, where
    `key` is the last field of the factor's path. Short values that hold no set and whose `key=value` is a portable
    directory name are written as `str(value)`; values holding a set, and unsafe or long ones,
    are shortened
    (`_value_texts`). The full values are in `Condition.factor_values`, and `Condition.label` is the
    name built from them. A network-backend profile that gives no `model` in some condition, as
    loaded or by a factor, is a ConfigError (`_models_given`).
    """
    if not cfg.factors:
        return _models_given(cfg, [Condition("default", cfg, {})])
    paths: dict[str, list] = {}
    given: dict[str, str] = {}
    parsed: dict[str, list[tuple[str, str | None]]] = {}
    for key, vals in cfg.factors.items():
        path = FACTOR_SHORTHAND.get(key, key)
        segs = _parse_path(path)
        for field_name, why in FACTOR_REFUSED.items():
            if _overlap(segs, [(field_name, None)]):
                raise ConfigError(f"factors: {key!r} sets {field_name}: {why}")
        for other, other_segs in parsed.items():
            if _overlap(segs, other_segs):
                what = (f"both set {path!r}" if other == path
                        else f"{other!r} and {path!r} set some of the same fields")
                raise ConfigError(f"factors: {given[other]!r} and {key!r} overlap ({what}); keep one")
        paths[path], given[path], parsed[path] = vals, key, segs
    for path, vals in paths.items():  # before the names, whose errors show factor values
        _factor_keys_named(parsed[path], vals)
    base = cfg.model_dump(mode="python")
    base["factors"] = {}
    keys = {p: parsed[p][-1][0] for p in paths}
    parts = [list(zip((f"{keys[p]}={t}" for t in _value_texts(given[p], keys[p], vals)),
                      (f"{keys[p]}={_full_text(v)}" for v in vals)))
             for p, vals in paths.items()]  # (directory part, readable part) per value
    combos = list(zip(itertools.product(*paths.values()), itertools.product(*parts)))
    checked = [(",".join(d for d, _ in named), ",".join(r for _, r in named),
                {given[p]: v for p, v in zip(paths, combo)}) for combo, named in combos]
    _check_names([(name, values) for name, _, values in checked])
    _check_labels(checked)
    conditions = []
    for combo, named in combos:
        data = copy.deepcopy(base)
        values = dict(zip(paths, combo))
        for path, value in values.items():
            _set_path(data, parsed[path], value, path)
        conditions.append(Condition(",".join(d for d, _ in named), ExperimentConfig.model_validate(data), values,
                                    label=",".join(r for _, r in named),
                                    shortened={d: r for d, r in named if d != r}))
    return _models_given(cfg, conditions)


def _factor_keys_named(segs: list[tuple[str, str | None]], values: list) -> None:
    """Refuse a factor whose values hold an `api_key_env` that is not a variable name: each value
    itself when the path's last field is `api_key_env` (with or without an index), and, at any
    depth, the value of every `api_key_env` key of a mapping, whatever the path. Such a value is
    most likely the key itself, and the condition names' errors show factor values, so this runs
    before they are built; the message (`api_key_env_problem`) never shows it. A name may be shown:
    it is no secret."""
    found: list[tuple[str, Any]] = []

    def walk(value: Any, where: str) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                here = f"{where}.{k}"
                if k == "api_key_env":
                    found.append((here, v))
                walk(v, here)
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v, where)

    where = ".".join(key for key, _ in segs)  # without indices
    for value in values:
        if segs[-1][0] == "api_key_env":
            found.append((where, value))
        walk(value, where)
    for here, value in found:
        problem = api_key_env_problem("", value, here)
        if problem:
            raise ConfigError(problem)


def _models_given(cfg: ExperimentConfig, conditions: list[Condition]) -> list[Condition]:
    """`conditions`, once each network-backend profile of each condition gives its `model`
    (`_given_fields`): the default, "mock", is no model name a server knows. A ConfigError
    otherwise, for the first such profile, in condition and `models` order."""
    for c in conditions:
        given = _given_fields(cfg, c, "model")
        for name, p in c.config.models.items():
            if p.backend in NETWORK_BACKENDS and name not in given:
                raise ConfigError(f"models.{name}.model is required for backend {p.backend} (the model name the "
                                  f"server expects, e.g. {MODEL_EXAMPLES[p.backend]})")
    return conditions


def _display(text: str, most: int = 60) -> str:
    """`text` on one line for a message: control and invisible characters escaped, clipped."""
    shown = "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)
    return shown if len(shown) <= most else f"{shown[:most]}... ({len(shown)} characters)"


def shortened_lines(conditions: list[Condition]) -> list[str]:
    """`<directory part> -> <full key=value>` for each shortened factor value, in order."""
    seen: dict[str, str] = {}
    for c in conditions:
        for d, r in c.shortened.items():
            seen.setdefault(d, r)
    return [f"{d} -> {_display(r)}" for d, r in seen.items()]


def select_conditions(conditions: list[Condition], names: list[str] | None) -> list[Condition]:
    """The conditions named in `names` (all if None), in expansion order. A name is a directory
    name or, for conditions with shortened values, the readable `label` built from the full
    values (the name before shortening). Unknown names, and names that are one condition's
    directory name and another's label (or two labels), are a ConfigError; expand_conditions
    already refuses configs where that could happen, so this is a guard."""
    if names is None:
        return conditions
    by_name = {c.name: c for c in conditions}
    chosen: set[str] = set()
    unknown = []
    for asked in names:
        matches = [c.name for c in conditions if asked in (c.name, c.label)]
        if len(matches) > 1:
            raise ConfigError(f"conditions: {_display(asked)!r} matches more than one condition ({matches}); "
                              "give its directory name")
        if matches:
            chosen.add(matches[0])
        else:
            unknown.append(asked)
    if unknown:
        mapping = shortened_lines(conditions)
        raise ConfigError(f"conditions: unknown condition(s) {unknown} (give a directory name, or the full value, "
                          f"which validate prints for each shortened one); known: {list(by_name)}"
                          + (f"; shortened: {', '.join(mapping)}" if mapping else ""))
    return [c for c in conditions if c.name in chosen]


# --- warnings: configs that run, but measure or time things in a way that is likely unintended --

DAY_MINUTES = 24 * 60
TIMES_SHOWN = 6  # a warning about a longer day shows its first and its last this many tick times


def _day_times(cfg: ExperimentConfig) -> str:
    """The time of day each tick of a day shows (as `Clock.time_str` prints it), in order."""
    clock = Clock(cfg.ticks_per_day, cfg.start_hour, cfg.tick_minutes)
    n = cfg.ticks_per_day
    ticks = list(range(n)) if n <= 2 * TIMES_SHOWN else [*range(TIMES_SHOWN), None, *range(n - TIMES_SHOWN, n)]
    return ", ".join("..." if t is None else clock.time_str(t).split(", ", 1)[1] for t in ticks)


def _clock_warning(cfg: ExperimentConfig) -> str | None:
    """A warning about the clock of `cfg`'s days, as `Clock.time_str` shows them, or None."""
    tpd, minutes, start = cfg.ticks_per_day, cfg.tick_minutes, cfg.start_hour * 60
    starts = [start + k * minutes for k in range(tpd)]  # minutes since the day's midnight
    if tpd * minutes > DAY_MINUTES:
        shown = [m % DAY_MINUTES for m in starts]  # the time of day each tick shows
        said = []
        if any(b < a for a, b in itertools.pairwise(shown)):
            said.append("some ticks show an earlier time than the tick before them")
        if len(set(shown)) < tpd:
            said.append("some times repeat")
        what = f"; within a day, {', and '.join(said)}" if said else ""
        return (f"ticks_per_day x tick_minutes is {tpd} x {minutes} = {tpd * minutes} minutes, more than 24 hours "
                f"({DAY_MINUTES}): each day runs past midnight under one day number, and the next day starts at "
                f"{cfg.start_hour:02d}:00 again{what}; each day shows the times {_day_times(cfg)}")
    if starts[-1] >= DAY_MINUTES:
        return (f"start_hour {cfg.start_hour} with ticks_per_day x tick_minutes {tpd} x {minutes}: the day runs "
                "past midnight, and its ticks after midnight keep the day's number, so each day shows the "
                f"times {_day_times(cfg)}")
    return None


def _tick_time(cfg: ExperimentConfig, tick: int) -> str:
    """The time of day the run shows for tick of day `tick` (`GameMaster._hhmm`), any int."""
    return Clock(cfg.ticks_per_day, cfg.start_hour, cfg.tick_minutes).time_str(tick).split(", ", 1)[1]


def _and(names: list[str]) -> str:
    quoted = [f'"{n}"' for n in names]
    return quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} and {quoted[-1]}"


def _off_week(days: list[int]) -> list[int]:
    """The entries of `days` no `weekday()` (0 Monday .. 6 Sunday) ever equals."""
    return [d for d in days if not 0 <= d <= 6]


OFF_WEEK = "entries {bad} are outside 0..6 (0 is Monday, 6 is Sunday) and never match a day, so "
# `GameMaster._scheduled` sends everyone home at the first and last tick of the day, before work
# or meetings; only a move an agent chose at the tick before (`_move`) takes it elsewhere.
HOME_TICK = "when the schedule sends agents home"


def _meeting_warnings(cfg: ExperimentConfig, spec: GroupSpec, where: str, built_in: bool) -> list[str]:
    """A group's meetings that never happen (`GameMaster._scheduled`): on a meeting day a member
    is sent to the venue at `meeting_tick`, unless it is the first or last tick of the day, when
    the schedule sends everyone home. Members are told of the meetings (`GameMaster._groups_desc`) whenever
    the group has meeting days."""
    if not spec.meeting_days:
        return []
    out = []
    bad = _off_week(spec.meeting_days)
    if bad:
        told = ", ".join(DAY_NAMES[d % 7] for d in bad)
        out.append(f"{where}.meeting_days: {OFF_WEEK.format(bad=bad)}the meeting never happens on them, though "
                   f"its members are told it meets on {told}")
    tpd, t = cfg.ticks_per_day, spec.meeting_tick_in(cfg.ticks_per_day)
    if not 0 < t < tpd - 1:  # a left-out tick only in a day of at most 2 ticks
        if 0 <= t < tpd:
            which = "only" if tpd == 1 else "first" if t == 0 else "last"
            given = f"{t} is" if spec.meeting_tick is not None else f"left out, it is {t},"
            why = f"{given} the {which} tick of the day, {HOME_TICK}"
        else:
            why = f"{t} is outside the day's ticks 0..{tpd - 1}"
        days = ", ".join(DAY_NAMES[d % 7] for d in spec.meeting_days)
        if tpd > 2:
            room = "a meeting needs " + ("tick 1" if tpd == 3 else f"a tick in 1..{tpd - 2}")
            fix = f"{room}; give structure.groups to set it" if built_in else room
        else:  # no meeting_tick can help, built-in groups or not
            fix = (f"with ticks_per_day {tpd} no tick can hold a meeting (the schedule sends agents home at the first "
                   "and last tick of each day): a meeting needs ticks_per_day of at least 3")
        out.append(f"{where}.meeting_tick: {why}, so the meeting never happens, though its members are told it "
                   f"meets on {days} at {_tick_time(cfg, t)}; {fix}")
    return out


def _work_warnings(cfg: ExperimentConfig, spec: WorkplaceSpec, where: str) -> list[str]:
    """A workplace's workdays that never take effect (`GameMaster._scheduled`): on a workday a
    member is sent to work at the WORK_TICKS that are neither the first nor the last tick of the
    day, when the schedule sends everyone home."""
    from llm_island.world.structure import DEFAULT_WORKDAYS, WORK_TICKS

    workdays = DEFAULT_WORKDAYS if spec.workdays is None else spec.workdays
    bad = _off_week(workdays)
    out = ([f"{where}.workdays: {OFF_WEEK.format(bad=bad)}the schedule never sends members to work on them"]
           if bad else [])
    tpd = cfg.ticks_per_day
    if len(bad) < len(workdays) and not any(0 < t < tpd - 1 for t in WORK_TICKS):
        out.append(f"{where}: with ticks_per_day {tpd} each tick is the first or the last of the day, {HOME_TICK}, so "
                   f"it never sends members to work (work is at ticks {WORK_TICKS.start}..{WORK_TICKS.stop - 1} of a "
                   "workday)")
    return out


def _name_warnings(cfg: ExperimentConfig) -> list[str]:
    """A name the population's planted personas share (after strip, case-insensitive), in the order
    first given, shown as first given: `rate_conversation` maps such a name to no one, so the tone
    ratings' blame, gossip_about and mentions that give it are dropped. An entry without a name
    gets a generated one, never exactly a planted one (`generate_personas`)."""
    shared: dict[str, list[str]] = {}
    for spec in cfg.population.personas:
        name = spec.get("name") if isinstance(spec, dict) else None
        if isinstance(name, str) and name:
            shared.setdefault(name.strip().lower(), []).append(name)
    return [f'population.personas: "{_display(given[0])}" is given to {len(given)} personas; the tone rater cannot '
            "tell them apart, so blame, gossip and mentions naming them are dropped"
            for given in shared.values() if len(given) > 1]


def _structure_warnings(cfg: ExperimentConfig, given: set[str]) -> list[str]:
    """Workplaces and groups whose settings never take effect, the built-in defaults included
    (`build_structure` uses them for an empty list); `given` names the lists the config gives,
    so an explicit `[]`, which means the defaults too, is said to."""
    from llm_island.world.structure import DEFAULT_GROUPS, DEFAULT_WORKPLACES

    s = cfg.structure
    out = []
    for key, defaults in (("workplaces", DEFAULT_WORKPLACES), ("groups", DEFAULT_GROUPS)):
        if key in given and not getattr(s, key):
            out.append(f"structure.{key}: an empty list means the built-in defaults, not none: the run has the {key} "
                       f"{_and([d.name for d in defaults])}")

    def place(key: str, name: str, built_in: bool) -> str:
        return f'structure.{key} (built-in default "{name}")' if built_in else f"structure.{key}[{_display(name)}]"

    for w in s.workplaces or DEFAULT_WORKPLACES:
        out += _work_warnings(cfg, w, place("workplaces", w.name, not s.workplaces))
    for g in s.groups or DEFAULT_GROUPS:
        out += _meeting_warnings(cfg, g, place("groups", g.name, not s.groups), not s.groups)
    return out


# What a shock whose targets select nobody still does, by type (`sim.shocks`).
NOBODY_TARGETED = {
    "job_loss": "nobody is laid off",
    "mugging": "nobody is mugged",
    "resource_scarcity": "the resource still changes, but nobody is told",  # "nothing changes" if it sets nothing
    "rumour": "nobody hears the rumour",
    "exclusion": "the agent is still excluded, but no other member is told",
    "leader_change": "the leader still changes, but nobody is told",
    "betrayal": "the resource is still taken, but nobody finds out",
    "custom": "nobody is told",
}
# Top-level `rumours` are only registered with the tone rater, which lists them in its prompt and
# keeps the ids of those it says an utterance repeats (`sim.tone`); a rumour shock also tells its
# targets (`sim.shocks._rumour`).
UNTOLD_RUMOURS = ("rumours: nobody is told these; the tone rater may recognise them in what agents say. Use a "
                  "rumour shock to spread one")
# Shocks that draw their targets from every agent (`select_targets` with no pool); the others
# draw from a pool the run decides (the employed, a scope's or a resource's members).
EVERYONE_POOL = ("mugging", "rumour", "custom")


def _nobody_why(targets: dict, shock_type: str, ids: list[str]) -> str | None:
    """Why `select_targets` picks nobody whatever the run does, or None if that is not certain.

    The agents it can pick from are at most `agents` (if given; else everyone) less `exclude`:
    a pool the run decides is a subset of everyone, and `target_count` never grows as its pool
    shrinks, so a fraction that rounds to 0 for the whole population does for any pool."""
    if not isinstance(targets, dict):
        return None
    listed, exclude, fraction = targets.get("agents"), targets.get("exclude") or [], targets.get("fraction")
    # `agents` present at all, null included, must be a list of ids, as `_check_targets` requires.
    given = [exclude, *([listed] if "agents" in targets else [])]
    if not all(isinstance(seq, list) and all(isinstance(a, str) for a in seq) for seq in given):
        return None  # a ConfigError at validation (`sim.shocks._check_targets`)
    if listed is not None and not listed:
        return "agents is []"
    pool = set(ids) if listed is None else set(listed) & set(ids)
    left = pool - set(exclude)
    if pool and not left:
        return "exclude lists every agent" + (" in agents" if listed is not None else "")
    try:  # read as `select_targets` does
        fraction = None if fraction is None or isinstance(fraction, bool) else float(fraction)
    except (TypeError, ValueError, OverflowError):
        return None  # a ConfigError at validation
    if fraction is not None and left and target_count(fraction, len(left)) <= 0:
        # `agents` replaces the pool, except that job_loss keeps only the employed of them.
        exact = (listed is not None and shock_type != "job_loss") or (
            listed is None and shock_type in EVERYONE_POOL and "scope" not in targets)
        n = len(left)
        return f"fraction {fraction:g} of {'' if exact else 'at most '}{n} agent{'' if n == 1 else 's'} rounds to 0"
    return None


def _shock_warnings(cfg: ExperimentConfig) -> list[str]:
    """Shocks whose targets select nobody in every run (`_nobody_why`), in config order."""
    ids = agent_ids(cfg)
    out = []
    for i, sh in enumerate(cfg.shocks):
        why = _nobody_why(sh.targets, sh.type, ids)
        if why is None or sh.type not in NOBODY_TARGETED:
            continue
        what = NOBODY_TARGETED[sh.type]
        if sh.type == "custom" and sh.params.get("effects"):
            what += ", though its effects still apply"
        if sh.type == "resource_scarcity" and all(sh.params.get(k) is None for k in ("quantity", "regen_per_day")):
            what = "nothing changes, and nobody is told"  # `_resource_scarcity` sets only what is given
        out.append(f"shocks[{i}].targets: {why}, so the {sh.type} shock on day {sh.day} targets nobody: {what}")
    return out


def _sociometric_warnings(cfg: ExperimentConfig) -> list[str]:
    """Sociometric settings that leave the dyadic instruments nothing, or not what was meant, to
    rate. The run asks every instrument whose level is dyadic (only `sociometric` today) about
    `measures.instruments.sociometric_targets`: each agent's `sociometric_k` most familiar others
    (`familiar_to` takes `[:k]`), then its fellow members, at most `sociometric_max_targets`."""
    from llm_island.measures.instruments import Instrument

    m = cfg.measurement
    dyadic = []  # (name, schedule path, schedule) in `GameMaster.schedules` order
    for name in {**m.individual, **m.group}:
        try:
            level = Instrument.load(name).level
        except (KeyError, OSError, ValueError):  # an unknown instrument: a ConfigError at validation
            continue
        if level == "dyadic":
            section = "group" if name in m.group else "individual"
            dyadic.append(f"{name} (measurement.{section}.{name}, {getattr(m, section)[name]})")
    if not dyadic:
        return []
    one = len(dyadic) == 1
    measured = " and ".join(dyadic) if len(dyadic) < 3 else f"{', '.join(dyadic[:-1])} and {dyadic[-1]}"
    k, cap = m.sociometric_k, m.sociometric_max_targets
    fellows = "fellow members of its household, workplace and groups"
    if cap <= 0:
        return [(f"measurement.sociometric_max_targets: {cap}, so no agent has anyone to rate: {measured} "
                 f"{'records' if one else 'record'} nothing")]
    if k == 0:
        return [(f"measurement.sociometric_k: 0, so {measured} {'rates' if one else 'rate'} no one for being "
                 f"familiar: each agent rates only {fellows}, at most {cap}")]
    if k < 0:
        return [(f"measurement.sociometric_k: {k} is negative, so {measured} {'does' if one else 'do'} not rate "
                 f"the most familiar agents: each agent rates everyone it is familiar with but the {-k} least "
                 f"familiar, then {fellows}, at most {cap} in all")]
    return []


def _run_warnings(cfg: ExperimentConfig, given: set[str] = frozenset(), temperatures: set[str] = frozenset(),
                  sequential_said: bool = False) -> tuple[list[str], ...]:  # fmt: skip
    """`config_warnings` of one condition's config, without the condition: those about its
    clock, its planted names, its structure, its shocks and rumours, its measurements, its budget
    and its model profiles. `given` names the structure lists the condition gives explicitly
    (`_given_structure`), `temperatures` the profiles whose temperature it gives explicitly
    (`_given_fields`); `sequential_said`, that a runtime factor's warning says its run is
    sequential (`_budget_warnings`)."""
    clock = _clock_warning(cfg)
    m = cfg.measurement
    measures: list[str] = []
    # The run keys instruments by name, the group section's schedule replacing the individual one
    # (`GameMaster.schedules`); `effective` holds each schedule the run uses, by config path.
    effective: list[tuple[str, str | list[int]]] = []
    for name, schedule in m.individual.items():
        if name in m.group:
            measures.append(f"measurement.individual.{name}: {name} is also in measurement.group, and the run "
                            f"measures it once, on the group schedule ({m.group[name]}); this schedule "
                            f"({schedule}) is ignored")
        else:
            effective.append((f"measurement.individual.{name}", schedule))
    effective += [(f"measurement.group.{name}", schedule) for name, schedule in m.group.items()]
    effective += [(f"measurement.attitude_probes[{p.id}].schedule", p.schedule) for p in m.attitude_probes]
    first = first_shock_day(cfg)
    if first is None or first == 1:
        why = "there is no shock" if first is None else "the first shock is on day 1"
        measures += [f"{path}: pre_post, but {why}, so there is no pre measurement: it is measured once, at "
                     f"the end of the last day (day {cfg.days})"
                     for path, schedule in effective if schedule == "pre_post"]
    measures += _twice_daily_warnings(cfg, effective)
    measures += _sociometric_warnings(cfg)
    shocks = _shock_warnings(cfg) + ([UNTOLD_RUMOURS] if cfg.rumours else [])
    return (([clock] if clock else []), _name_warnings(cfg), _structure_warnings(cfg, given), shocks, measures,
            _budget_warnings(cfg, sequential_said), _profile_warnings(cfg, temperatures))


def _twice_daily_warnings(cfg: ExperimentConfig, effective: list[tuple[str, str | list[int]]]) -> list[str]:
    """Each `twice_daily` schedule the run uses (`effective`, by config path), when the day has fewer
    than 4 ticks: `due_instruments` measures it at ticks `ticks_per_day // 2 - 1` and the last, so
    the first measurement is at tick 0 (when the schedule sends everyone home), or none at all."""
    from llm_island.measures.instruments import due_instruments

    tpd = cfg.ticks_per_day
    if tpd >= 4:
        return []
    ticks = [t for t in range(tpd) if due_instruments({"x": "twice_daily"}, 1, t, tpd, None, cfg.days)]
    at = (f"once a day, at tick {ticks[0]} (the last tick), not also at mid-day" if len(ticks) == 1
          else f"at ticks {ticks[0]} and {ticks[1]}: the first is tick {ticks[0]}, not mid-day")
    return [f"{path}: twice_daily with ticks_per_day {tpd} measures {at}"
            for path, schedule in effective if schedule == "twice_daily"]


def _budget_warnings(cfg: ExperimentConfig, sequential_said: bool = False) -> list[str]:
    """A `budget.max_llm_calls` of 0 or less: the budget is checked before each simulation call
    (`CallLog.reserve`), and every tick starts with each agent's decision, which calls its model,
    so the run stops at its first decision having completed no tick. Then a `runtime.concurrency`
    above 1 with any budget, which `GameMaster` ignores: budget slots go to calls in completion
    order, so a budgeted run is sequential to keep its logs deterministic. Not when
    `sequential_said`: a factor's warning says so for every condition (`config_warnings`)."""
    n, workers = cfg.budget.max_llm_calls, cfg.runtime.concurrency
    out = []
    if n is not None and n <= 0:
        out.append(f"budget.max_llm_calls: {n} allows no LLM call, so every run stops at its first decision, with "
                   "run_end reason budget_exhausted after 0 ticks (persona generation is not budgeted); leave "
                   "budget out for no limit")
    if n is not None and workers > 1 and not sequential_said:
        out.append(f"runtime.concurrency: {workers} is ignored because budget.max_llm_calls is set: runs with a call "
                   "budget are sequential")
    return out


def _profile_warnings(cfg: ExperimentConfig, temperatures: set[str]) -> list[str]:
    """Of each profile, in config order. Of an anthropic one: a `temperature` it sets (it is one of
    `temperatures`), which `AnthropicClient` does not send, as current Anthropic SDKs and Claude
    models take none; then a `base_url` ending in /v1 (or /v1/), to which the SDK adds
    /v1/messages, so every call would go to .../v1/v1/messages. Of an openai_compatible one: no
    `base_url`, so the SDK's default server. Of any but a chaos one: `chaos` settings (any but
    null), which only the chaos backend reads."""
    out = []
    for name, p in cfg.models.items():
        if p.backend == "anthropic" and name in temperatures:
            out.append(f"models.{name}.temperature: {p.temperature} is not sent: current Anthropic SDKs and Claude "
                       "models accept no sampling settings, so anthropic profiles use the model's default sampling")
        url = (p.base_url or "").rstrip("/")
        if p.backend == "anthropic" and url.lower().endswith("/v1"):
            out.append(f"models.{name}.base_url: {url} ends in /v1, but the Anthropic SDK adds /v1/messages itself, "
                       f"so requests would go to {url}/v1/messages; give the gateway's root URL, without /v1")
        if p.backend == "openai_compatible" and p.base_url is None:
            out.append(f"models.{name}.base_url is not set, so openai_compatible sends requests to OPENAI_BASE_URL "
                       "or else https://api.openai.com/v1; set base_url for a local or other server")
        if p.backend != "chaos" and p.chaos is not None:
            out.append(f"models.{name}.chaos is ignored: only backend chaos uses it")
    return out


def _given_fields(cfg: ExperimentConfig, condition: Condition, key: str) -> set[str]:
    """The model profiles whose field `key` (`temperature`, `model`) the condition's config gives
    explicitly: those of `cfg` as loaded (in the profile's fields set), unless the condition's
    factor values replace `models` or the profile (then those whose value has it) or set the
    field itself. Like `_given_structure`, since a condition's config is rebuilt from a full dump."""
    given = {name for name, p in cfg.models.items() if key in p.model_fields_set}
    for path, value in condition.factor_values.items():
        segs = _parse_path(path)
        if segs[0] != ("models", None) or any(index is not None for _, index in segs[1:]):
            continue
        if len(segs) == 1:
            given = ({name for name, p in value.items() if isinstance(p, dict) and key in p}
                     if isinstance(value, dict) else set())  # fmt: skip
        elif len(segs) == 2:
            given.discard(segs[1][0])
            if isinstance(value, dict) and key in value:
                given.add(segs[1][0])
        elif len(segs) == 3 and segs[2][0] == key:
            given.add(segs[1][0])
    return given


def _given_structure(cfg: ExperimentConfig, condition: Condition) -> set[str]:
    """The `structure` lists (`workplaces`, `groups`) the condition's config gives explicitly:
    those of `cfg` as loaded (its fields set), unless the condition's factor values replace
    `structure` (then those in the value) or set the list itself. A condition's config is
    rebuilt from a full dump, so it cannot tell an explicit `[]` from an omitted list."""
    given = set(cfg.structure.model_fields_set) if "structure" in cfg.model_fields_set else set()
    for path, value in condition.factor_values.items():
        segs = _parse_path(path)
        if segs == [("structure", None)]:
            given = set(value) if isinstance(value, dict) else set()
        elif len(segs) == 2 and segs[0] == ("structure", None) and segs[1][1] is None:
            given.add(segs[1][0])
    return given


def config_warnings(cfg: ExperimentConfig, conditions: list[Condition] | None = None) -> list[str]:
    """What in `cfg` runs but likely not as meant, as readable messages; never an error.

    Per condition (`conditions`, default all of `cfg`'s), with its factor values applied:
    - a clock whose day is longer than 24 hours, or whose last tick passes midnight (`time_str`
      keeps the day's number after midnight);
    - a name planted personas share, which the tone rater cannot tell apart (`_name_warnings`);
    - structure that never takes effect, of the configured workplaces and groups or of the
      built-in defaults an empty list gives: `structure.workplaces` or `groups` given as `[]`
      (it means the defaults); workdays outside 0..6; a day of at most 2 ticks, which leaves
      no work tick; meeting days outside 0..6; a `meeting_tick` that is the first or last tick
      of the day (home) or outside the day, and a left-out one in a day of at most 2 ticks,
      which has no tick before home (`_structure_warnings`);
    - a shock whose targets select nobody in every run (`_nobody_why`), and top-level `rumours`,
      which nobody is told;
    - each `pre_post` instrument or attitude probe without a pre measurement, because the first
      shock (`first_shock_day`, as the run uses it) is on day 1 or there is none, judged on the
      schedule the run uses: an instrument in both `individual` and `group` is measured on the
      group schedule only, and its individual entry gets a warning of its own; each `twice_daily`
      one in a day of fewer than 4 ticks, which is not measured at mid-day; and sociometric
      settings that leave it nobody, or not the most familiar, to rate;
    - a `budget.max_llm_calls` of 0 or less, which lets no run complete a tick, and a
      `runtime.concurrency` above 1 with a budget, which makes the run sequential;
    - an anthropic model profile that sets `temperature`, which is not sent (an omitted one is not
      the user's choice and does not warn), or whose `base_url` ends in /v1; an openai_compatible one
      without `base_url`; and `chaos` settings on a profile of another backend (`_profile_warnings`);
    and, of `cfg` itself, each factor over `runtime` with more than one value (`_factor_warnings`).
    Clock warnings come first, then planted names, structure, shocks, top-level rumours, those individual entries,
    the `pre_post` ones in config order (individual, group, probes), the `twice_daily` ones in the
    same order, sociometric, the budget,
    concurrency with a budget, the model profiles' (in the order of `models`, each profile's in the
    order above), and the factors. A message
    shared by several conditions is given once; when `cfg` has factors it ends with the conditions it
    holds for, each name quoted (names hold commas), except a factor's, which is about the factor.
    """
    conds = expand_conditions(cfg) if conditions is None else conditions
    # A concurrency-only runtime factor whose warning already says the budget makes every run
    # sequential (`_factor_warnings`) stands for each condition's own concurrency warning.
    said = _all_budgeted(conds) and any(varies == {"concurrency"} for _, _, varies in _runtime_factors(cfg))
    found = [_run_warnings(c.config, _given_structure(cfg, c), _given_fields(cfg, c, "temperature"), said)
             for c in conds]
    where: dict[str, list[str]] = {}
    for kind in range(7):  # the clock's first, in every condition, then planted names, structure, shocks,
        # measurements, budget, model profiles
        for c, messages in zip(conds, found):
            for message in messages[kind]:
                names = where.setdefault(message, [])
                if c.name not in names:  # one condition may give a message twice (groups share names)
                    names.append(c.name)
    if not cfg.factors:
        return list(where)
    return [f"{message} ({'condition' if len(names) == 1 else 'conditions'} {', '.join(map(repr, names))})"
            for message, names in where.items()] + _factor_warnings(cfg, conds)


def _runtime_varies(path: str, values: list) -> set[str]:
    """Which of `concurrency` and `retry` a factor over `path` (in `runtime`) varies: the field
    its path names, or, for the whole block, the fields its values set differently (both when
    they cannot be read, or set neither differently)."""
    segs = _parse_path(path)
    if len(segs) > 1:
        return {segs[1][0]}
    try:
        blocks = [RuntimeConfig.model_validate(v) for v in values]
    except (ValueError, TypeError):  # a ConfigError at expansion; warnings never raise
        return {"concurrency", "retry"}
    varies = {f for f in ("concurrency", "retry") if len({repr(getattr(b, f)) for b in blocks}) > 1}
    return varies or {"concurrency", "retry"}


def _all_budgeted(conds: list[Condition]) -> bool:
    """Whether every condition of `conds` has a `budget.max_llm_calls`, which makes its runs sequential."""
    return bool(conds) and all(c.config.budget.max_llm_calls is not None for c in conds)


def _runtime_factors(cfg: ExperimentConfig) -> Iterator[tuple[str, str, set[str]]]:
    """(key, path, what it varies: `_runtime_varies`) of each factor over `runtime` or a part of it
    with more than one value (one value is no contrast), in config order."""
    for key, values in cfg.factors.items():
        path = FACTOR_SHORTHAND.get(key, key)
        if _parse_path(path)[0][0] == "runtime" and len(values) >= 2:
            yield key, path, _runtime_varies(path, values)


def _factor_warnings(cfg: ExperimentConfig, conds: list[Condition]) -> list[str]:
    """A factor over `runtime` or a part of it with more than one value, one message each, in
    config order. `runtime` never changes a simulation result (`IDENTITY_IGNORED_KEYS`):
    `concurrency` changes only the wall time and the line order of llm_calls.jsonl, and none of it
    when every condition (of `conds`) has a finite `budget.max_llm_calls`, which makes a run
    sequential (`GameMaster`); `retry` changes the wall time and, when a real provider keeps
    failing, whether a call gives up, so whether the run completes. Benchmarking concurrency is a
    fair use, so the message says what the factor means, not that it is wrong."""
    sequential = _all_budgeted(conds)
    out = []
    for key, path, varies in _runtime_factors(cfg):
        if varies == {"concurrency"} and sequential:
            what = ("which changes no run's output, and budget.max_llm_calls makes every run sequential whatever "
                    "runtime.concurrency is, so its conditions do not even differ in how fast they run")
        elif varies == {"concurrency"}:
            what = ("which changes no run's output (only wall time and the line order of llm_calls.jsonl), so its "
                    "conditions differ only in how fast they run")
        elif varies == {"retry"}:
            what = ("which changes no simulation result, only how provider errors are retried, so its conditions "
                    "differ in wall time and, when a provider keeps failing, in whether a run completes or ends "
                    "with an error")
        else:
            what = ("which changes no simulation result, only wall time, the line order of llm_calls.jsonl and, "
                    "when a provider keeps failing, whether a run completes or ends with an error")
        out.append(f"factors.{key}: sets {path}, {what}")
    return out
