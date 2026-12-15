"""Persona generation: Sobol trait sampling, LLM worldview/memories, demographic grounding."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import math
import os
import threading
import time
import uuid
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import cache
from importlib import resources
from pathlib import Path

import numpy as np
import yaml

from llm_island.config import PopulationConfig, check_planted_traits
from llm_island.llm.base import LLMClient, complete_json
from llm_island.prompts import render

TRAIT_AXES = (
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
    "locus_of_control",
    "social_trust",
    "religiosity",
    "technology_stance",
    "community_orientation",
)

# (low label, high label) per axis, used for fallback text and for prompts.
_AXIS_LABELS = {
    "openness": ("conventional and cautious about novelty", "curious and open to new ideas"),
    "conscientiousness": ("spontaneous and disorganised", "diligent and orderly"),
    "extraversion": ("reserved and solitary", "outgoing and sociable"),
    "agreeableness": ("blunt and competitive", "warm and cooperative"),
    "neuroticism": ("emotionally steady", "anxious and easily distressed"),
    "locus_of_control": ("fatalistic about outcomes", "convinced they shape their own fate"),
    "social_trust": ("suspicious of strangers", "trusting of others"),
    "religiosity": ("secular", "devout"),
    "technology_stance": ("sceptical of technology", "enthusiastic about technology"),
    "community_orientation": ("individualistic", "devoted to the community"),
}

_MIN_MEMORIES = 3
_MAX_MEMORIES = 5


@dataclass
class Persona:
    id: str
    name: str
    age: int
    traits: dict[str, float]
    worldview: str
    reaction_style: str
    formative_memories: list[str]
    occupation: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Persona:
        traits = {k: float(v) for k, v in d["traits"].items()}
        if not all(math.isfinite(v) for v in traits.values()):
            raise ValueError(f"non-finite trait in persona {d['id']!r}")
        return cls(
            id=d["id"],
            name=d["name"],
            age=int(d["age"]),
            traits=traits,
            worldview=d.get("worldview", ""),
            reaction_style=d.get("reaction_style", ""),
            formative_memories=list(d.get("formative_memories", [])),
            occupation=d.get("occupation", ""),
            extra=dict(d.get("extra", {})),
        )


def sample_traits(n: int, seed: int) -> np.ndarray:
    """Scrambled Sobol sample, shape (n, 10), mapped to [-1, 1] and rounded to 4 decimals."""
    # Imported here, not at the top: scipy.stats costs about 0.5 s to import, and most importers of
    # this module (the viewer, a run whose persona cache is warm) never sample traits.
    from scipy.stats import qmc

    sampler = qmc.Sobol(d=len(TRAIT_AXES), scramble=True, seed=seed)
    with warnings.catch_warnings():
        # scipy warns when n is not a power of two; the sample is still usable here.
        warnings.filterwarnings("ignore", message=".*balance properties.*", category=UserWarning)
        u = sampler.random(n)
    return np.round(2.0 * u - 1.0, 4)


@cache
def _names() -> tuple[str, ...]:
    """`data/names.yaml`, parsed once per process (package data)."""
    text = resources.files(__package__).joinpath("data/names.yaml").read_text(encoding="utf-8")
    return tuple(yaml.safe_load(text)["names"])


def _load_names() -> list[str]:
    """The name pool, as a fresh list (callers shuffle it)."""
    return list(_names())


def _trait_lines(traits: dict[str, float]) -> str:
    lines = []
    for axis in TRAIT_AXES:
        v = traits[axis]
        low, high = _AXIS_LABELS[axis]
        word = high if v >= 0 else low
        strength = "strongly" if abs(v) >= 0.6 else ("moderately" if abs(v) >= 0.25 else "slightly")
        lines.append(f"- {axis}: {v:+.2f} ({strength} {word})")
    return "\n".join(lines)


def _fallback_worldview(traits: dict[str, float]) -> str:
    parts = [_AXIS_LABELS[a][1 if traits[a] >= 0 else 0] for a in TRAIT_AXES]
    return "Tends to be " + ", ".join(parts) + "."


def _make_name(pool: list[str], used: set[str]) -> str:
    free = [n for n in pool if n not in used]
    if free:
        return free[0]
    # Pool exhausted: suffix " II" (repeat if needed) until unique.
    base = pool[len(used) % len(pool)]
    name = base
    while name in used:
        name += " II"
    return name


def _memory_list(data: dict) -> list[str]:
    """The non-empty string memories of a reply, at most `_MAX_MEMORIES`."""
    raw = data.get("memories")
    if not isinstance(raw, list):
        return []
    return [m for m in raw if isinstance(m, str) and m.strip()][:_MAX_MEMORIES]


@dataclass
class PersonaFallbacks:
    """What one generation (`generate_personas`) could not get from the model: the personas that
    got `_fallback_worldview`, and the generated memory lists left below `_MIN_MEMORIES`. Fields
    given in the config are never counted. `size` is the number of personas generated (0 when
    none were, e.g. on a cache hit). Pass a fresh one per call: generation may run in threads."""

    size: int = 0
    worldviews: int = 0
    memories: int = 0

    @property
    def degraded(self) -> bool:
        return bool(self.worldviews or self.memories)

    def warning(self, where: object, profile: str) -> str:
        """The `warning:` line `run` and `personas` print for a degraded population."""
        return (f"warning: personas for {where}: {self.worldviews} of {self.size} got the fallback worldview, "
                f"{self.memories} of {self.size} have fewer than {_MIN_MEMORIES} formative memories "
                f"(model profile {profile!r}); not cached, so the next run generates them again")  # fmt: skip


def generate_personas(pop: PopulationConfig, client: LLMClient, rng,
                      fallbacks: PersonaFallbacks | None = None) -> list[Persona]:  # fmt: skip
    """`pop.size` personas; `fallbacks`, if given, counts what fell back (`PersonaFallbacks`)."""
    check_planted_traits(pop.personas)  # also run by the config; repeated for direct callers
    n = pop.size
    if fallbacks is not None:
        fallbacks.size = n
    matrix = sample_traits(n, pop.persona_seed)
    pool = _load_names()
    rng.shuffle(pool)
    explicit = list(pop.personas[:n])
    used: set[str] = {str(e["name"]) for e in explicit if e.get("name")}
    personas: list[Persona] = []

    for i in range(n):
        spec = dict(explicit[i]) if i < len(explicit) else {}
        pid = spec.pop("id", f"a{i:02d}")
        traits = {a: float(matrix[i, j]) for j, a in enumerate(TRAIT_AXES)}
        unknown_traits: dict[str, float] = {}
        for k, v in (spec.pop("traits", None) or {}).items():
            v = float(v)  # finite and in range: check_planted_traits ran above
            if k in traits:
                traits[k] = v
            else:
                unknown_traits[k] = v

        age_draw = int(rng.integers(18, 81))  # always drawn so rng use is independent of overrides
        name = spec.pop("name", None)
        if not name:
            name = _make_name(pool, used)
            used.add(name)
        age = int(spec.pop("age", age_draw))

        worldview = spec.pop("worldview", None)
        reaction_style = spec.pop("reaction_style", "")
        occupation = spec.pop("occupation", "")
        if worldview is None:
            data = complete_json(
                client,
                render("persona_worldview", name=name, age=age, trait_lines=_trait_lines(traits)),
                purpose="persona_worldview",
                agent_id=pid,
                required=("worldview",),
            )
            if data is None:
                worldview = _fallback_worldview(traits)
                if fallbacks is not None:
                    fallbacks.worldviews += 1
            else:
                worldview = str(data["worldview"])
                reaction_style = reaction_style or str(data.get("reaction_style", ""))
                occupation = occupation or str(data.get("occupation", ""))

        memories = spec.pop("formative_memories", None)
        if memories is None:
            replies: list[list[str]] = []

            def enough(d: dict, replies: list[list[str]] = replies) -> bool:
                replies.append(_memory_list(d))
                return len(replies[-1]) >= _MIN_MEMORIES

            data = complete_json(
                client,
                render(
                    "persona_memories",
                    name=name,
                    age=age,
                    occupation=occupation or "unknown",
                    worldview=worldview,
                    trait_lines=_trait_lines(traits),
                ),
                purpose="persona_memories",
                agent_id=pid,
                required=("memories",),
                check=enough,
            )
            # Too few memories count as a failed parse; after the retries keep the longest reply.
            memories = _memory_list(data) if data is not None else max(replies, key=len, default=[])
            if fallbacks is not None and len(memories) < _MIN_MEMORIES:
                fallbacks.memories += 1
        else:
            memories = [str(m) for m in memories]

        extra = dict(spec.pop("extra", None) or {})
        extra.update(spec)  # unknown explicit keys are stored, nothing more
        if unknown_traits:
            extra["traits_unknown"] = unknown_traits
        personas.append(
            Persona(
                id=pid,
                name=name,
                age=age,
                traits=traits,
                worldview=worldview,
                reaction_style=reaction_style,
                formative_memories=memories,
                occupation=occupation,
                extra=extra,
            )
        )
    return personas


def cache_key(pop: PopulationConfig, generator_model: str = "") -> dict:
    """What a cached population depends on: size, seed, planted personas and generating model.

    `generator_model` names the profile that writes worldviews and memories
    (e.g. "<profile name>/<model>"); planted personas are hashed as canonical JSON.
    """
    canonical = json.dumps(pop.personas, sort_keys=True, separators=(",", ":"), default=str)
    return {
        "size": pop.size,
        "persona_seed": pop.persona_seed,
        "personas_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "generator_model": generator_model,
    }


_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _thread_lock(path: Path) -> threading.Lock:
    """One in-process lock per lock file, so threads serialise even where files cannot be locked."""
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(os.path.abspath(path), threading.Lock())


# What msvcrt.locking raises while another process holds the lock.
_LOCK_CONTENDED = (errno.EACCES, errno.EDEADLK)
_LOCK_RETRY_S = 0.05


def _lock_file(fh) -> Callable[[], None]:
    """Lock `fh` exclusively between processes; returns the unlock function.

    fcntl on POSIX, msvcrt on Windows; with neither, only the in-process lock applies.
    """
    try:
        import fcntl
    except ImportError:
        fcntl = None
    if fcntl is not None:
        fcntl.flock(fh, fcntl.LOCK_EX)
        return lambda: fcntl.flock(fh, fcntl.LOCK_UN)
    try:
        import msvcrt
    except ImportError:  # pragma: no cover - neither POSIX nor Windows
        return lambda: None
    fh.seek(0)
    while True:  # wait as long as another process generates; a cold start can take minutes
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            break
        except OSError as e:
            if e.errno not in _LOCK_CONTENDED:
                raise  # e.g. a file system without byte-range locks: fail, do not spin
            time.sleep(_LOCK_RETRY_S)

    def unlock() -> None:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

    return unlock


@contextlib.contextmanager
def _locked(path: Path):
    """Exclusive lock on `<path>.lock`, between threads and between processes."""
    lock_path = path.with_name(path.name + ".lock")
    with _thread_lock(lock_path), lock_path.open("a") as fh:
        unlock = _lock_file(fh)
        try:
            yield
        finally:
            unlock()


def _read_cache(cache_path: Path, key: dict) -> list[Persona] | None:
    if not cache_path.exists():
        return None
    try:
        blob = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(blob.get(k) == v for k, v in key.items()):
            return [Persona.from_dict(d) for d in blob["personas"]]
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        pass  # unreadable cache: regenerate
    return None


def _write_atomic(path: Path, text: str) -> None:
    # Mode 0o666 less the umask, as a plain write would give (mkstemp would make it 0600).
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def load_or_generate_personas(
    pop: PopulationConfig,
    client: LLMClient,
    rng,
    cache_path: Path | None,
    *,
    generator_model: str = "",
    fallbacks: PersonaFallbacks | None = None,
) -> list[Persona]:
    """Personas from `cache_path` if its key matches, else generated (and cached).

    A generation in which any persona fell back (`PersonaFallbacks.degraded`, counted in
    `fallbacks` if given) is returned but not cached, so a later call generates it again; an
    existing cache file is then left as it was.

    A matching cache is read without a lock, so a warm cache loads from a read-only directory
    (the file is only ever replaced atomically, so a reader never sees half a write). On a miss,
    the check, generation and write happen under a lock on `<cache>.lock`, so concurrent cold
    starts (threads, or processes such as one per `--condition`) generate once and share the result.
    """
    key = cache_key(pop, generator_model)
    if fallbacks is None:
        fallbacks = PersonaFallbacks()
    if cache_path is None:
        return generate_personas(pop, client, rng, fallbacks)
    cache_path = Path(cache_path)
    cached = _read_cache(cache_path, key)
    if cached is not None:
        return cached
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(cache_path):
        cached = _read_cache(cache_path, key)
        if cached is not None:
            return cached
        personas = generate_personas(pop, client, rng, fallbacks)
        if not fallbacks.degraded:
            blob = {**key, "personas": [p.to_dict() for p in personas]}
            _write_atomic(cache_path, json.dumps(blob, indent=2, sort_keys=True))
    return personas
