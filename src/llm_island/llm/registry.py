"""Build one logged client per model profile."""

from __future__ import annotations

import zlib

from llm_island.chaos.model import ChaosLLM
from llm_island.config import ChaosSettings, ExperimentConfig
from llm_island.llm.base import CallLog, LLMClient
from llm_island.llm.mock import MockLLM
from llm_island.llm.providers import (
    AnthropicClient,
    ClientSetupError,
    MissingAPIKeyError,
    OpenAICompatibleClient,
)

__all__ = ["CLIENT_SETUP_ERRORS", "ClientSetupError", "MissingAPIKeyError", "build_client",
           "build_client_checked", "build_clients", "run_profiles"]  # fmt: skip

# What building a client raises when the machine is not set up for a profile: its SDK is not
# installed (ImportError), or a ClientSetupError, such as a MissingAPIKeyError for an unset or
# empty `api_key_env` variable, or the run preflight's wrapping of any other constructor error.
# The CLI maps these to exit code 2, before any run directory or log is touched.
CLIENT_SETUP_ERRORS: tuple[type[Exception], ...] = (ImportError, ClientSetupError)


def build_client(cfg: ExperimentConfig, name: str, seed: int, call_log: CallLog) -> LLMClient:
    """The logged client of profile `name` alone, so other profiles' SDKs are not needed.

    Provider clients retry by the config's `runtime.retry`; the `chaos` backend keeps its own
    fixed policy (`chaos.model.CHAOS_RETRY`), so its scenarios do not depend on the config's."""
    profile = cfg.models[name]
    if profile.backend == "mock":
        client: LLMClient = MockLLM(name, zlib.crc32(f"{seed}|{name}".encode()))
    elif profile.backend == "chaos":
        client = ChaosLLM(
            name, zlib.crc32(f"{seed}|{name}".encode()), profile.chaos or ChaosSettings()
        )
    elif profile.backend == "anthropic":
        client = AnthropicClient(name, profile, cfg.runtime.retry)
    else:
        client = OpenAICompatibleClient(name, profile, cfg.runtime.retry)
    return call_log.wrap(client)


def build_client_checked(cfg: ExperimentConfig, name: str, seed: int, call_log: CallLog) -> LLMClient:
    """`build_client`, for the commands that build clients before they write anything (`run`'s
    preflight, `personas`, `audit`): a `CLIENT_SETUP_ERRORS` error passes through, and any other
    error from the constructor (an SDK's ValueError for a bad setting, say) is raised as a
    ClientSetupError that names the profile. All of them map to exit code 2."""
    try:
        return build_client(cfg, name, seed, call_log)
    except CLIENT_SETUP_ERRORS:
        raise
    except Exception as exc:
        raise ClientSetupError(f"model profile {name!r}: its client could not be built: "
                               f"{type(exc).__name__}: {exc}") from exc  # fmt: skip


def run_profiles(cfg: ExperimentConfig) -> list[str]:
    """The profiles a run uses, in `cfg.models` order: those of `population.mix` (the agents) and
    `instrument_model` (personas, narration, tone, questionnaires). Other profiles, such as one
    kept for `audit --model`, are never built by a run."""
    used = {s.model for s in cfg.population.mix} | {cfg.instrument_model}
    return [name for name in cfg.models if name in used]


def build_clients(cfg: ExperimentConfig, seed: int, call_log: CallLog) -> dict[str, LLMClient]:
    """The logged clients of the profiles a run uses (`run_profiles`)."""
    return {name: build_client(cfg, name, seed, call_log) for name in run_profiles(cfg)}
