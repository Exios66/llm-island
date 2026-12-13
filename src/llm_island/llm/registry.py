"""Build one logged client per model profile."""

from __future__ import annotations

import zlib

from llm_island.chaos.model import ChaosLLM
from llm_island.config import ChaosSettings, ExperimentConfig
from llm_island.llm.base import CallLog, LLMClient
from llm_island.llm.mock import MockLLM
from llm_island.llm.providers import AnthropicClient, OpenAICompatibleClient


def build_client(cfg: ExperimentConfig, name: str, seed: int, call_log: CallLog) -> LLMClient:
    """The logged client of profile `name` alone, so other profiles' SDKs are not needed."""
    profile = cfg.models[name]
    if profile.backend == "mock":
        client: LLMClient = MockLLM(name, zlib.crc32(f"{seed}|{name}".encode("utf-8")))
    elif profile.backend == "chaos":
        client = ChaosLLM(
            name, zlib.crc32(f"{seed}|{name}".encode("utf-8")), profile.chaos or ChaosSettings()
        )
    elif profile.backend == "anthropic":
        client = AnthropicClient(name, profile)
    else:
        client = OpenAICompatibleClient(name, profile)
    return call_log.wrap(client)


def build_clients(cfg: ExperimentConfig, seed: int, call_log: CallLog) -> dict[str, LLMClient]:
    return {name: build_client(cfg, name, seed, call_log) for name in cfg.models}
