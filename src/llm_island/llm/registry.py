"""Build one logged client per model profile."""

from __future__ import annotations

import zlib

from llm_island.config import ExperimentConfig
from llm_island.llm.base import CallLog, LLMClient
from llm_island.llm.mock import MockLLM
from llm_island.llm.providers import AnthropicClient, OpenAICompatibleClient


def build_clients(cfg: ExperimentConfig, seed: int, call_log: CallLog) -> dict[str, LLMClient]:
    clients: dict[str, LLMClient] = {}
    for name, profile in cfg.models.items():
        if profile.backend == "mock":
            client: LLMClient = MockLLM(name, zlib.crc32(f"{seed}|{name}".encode("utf-8")))
        elif profile.backend == "anthropic":
            client = AnthropicClient(name, profile)
        else:
            client = OpenAICompatibleClient(name, profile)
        clients[name] = call_log.wrap(client)
    return clients
