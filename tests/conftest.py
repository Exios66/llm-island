import copy
import functools
import sys
from pathlib import Path

# Test this tree's package: with an editable install of another checkout (a second git worktree,
# say), `import llm_island` would otherwise load that checkout's code. Before any test module imports it.
SRC = str(Path(__file__).resolve().parents[1] / "src")
if sys.path[:1] != [SRC]:
    sys.path.insert(0, SRC)

import pytest
import yaml

FIXTURES = Path(__file__).parent / "fixtures"
MAX_NODE_ID = 200  # characters


@pytest.hookimpl(tryfirst=True)  # before -m and -k deselect anything
def pytest_collection_modifyitems(items):
    """Fail collection if a node id is too long to read in a report: a parametrize whose values print
    long (a 3000-deep YAML list, a whole warning) needs short `ids=`. Every collected test is checked,
    before deselection and whatever its skip marks, so every run checks every file it collects."""
    long = [item.nodeid for item in items if len(item.nodeid) > MAX_NODE_ID]
    if long:
        raise pytest.UsageError(f"node ids over {MAX_NODE_ID} characters; give their parametrize short ids=:\n"
                                + "\n".join(f"  {n[:150]}... ({len(n)} characters)" for n in long))


@pytest.fixture
def smoke_path() -> Path:
    return FIXTURES / "smoke.yaml"


@functools.cache
def _parsed(path: Path) -> dict:
    """A YAML file, parsed once per process. Never handed out: callers get a deep copy."""
    return yaml.safe_load(path.read_text())


@pytest.fixture
def smoke_dict(smoke_path) -> dict:
    """Fresh, mutable raw dict of the smoke config (a deep copy of it parsed once per process:
    most tests mutate it, and 170 of them use it)."""
    return copy.deepcopy(_parsed(smoke_path))


def run_fixture(name: str, out_dir: Path) -> Path:
    """Run `tests/fixtures/<name>.yaml` (first condition, first seed) and return its run dir."""
    from llm_island.config import expand_conditions, load_config
    from llm_island.sim.runner import run_single

    cfg = load_config(FIXTURES / f"{name}.yaml")
    cond = expand_conditions(cfg)[0]
    return run_single(cond.config, cond.name, cfg.seeds[0], out_dir, factor_values=cond.factor_values)


@pytest.fixture(scope="session")
def viz_town_run(tmp_path_factory) -> Path:
    """Reference town run. Read-only: copy it before writing into it."""
    return run_fixture("viz_town", tmp_path_factory.mktemp("viz_town"))


@pytest.fixture(scope="session")
def viz_hostile_run(tmp_path_factory) -> Path:
    """Run with hostile text planted in utterances and intents. Read-only: copy it before writing."""
    import json

    from llm_island.chaos.scenario import HOSTILE_TEXT

    run = run_fixture("viz_hostile", tmp_path_factory.mktemp("viz_hostile"))
    path = run / "events.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    convs = [e for e in events if e.get("type") == "conversation" and e.get("utterances")]
    assert len(convs) >= 2
    # The paused view shows only the last utterance of each conversation, so those get the
    # first slots (HOSTILE_TEXT[0] and [7] must be visible); the rest follow in order.
    last = [c["utterances"][-1] for c in convs]
    last_ids = {id(u) for u in last}
    slots = last + [u for c in convs for u in c["utterances"] if id(u) not in last_ids]
    order = (0, 7, 1, 2, 3, 4, 5, 6, 8)
    for k, u in enumerate(slots):
        u["text"] = HOSTILE_TEXT[order[k % 9]]
    k = 0
    for e in events:
        if e.get("type") == "decision" and isinstance(e.get("intent"), dict):
            e["intent"]["text"] = HOSTILE_TEXT[k % 9]
            k += 1
    first = next(e for e in events if e.get("type") == "decision" and e.get("agent_id") == "a00" and e.get("tick") == 0)
    first["intent"]["text"] = "]]></script><!--"
    path.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in events), encoding="utf-8")
    return run


def write_run(run_dir: Path, *, condition: str = "default", seed: int = 1, end: dict | None = None,
              config: dict | None = None, measures: str | None = None, tail: str = "",
              experiment: str | None = None) -> Path:
    """A hand-made run directory: run_start (with `experiment` if given), one tick, then `end` (a
    run_end record; none if None) in events.jsonl, followed by the raw text `tail`; `config` as
    config.resolved.yaml; `measures` as the raw text of measures.jsonl."""
    import json

    run_dir.mkdir(parents=True)
    start = {"type": "run_start", "condition": condition, "seed": seed}
    if experiment is not None:
        start["experiment"] = experiment
    events = [start,
              {"type": "tick", "tick": 0, "day": 1, "locations": {}}] + ([end] if end else [])
    (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events) + tail)
    if config is not None:
        (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
    if measures is not None:
        (run_dir / "measures.jsonl").write_text(measures)
    return run_dir


# Keyword names of the real SDK's `Anthropic(...)` and `Messages.create(...)` (anthropic 2.21.0, a
# subset; 1.0.0 and later have no `temperature`, `top_p` or `top_k`), and those `create` requires.
ANTHROPIC_CLIENT_KWARGS = frozenset({"api_key", "auth_token", "base_url", "timeout", "max_retries",
                                     "default_headers", "default_query", "http_client"})
ANTHROPIC_CREATE_KWARGS = frozenset({"max_tokens", "messages", "model", "metadata", "stop_sequences", "stream",
                                     "system", "thinking", "tool_choice", "tools", "output_config",
                                     "extra_headers", "extra_query", "extra_body", "timeout"})
ANTHROPIC_CREATE_REQUIRED = frozenset({"max_tokens", "messages", "model"})


def _strict_kwargs(what: str, kw: dict, allowed: frozenset, required: frozenset = frozenset()) -> None:
    """The TypeError the real SDK raises for a keyword its signature lacks, or a missing one."""
    unknown = sorted(set(kw) - allowed)
    if unknown:
        raise TypeError(f"{what}() got an unexpected keyword argument {unknown[0]!r}")
    missing = sorted(required - set(kw))
    if missing:
        raise TypeError(f"{what}() missing required keyword-only argument: {missing[0]!r}")


def anthropic_reply(text: str, stop_reason="end_turn"):
    """A Messages reply as the anthropic SDK returns it: text blocks, usage and `stop_reason`
    ("end_turn", "max_tokens", "refusal", ...)."""
    from types import SimpleNamespace

    return SimpleNamespace(content=[SimpleNamespace(text=text)], stop_reason=stop_reason,
                           usage=SimpleNamespace(input_tokens=1, output_tokens=1))


def openai_reply(text: str | None, finish_reason="stop"):
    """A chat completion as the openai SDK returns it: one choice with its message and
    `finish_reason` ("stop", "length", "content_filter", ...), and usage."""
    from types import SimpleNamespace

    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish_reason)],
                           usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))


OPENAI_CLIENT_KWARGS = frozenset({"api_key", "organization", "project", "base_url", "timeout", "max_retries",
                                  "default_headers", "default_query", "http_client"})
OPENAI_CREATE_KWARGS = frozenset({"messages", "model", "max_tokens", "max_completion_tokens", "temperature", "top_p",
                                  "n", "stop", "stream", "seed", "response_format", "tools", "tool_choice",
                                  "extra_headers", "extra_query", "extra_body", "timeout"})
OPENAI_CREATE_REQUIRED = frozenset({"messages", "model"})


def fake_openai(create):
    """A stand-in `openai` module (no network) whose `OpenAI(...).chat.completions.create(**kw)`
    is `create(**kw)` (`openai_reply` builds an answer). Like `fake_anthropic`, both take only the
    real SDK's keyword names (`OPENAI_CLIENT_KWARGS`, `OPENAI_CREATE_KWARGS`): any other is the
    TypeError the real SDK raises. tests/test_llm.py checks the lists against the installed SDK."""
    from types import SimpleNamespace

    def completions_create(**kw):
        _strict_kwargs("Completions.create", kw, OPENAI_CREATE_KWARGS, OPENAI_CREATE_REQUIRED)
        return create(**kw)

    def client(**kw):
        _strict_kwargs("OpenAI.__init__", kw, OPENAI_CLIENT_KWARGS)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=completions_create)))

    return SimpleNamespace(OpenAI=client)


def fake_anthropic(built: list | None = None, create=None):
    """A stand-in `anthropic` module (no network) whose `Anthropic(...)` and `messages.create(...)`
    take only the real SDK's keyword names (`ANTHROPIC_CLIENT_KWARGS`, `ANTHROPIC_CREATE_KWARGS`):
    any other, such as `temperature`, is the TypeError the real SDK raises.
    tests/test_llm.py also checks the client against the installed SDK itself.

    `built` (if given) collects each client's keyword arguments, as passed. `create(**kwargs)`
    answers each call; by default a reply "hi" of 1 input and 1 output token that stopped at
    `end_turn` (`anthropic_reply`).
    """
    from types import SimpleNamespace

    def reply(**kw):
        return anthropic_reply("hi")

    answer = reply if create is None else create

    def messages_create(**kw):
        _strict_kwargs("Messages.create", kw, ANTHROPIC_CREATE_KWARGS, ANTHROPIC_CREATE_REQUIRED)
        return answer(**kw)

    def client(**kw):
        _strict_kwargs("Anthropic.__init__", kw, ANTHROPIC_CLIENT_KWARGS)
        if built is not None:
            built.append(kw)
        return SimpleNamespace(messages=SimpleNamespace(create=messages_create))

    return SimpleNamespace(Anthropic=client)
