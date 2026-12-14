"""Run logging: JSONL streams and daily graph snapshots in a run directory.

Every record is written with ``sort_keys=True``; nothing here adds wall-clock values,
so identical simulations produce byte-identical files.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import yaml

STREAMS = {
    "events": "events.jsonl",
    "measures": "measures.jsonl",
    "tone": "tone.jsonl",
    "resources": "resources.jsonl",
}


def _default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def dumps(record: Any, **kw: Any) -> str:
    """Strict JSON: every value reaching a run log is sanitised (configs have no non-finite
    number, model replies are parsed into checked fields, stocks stay finite), so a NaN or
    infinity here is a bug and raises ValueError instead of writing an invalid line."""
    return json.dumps(record, sort_keys=True, default=_default, allow_nan=False, **kw)


DERIVED_DIRS = ("metrics", "audit")  # outputs computed from a run, stale once it is rerun
DERIVED_FILES = ("viz.html",)


class RunLogger:
    """Writes events, measures, tone and resource records.

    Starting a logger truncates the files of an earlier run in the same directory, events.jsonl
    first, and only then deletes its derived `metrics/` and `audit/` outputs, a stale `viz.html`
    and its graph snapshots. So if that clean-up fails partway (a locked file), no old
    `run_end` is left to be read as this run's; the files opened so far are closed again and
    the error is raised.
    """

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.graph_dir = self.run_dir / "graph"
        self._files: dict[str, Any] = {}
        self.closed = False
        try:
            # Line-buffered so a long run can be followed while it is going. STREAMS starts with
            # events, so the old run_end is the first thing to go.
            for key, name in STREAMS.items():
                self._files[key] = (self.run_dir / name).open("w", encoding="utf-8", buffering=1)
            for name in DERIVED_DIRS:
                shutil.rmtree(self.run_dir / name, ignore_errors=True)
            for name in DERIVED_FILES:
                path = self.run_dir / name
                # Like rmtree(ignore_errors=True) on a file above: a directory of that name is not
                # ours to delete, so it is left alone (a symlink is removed, never its target).
                if path.is_symlink() or not path.is_dir():
                    path.unlink(missing_ok=True)
            self.graph_dir.mkdir(exist_ok=True)
            for old in self.graph_dir.glob("day_*.json"):
                old.unlink()
        except BaseException as exc:
            self.close_while_raising(exc)
            raise

    def _write(self, stream: str, record: dict) -> None:
        self._files[stream].write(dumps(record) + "\n")

    def event(self, record: dict) -> None:
        self._write("events", record)

    def measure(self, record: dict) -> None:
        self._write("measures", record)

    def tone(self, record: dict) -> None:
        self._write("tone", record)

    def resource(self, record: dict) -> None:
        self._write("resources", record)

    def graph_snapshot(self, day: int, snapshot: dict) -> None:
        path = self.graph_dir / f"day_{day:02d}.json"
        path.write_text(dumps(snapshot, indent=2) + "\n", encoding="utf-8")

    def _close_streams(self, keys, first: BaseException | None = None) -> None:
        """Close the streams named (those not closed already), every one even when closing one
        fails (its flush on a full disk, say); then raise the first error, if any (`first`, an
        error the caller already met, counts as earliest). An interrupt (a BaseException that is
        not an Exception: Ctrl-C, SIGTERM) is raised before an error that came earlier, which goes
        with it as a note, so a Ctrl-C is never lost behind an OSError."""
        for key in keys:
            f = self._files[key]
            if f.closed:
                continue
            try:
                f.close()
            except BaseException as exc:  # noqa: BLE001 - raised below, once every stream is closed
                if first is None:
                    first = exc
                elif isinstance(first, Exception) and not isinstance(exc, Exception):
                    exc.add_note(f"before it, closing a run log failed: {type(first).__name__}: {first}")
                    first = exc
        if first is not None:
            raise first

    def close_data_streams(self) -> None:
        """Flush events.jsonl, then close the other streams (measures, tone, resources): done
        before the run's `run_end` is written, so a failure here can still be logged in it. The
        closes are tried even when the flush fails; errors are raised as by `_close_streams`."""
        first: BaseException | None = None
        try:
            self._files["events"].flush()
        except BaseException as exc:  # noqa: BLE001 - raised once the others are closed
            first = exc
        self._close_streams([k for k in self._files if k != "events"], first)

    def close(self) -> None:
        """Close every stream still open (after `close_data_streams`, events.jsonl alone) and mark
        the logger closed, even when closing one fails; then raise the error (`_close_streams`).
        Closing it again does nothing."""
        if self.closed:
            return
        self.closed = True
        self._close_streams(list(self._files))

    def close_while_raising(self, exc: BaseException) -> None:
        """`close`, while `exc` is on its way out: an error closing the logs is added to `exc` as a
        note instead of replacing it, so the caller still sees `exc`. An interrupt while closing
        is not caught."""
        try:
            self.close()
        except Exception as close_exc:  # noqa: BLE001 - recorded on the exception that goes on
            exc.add_note(f"closing the run's logs also failed: {type(close_exc).__name__}: {close_exc}")


def run_end(run_dir: Path) -> dict | None:
    """The run's `run_end` event: the last line of its events.jsonl, if that is one.

    None when there is no such file, or its last line is not a complete `run_end` record (the
    run is still going, or was killed, possibly mid-write, which leaves a last line that does not
    parse). Reads only the end of the file.
    """
    path = Path(run_dir) / "events.jsonl"
    try:
        with path.open("rb") as fh:
            tail, pos = b"", fh.seek(0, 2)
            while pos > 0 and b"\n" not in tail.rstrip():  # rstrip(): all trailing whitespace
                step = min(65536, pos)
                pos -= step
                fh.seek(pos)
                tail = fh.read(step) + tail
    except OSError:
        return None
    try:
        record = json.loads(tail.rstrip().rsplit(b"\n", 1)[-1])
    except ValueError:
        return None
    return record if isinstance(record, dict) and record.get("type") == "run_end" else None


# Fields of config.resolved.yaml that differ between runs of one config: `seeds` (`--seed`
# replaces the seeds run, and adding a seed is no edit of the configuration). Nothing else does:
# every run of a condition is written from the same condition config.
PER_RUN_CONFIG_KEYS = ("seeds",)


def resolved_config_yaml(cfg: Any) -> str:
    """The text of the config.resolved.yaml a run of `cfg` (an ExperimentConfig) writes."""
    return yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=True)


def config_digest(data: Any) -> str | None:
    """The SHA-256 (hex) of a resolved config as read back from config.resolved.yaml, as
    sorted-key compact JSON without its per-run fields (`PER_RUN_CONFIG_KEYS`): equal for every
    run of one condition of one config. None if `data` is not a mapping or not JSON-writable."""
    if not isinstance(data, dict):
        return None
    try:
        text = json.dumps({k: v for k, v in data.items() if k not in PER_RUN_CONFIG_KEYS},
                          sort_keys=True, separators=(",", ":"))  # fmt: skip
    except (ValueError, TypeError, RecursionError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def saved_config_digest(run_dir: Path) -> str | None:
    """`config_digest` of the run's config.resolved.yaml; None if it is missing or unreadable."""
    try:
        data = yaml.safe_load((Path(run_dir) / "config.resolved.yaml").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, RecursionError, yaml.YAMLError):
        return None
    return config_digest(data)
