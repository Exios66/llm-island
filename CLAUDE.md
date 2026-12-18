# Working in this repository

## Tests: run the cheapest gate that answers the question, once per tree

Waiting on a test run is the largest cost of a change here. The table in README.md
("Testing", "Which gate, when") has the figures; in short:

- **While editing:** `python -m pytest -q -x tests/test_<area>.py`, with `-k` to narrow. Not the whole suite.
- **Before each push:** `make check` (ruff, then `scripts/ci fast --base origin/staging`).
- **A PR's test log, once, at its final head:** `scripts/ci full`. Do not run the serial
  `python -m pytest -q`: it runs the same tests on one core, three to four times slower.
- **Outputs unchanged?** Only when `src/` or `configs/` changed: `scripts/ci identity --base origin/staging`.
  Do not probe the base tree by hand: its digest is cached, and the command probes only what changed.
- **Timing runs** (`taskset -c 0,1 scripts/ci fast`, alternating with the base): only when the
  change touches `tests/`, `scripts/ci` or makes the code under test slower.
- **`scripts/ci deep`:** before `staging` is merged to `main`, not per PR.

And:

- Do not re-run a gate on a tree it already passed on; the same tree gives the same result. After a
  review fix, re-run only the gates the fix can affect, plus `make check`.
- Run anything over about a minute in the background and get on with other work; do not `sleep`
  to wait for it.
- Every gate, and plain `pytest` (through `tests/conftest.py`), tests this checkout's `src/`, even
  where an editable install points at another worktree. A script of your own that imports the
  package needs `PYTHONPATH=src`.
