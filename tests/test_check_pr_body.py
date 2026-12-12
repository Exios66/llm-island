import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_pr_body", ROOT / "scripts" / "check_pr_body.py")
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

DEFAULTS = {
    "Summary": "Run view shows the seed in the status line.",
    "Why": "Reviewers could not tell which seed produced a run.",
    "What changed": "- `src/view.py`: print the seed in the status line.",
    "Evidence": (
        "![Run view before (left) and after (right): the status line now shows the seed]"
        "(https://github.com/user-attachments/assets/abc.png)\n"
        "![pytest -q: 337 passed](https://github.com/user-attachments/assets/def.png)"
    ),
    "How it was verified": "- `python -m pytest -q`: 337 passed",
    "Risks and follow-ups": "None known.",
    "Checklist": "- [x] Every claim above has a screenshot or recording under Evidence.\n- [X] Tests were run on the PR's head commit.",
}
ORDER = list(DEFAULTS)


def body(order=None, drop=(), **over):
    sections = {**DEFAULTS, **{k.replace("_", " "): v for k, v in over.items()}}
    parts = [f"## {n}\n<!-- guidance -->\n{sections[n]}\n" for n in (order or ORDER) if n not in drop]
    return "\n".join(parts)


SRC = ["src/view.py", "docs/pull-requests.md"]
DOCS = ["docs/pull-requests.md", "README.md"]
VIDEO = "https://github.com/user-attachments/assets/1234-abcd"

CASES = [
    ("good body", body(), SRC, None),
    ("missing section", body(drop=["Why"]), SRC, "Missing section: '## Why'"),
    ("sections out of order", body(order=ORDER[:1] + ORDER[2:3] + ORDER[1:2] + ORDER[3:]), SRC, "out of order"),
    ("empty evidence", body(Evidence=""), SRC, "'Evidence' is empty"),
    ("generic alt text", body(Evidence=DEFAULTS["Evidence"] + "\n![Screenshot 2026-12-01 at 10.00.00](https://x.io/a.png)"), SRC, "generic"),
    ("http image", body(Evidence=DEFAULTS["Evidence"] + "\n![Status line now shows the seed value](http://x.io/a.png)"), SRC, "must use https"),
    ("code change without test log", body(Evidence="![Status line now shows the seed value](https://x.io/a.png)"), SRC, "test-log screenshot"),
    ("no changed-files list needs test log", body(Evidence="![Status line now shows the seed value](https://x.io/a.png)"), None, "test-log screenshot"),
    ("docs-only without test log passes", body(Evidence="![Guide page now explains render_log.py](https://x.io/a.png)"), DOCS, None),
    ("unchecked box", body(Checklist="- [x] Every claim above has a screenshot.\n- [ ] Tests were run on the PR's head commit."), SRC, "not checked: 'Tests were run"),
    ("verification without command", body(How_it_was_verified="Ran the whole suite, 337 passed."), SRC, "command in backticks"),
    ("verification without number", body(How_it_was_verified="- `python -m pytest -q`: all green"), SRC, "number"),
    ("placeholder TODO", body(Why="TODO"), SRC, "only placeholder"),
    ("none known risks passes", body(Risks_and_follow_ups="None known."), SRC, None),
    ("bare user-attachments video passes", body(Evidence=f"Recording of a full run:\n\n{VIDEO}\n\n![pytest -q: 337 passed](https://x.io/t.png)"), SRC, None),
    ("html comments only", "<!-- Summary -->\n<!-- ## Why -->\n<!-- everything is commented out -->", SRC, "Missing section"),
    ("session link", body(Summary="See https://claude.ai/code/" + "session_01Abc for context."), SRC, "AI assistant session"),
]


@pytest.mark.parametrize("name,text,changed,expected", CASES, ids=[c[0] for c in CASES])
def test_check(name, text, changed, expected):
    problems = checker.check(text, changed)
    if expected is None:
        assert problems == []
    else:
        assert any(expected in p for p in problems), problems


def test_cli_output_and_exit_codes(tmp_path):
    script = str(ROOT / "scripts" / "check_pr_body.py")
    ok = subprocess.run([sys.executable, script], input=body(), capture_output=True, text=True)
    assert (ok.returncode, ok.stdout) == (0, "The pull request description follows the template.\n")
    bad = subprocess.run([sys.executable, script], input="nothing", capture_output=True, text=True)
    assert bad.returncode == 1
    lines = bad.stdout.splitlines()
    assert lines[0] == "The pull request description does not follow the template:"
    assert all(ln.startswith("- ") for ln in lines[1:])


def test_render_log_smoke(tmp_path):
    log = tmp_path / "t.log"
    log.write_text("\x1b[1m\x1b[32m337 passed\x1b[0m in 1.2s <ok>\n\x1b[31mred\x1b[0m\n")
    out = tmp_path / "out.png"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "render_log.py"), str(log), str(out), "--title", "$ pytest -q"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    produced = [p for p in (out, out.with_suffix(".html")) if p.exists()]
    assert produced and produced[0].stat().st_size > 0
    if produced[0].suffix == ".html":
        page = produced[0].read_text()
        assert "337 passed" in page and "&lt;ok&gt;" in page
