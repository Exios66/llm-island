import importlib.util
import math
import os
import shutil
import subprocess
import sys
import time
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
    "Checklist": "\n".join(f"- [x] {i}" for i in checker.REQUIRED_CHECKLIST),
}
LOG_IMG = "![pytest -q: 337 passed](https://github.com/user-attachments/assets/def.png)"
BEHAVIOUR_IMG = "![Run view after the change: the status line now shows the seed](https://x.io/a.png)"
SESSION = "https://claude." + "ai/code/" + "session"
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
    ("code change without test log", body(Evidence=BEHAVIOUR_IMG), SRC, "test-log screenshot"),
    ("no changed-files list needs test log", body(Evidence=BEHAVIOUR_IMG), None, "test-log screenshot"),
    ("docs-only without test log passes", body(Evidence="![Guide page now explains render_log.py](https://x.io/a.png)", How_it_was_verified="- `python scripts/check_pr_body.py`: exit 0"), DOCS, None),
    ("unchecked box", body(Checklist=DEFAULTS["Checklist"] + "\n- [ ] Tests were run on the PR's head commit."), SRC, "not checked: 'Tests were run"),
    ("verification without command", body(How_it_was_verified="Ran the whole suite, 337 passed."), SRC, "command in backticks"),
    ("verification without number", body(How_it_was_verified="- `python -m pytest -q`: all green"), SRC, "number"),
    ("placeholder TODO", body(Why="TODO"), SRC, "only placeholder"),
    ("none known risks passes", body(Risks_and_follow_ups="None known."), SRC, None),
    ("bare user-attachments video passes", body(Evidence=f"Recording of a full run:\n\n{VIDEO}\n\n{LOG_IMG}"), SRC, None),
    ("html comments only", "<!-- Summary -->\n<!-- ## Why -->\n<!-- everything is commented out -->", SRC, "Missing section"),
    ("session link", body(Summary="See " + SESSION + "_01Abc for context."), SRC, "link to an AI assistant"),
]

FENCE = "```"


def ev(text):
    return body(Evidence=text)


FIXES = [
    # 1: code fences and inline code are not evidence
    ("1 images in fence", ev(f"{FENCE}\n{BEHAVIOUR_IMG}\n{LOG_IMG}\n{FENCE}"), SRC, "no screenshot or recording"),
    ("1 img tag in fence", ev(f"{FENCE}\n<img alt='pytest -q: 337 passed' src='https://e.com/a.png'>\n{FENCE}\n{BEHAVIOUR_IMG}"), SRC, "test-log screenshot"),
    ("1 images in tilde fence", ev(f"~~~\n{BEHAVIOUR_IMG}\n{LOG_IMG}\n~~~"), SRC, "no screenshot or recording"),
    ("1 images in inline code", ev(f"`{BEHAVIOUR_IMG}` `{LOG_IMG}`"), SRC, "no screenshot or recording"),
    ("1 tilde does not close backtick fence", ev(f"{FENCE}\n~~~\n{BEHAVIOUR_IMG}\n{LOG_IMG}"), SRC, "no screenshot or recording"),
    # 2: separate behaviour proof, strict test-log alt
    ("2 single image for both", ev(LOG_IMG), SRC, "behaviour screenshot"),
    ("2 llm-island alt is not a test log", ev("![llm-island homepage screenshot look OK](https://e.com/a.png)\n" + BEHAVIOUR_IMG), SRC, "test-log screenshot"),
    ("2 passed without digit", ev("![pytest -q: all passed fine](https://e.com/a.png)\n" + BEHAVIOUR_IMG), SRC, "test-log screenshot"),
    ("2 bare OK without count", ev("![pytest -q finished OK today](https://e.com/a.png)\n" + BEHAVIOUR_IMG), SRC, "test-log screenshot"),
    ("2 failed count is a result", ev("![pytest -q: 2 failed](https://e.com/a.png)\n" + BEHAVIOUR_IMG), SRC, None),
    ("2 unittest OK (n tests)", ev("![python -m unittest: OK (12 tests)](https://e.com/a.png)\n" + BEHAVIOUR_IMG), SRC, None),
    ("2 video as behaviour", ev(f"{VIDEO}\n{LOG_IMG}"), SRC, None),
    # 3: real attribute parsing
    ("3 data-src", ev('<img data-src="https://ok.io/a.png" src="http://bad.io/a.png" alt="Run view after the change shows seed">\n' + LOG_IMG), SRC, "must use https"),
    ("3 alt inside title", ev("<img title=\"alt='pytest -q: 337 passed'\" src=https://e.com/a.png>\n" + BEHAVIOUR_IMG), SRC, "alt text"),
    ("3 gt inside quoted value", ev('<img title="a>b" alt="Run view after the change shows seed" src="http://bad.io/x.png">\n' + LOG_IMG), SRC, "must use https"),
    ("3 markdown inside attribute", ev('<img title="![Run view after the change](https://x.io/a.png)" src="https://x.io/b.png" alt="">\n' + LOG_IMG), SRC, "alt text"),
    ("3 img tag good", ev('<img alt="Run view after the change shows seed" src="https://x.io/a.png" />\n' + LOG_IMG), SRC, None),
    ("3 video source tag", ev('<video controls><source src="https://x.io/a.mp4"></video>\n' + LOG_IMG), SRC, None),
    # 4: unclosed comment hides the rest
    ("4 unclosed comment hides evidence", body(drop=["Evidence", "How it was verified", "Risks and follow-ups", "Checklist"]) + "\n<!-- ## Evidence\n" + DEFAULTS["Evidence"], SRC, "Missing section: '## Evidence'"),
    ("4 comment around fence", ev("<!--\n" + FENCE + "\n-->\n" + BEHAVIOUR_IMG + "\n" + LOG_IMG), SRC, None),
    # 6: session link variants
    ("6 no suffix", body(Summary=SESSION + "/abc"), SRC, "link to an AI assistant"),
    ("6 query", body(Summary=SESSION + "?id=1"), SRC, "link to an AI assistant"),
    ("6 end of line", body(Summary=SESSION), SRC, "link to an AI assistant"),
    ("6 percent encoded", body(Summary=SESSION.replace("s", "%73")), SRC, "link to an AI assistant"),
    ("6 numeric entity in word", body(Summary=SESSION.replace("session", "sess&#105;on")), SRC, "link to an AI assistant"),
    ("6 zero width", body(Summary=SESSION.replace("session", "ses\u200bsion")), SRC, "link to an AI assistant"),
    ("6 word joiner and bom", body(Summary=SESSION.replace("code", "co⁠de﻿")), SRC, "link to an AI assistant"),
    ("6 uppercase", body(Summary=SESSION.upper()), SRC, "link to an AI assistant"),
    ("6 claude.com host", body(Summary=SESSION.replace(".ai", ".com")), SRC, "link to an AI assistant"),
    ("6 in html comment", body(Summary="ok <!-- " + SESSION + " -->"), SRC, "link to an AI assistant"),
    # 7: unknown / duplicate headings
    ("7 extra heading", body() + "\n## Notes\nsomething\n", SRC, "Unknown section: '## notes'"),
    ("7 duplicate heading", body() + "\n## Summary\nAgain.\n", SRC, "Duplicate section: '## summary'"),
    ("7 stray heading hides unchecked boxes", body() + "\n## Extra\n- [ ] not done\n", SRC, "Unknown section"),
    ("7 stray heading in evidence", body(Evidence=DEFAULTS["Evidence"] + "\n## Gallery\n"), SRC, "Unknown section"),
    # 8: checklist
    ("8 double-space box", body(Checklist=DEFAULTS["Checklist"] + "\n- [  ] one more"), SRC, "not checked: 'one more'"),
    ("8 dash box", body(Checklist=DEFAULTS["Checklist"] + "\n- [-] one more"), SRC, "not checked: 'one more'"),
    ("8 ordered box", body(Checklist=DEFAULTS["Checklist"] + "\n1. [ ] one more"), SRC, "not checked: 'one more'"),
    ("8 empty box", body(Checklist=DEFAULTS["Checklist"] + "\n- [] one more"), SRC, "not checked: 'one more'"),
    ("8 spaced x is not ticked", body(Checklist=DEFAULTS["Checklist"] + "\n- [ x ] one more"), SRC, "not checked: 'one more'"),
    ("8 only one item", body(Checklist="- [x] " + checker.REQUIRED_CHECKLIST[0]), SRC, "missing the required item"),
    ("8 required item unticked", body(Checklist=DEFAULTS["Checklist"].replace("- [x] Tests", "- [ ] Tests")), SRC, "not checked: 'Tests were run"),
    ("8 extra ticked item ok", body(Checklist=DEFAULTS["Checklist"] + "\n- [x] and more"), SRC, None),
    # 9: weak content
    ("9 lorem ipsum", body(Why="Lorem ipsum dolor sit amet"), SRC, "placeholder"),
    ("9 single x", body(Summary="x"), SRC, "placeholder"),
    ("9 repeated-letter alt", ev("![aaaaaaaaaaaaaaaa](https://e.com/a.png)\n" + LOG_IMG), SRC, "alt text"),
    ("9 two-word alt", ev("![aaaaaaaaaaaaaaaa bbbbbbbb](https://e.com/a.png)\n" + LOG_IMG), SRC, "alt text"),
    ("9 failed run is not verification", body(How_it_was_verified="- `pytest` 12 failed"), SRC, "number"),
    ("9 fractions are not results", body(How_it_was_verified="- `x` and 3/4 coffees"), SRC, "number"),
    ("9 command and result on different lines", body(How_it_was_verified="Ran `pytest`.\nThen 337 passed."), SRC, "same line"),
    # 10: http outside evidence
    ("10 http image in summary", body(Summary="Tracker ![pixel for the tracker](http://t.io/p.png)"), SRC, "must use https"),
    ("10 http img tag in risks", body(**{"Risks and follow-ups": '<img src="http://t.io/p.png" alt="x">'}), SRC, "must use https"),
    # 11: docs-only exemption
    ("11 docs script is code", body(Evidence=BEHAVIOUR_IMG), ["docs/gen.py"], "test-log screenshot"),
    ("11 empty changed list", body(Evidence=BEHAVIOUR_IMG), [], "changed files is empty"),
    ("11 empty changed list needs log", body(Evidence=BEHAVIOUR_IMG), [], "test-log screenshot"),
    ("11 dotdot path", body(Evidence=BEHAVIOUR_IMG), ["docs/../x.py"], "test-log screenshot"),
    ("11 nested markdown ok", body(Evidence=BEHAVIOUR_IMG, How_it_was_verified="- `python scripts/check_pr_body.py`: exit 0"), ["docs/a/b.md"], None),
    # 12: fence tracking
    ("12 tilde inside backtick fence", ev(f"{FENCE}\n~~~\n## Gallery\n{FENCE}\n{BEHAVIOUR_IMG}\n{LOG_IMG}"), SRC, None),
    ("12 backtick inside tilde fence", ev(f"~~~\n{FENCE}\n~~~\n{BEHAVIOUR_IMG}\n{LOG_IMG}"), SRC, None),
    ("12 heading in fence ignored", body(Summary=f"{FENCE}\n## Notes\n{FENCE}\nReal summary text."), SRC, None),
    # 13: required checklist items accept a suffix, and "/" spacing is normalised
    ("13 suffix after head commit", body(Checklist=DEFAULTS["Checklist"].replace("head commit.", "head commit (abc123).")), SRC, None),
    ("13 no spaces around slash", body(Checklist=DEFAULTS["Checklist"].replace("events.jsonl / measures.jsonl", "events.jsonl/measures.jsonl")), SRC, None),
    ("13 unticked suffix item", body(Checklist=DEFAULTS["Checklist"].replace("- [x] Tests were run on the PR's head commit.", "- [ ] Tests were run on the PR's head commit (abc123).")), SRC, "not checked"),
    ("13 malformed box", body(Checklist=DEFAULTS["Checklist"].replace("- [x] Tests were run", "- [x Tests were run")), SRC, "missing the required item"),
    ("13 prefix is not a word-prefix", body(Checklist=DEFAULTS["Checklist"].replace("head commit.", "head commitment.")), SRC, "missing the required item"),
    # 14: zero passed is not a result
    ("14 zero passed alt", body(Evidence=BEHAVIOUR_IMG + "\n![pytest -q: 0 passed](https://x.io/b.png)"), SRC, "test-log screenshot"),
    ("14 zero passed verified", body(How_it_was_verified="- `python -m pytest -q`: 0 passed"), SRC, "number"),
    ("14 ten passed ok", body(How_it_was_verified="- `python -m pytest -q`: 10 passed"), SRC, None),
    ("14 failed alt is a test log", body(Evidence=BEHAVIOUR_IMG + "\n![pytest -q: 3 failed, 5 passed](https://x.io/b.png)"), SRC, None),
    ("16 zero passed with failures is no result", body(How_it_was_verified="- `python -m pytest -q`: 0 passed, 5 failed"), SRC, "number"),
    ("16 zero of five is no result", body(How_it_was_verified="- `python -m pytest -q`: 0/5 passed"), SRC, "number"),
    ("16 five of zero is no result", body(How_it_was_verified="- `python -m pytest -q`: 5/0 passed"), SRC, "number"),
    ("16 three of five is a partial pass", body(How_it_was_verified="- `python -m pytest -q`: 3/5 passed"), SRC, "number"),
    ("16 five of five ok", body(How_it_was_verified="- `python -m pytest -q`: 5/5 passed"), SRC, None),
    ("16 partial fraction plus real result ok", body(How_it_was_verified="- `python -m pytest -q`: 3/5 passed, then 12 passed"), SRC, None),
    ("20 same url for log and behaviour", body(Evidence="![Run view after the change shows the seed](https://x.io/a.png)\n![pytest -q: 337 passed](https://x.io/a.png)"), SRC, "behaviour screenshot"),
    ("20 same url log first", body(Evidence="![pytest -q: 337 passed](https://x.io/a.png)\n![Run view after the change shows the seed](https://x.io/a.png)"), SRC, "behaviour screenshot"),
    ("22 huge n/m fraction does not abort", body(How_it_was_verified="- `python -m pytest -q`: " + "9" * 5000 + "/" + "9" * 5000 + " passed"), SRC, None),
    ("22 huge unequal fraction is a partial pass", body(How_it_was_verified="- `python -m pytest -q`: " + "9" * 5000 + "/" + "9" * 4999 + "8 passed"), SRC, "number"),
    ("22 leading zeros compare equal", body(How_it_was_verified="- `python -m pytest -q`: 05/5 passed"), SRC, None),
    ("23 same url with other host case is one image", body(Evidence="![Run view after the change shows the seed](https://X.io/a.png)\n![pytest -q: 337 passed](https://x.IO/a.png)"), SRC, "behaviour screenshot"),
    ("23 same url with other scheme case is one image", body(Evidence="![Run view after the change shows the seed](HTTPS://x.io/a.png)\n![pytest -q: 337 passed](https://x.io/a.png)"), SRC, "behaviour screenshot"),
    ("23 path case still distinguishes images", body(Evidence="![Run view after the change shows the seed](https://x.io/A.png)\n![pytest -q: 337 passed](https://x.io/a.png)"), SRC, None),
    ("21 docs-only lone log image fails", body(Evidence=LOG_IMG, How_it_was_verified="- `python scripts/check_pr_body.py`: exit 0"), DOCS, "behaviour screenshot"),
    ("21 docs-only message has no log wording", body(Evidence=LOG_IMG), DOCS, "does not count"),
    ("21 docs-only log plus behaviour ok", body(Evidence=BEHAVIOUR_IMG + "\n" + LOG_IMG), DOCS, None),
    ("17 bracketed alt text is an image", body(Evidence="![Run view [new] of the whole thing after the change](https://x.io/a.png)\n" + LOG_IMG), SRC, None),
    ("17 escaped bracket in alt is an image", body(Evidence="![Run view a \\] b after the change](https://x.io/a.png)\n" + LOG_IMG), SRC, None),
    ("17 deeply nested alt is not an image", body(Evidence="![a [[[[b]]]] c](https://x.io/a.png)\n" + LOG_IMG), SRC, "behaviour screenshot"),
    ("18 heading indented by three spaces", body(Summary="Text\n   ## Extra"), SRC, "Unknown section"),
    ("18 heading indented by four spaces is not one", body(Summary="Text\n    ## Extra"), SRC, None),
    ("18 tab indented heading is not one", body(Summary="Text\n\t## Extra"), SRC, None),
    ("19 OK zero tests is no result", body(How_it_was_verified="- `python -m unittest`: OK (0 tests)"), SRC, "number"),
    ("19 OK ten tests is a result", body(How_it_was_verified="- `python -m unittest`: OK (10 tests)"), SRC, None),
    ("19 OK zero tests alt is no log", body(Evidence=BEHAVIOUR_IMG + "\n![unittest: OK (0 tests)](https://x.io/b.png)"), SRC, "test-log screenshot"),
    ("14 failed only alt is a test log", body(Evidence=BEHAVIOUR_IMG + "\n![pytest -q: 3 failed](https://x.io/b.png)"), SRC, None),
    # 15: comment markers inside code are literal text
    ("15 open marker in inline code", body(Summary="The `<!--` token."), SRC, None),
    ("15 open marker in double-backtick span", body(Summary="The ``a ` <!-- b`` token."), SRC, None),
    ("15 multi-line span does not shield a comment", body(Summary="The `a\n<!-- b` token."), SRC, "Missing section"),
    ("15 open marker in backtick fence", body(Summary="Text\n```\n<!--\n```\nMore text"), SRC, None),
    ("15 open marker in tilde fence", body(Summary="Text\n~~~\n<!--\n~~~\nMore text"), SRC, None),
    ("15 closed comment hides fence marker", body(Summary="Text <!-- ```\n-->\nMore text"), SRC, None),
    ("15 comment hides fence and heading", body(Summary="Text\n<!--\n```\n-->\n## Bogus\nMore"), SRC, "Unknown section"),
    ("15 unclosed comment outside code still hides rest", body(Summary="Text <!-- oops"), SRC, "Missing section"),
    ("15 unmatched backtick does not shield comment", body(Summary="a ` b <!-- oops"), SRC, "Missing section"),
    ("15 span does not cross a blank line", body(Summary="a ` b\n\n<!-- oops"), SRC, "Missing section"),
    ("15 span across list item hides checklist", body(Checklist="`\n- y\n<!--\n" + DEFAULTS["Checklist"] + "\n-->\n`"), SRC, "Checklist has no items"),
    ("15 escaped backtick does not shield", body(Checklist="\\` <!--\n" + DEFAULTS["Checklist"] + "\n--> `"), SRC, "Checklist has no items"),
    ("15 double-escaped backtick does shield", body(Summary="a \\\\`<!--` b"), SRC, None),
    ("15 unclosed comment hides later sections", body(Evidence=BEHAVIOUR_IMG + "\n" + LOG_IMG + "\n<!--"), SRC, "Missing section: '## How it was verified'"),
    # 16: a recording's extension ends its URL path (CodeAnt #28, C)
    ("16 extension inside a longer name", ev("[run](https://e.com/video.mp4.exe)\n" + LOG_IMG), SRC, "behaviour screenshot"),
    ("16 extension then more letters", ev("[run](https://e.com/video.mp4x)\n" + LOG_IMG), SRC, "behaviour screenshot"),
    ("16 extension in a directory name", ev("[run](https://e.com/clip.gif/page.html)\n" + LOG_IMG), SRC, "behaviour screenshot"),
    ("16 extension then a query", ev("[run](https://e.com/video.mp4?raw=1)\n" + LOG_IMG), SRC, None),
    ("16 extension then a fragment", ev("[run](https://e.com/video.MOV#t=5)\n" + LOG_IMG), SRC, None),
    ("16 extension then a title", ev('[run](<https://e.com/video.webm> "the run")\n' + LOG_IMG), SRC, None),
    # 17: the test command is a whole word (CodeAnt #28, D)
    ("17 pytest inside a word", ev("![notpytest -q: 12 passed](https://e.com/a.png)\n" + BEHAVIOUR_IMG), SRC, "test-log screenshot"),
    ("17 pytest as a prefix", ev("![pytestish run: 12 passed](https://e.com/a.png)\n" + BEHAVIOUR_IMG), SRC, "test-log screenshot"),
    ("17 scripts/ci inside a word", ev("![myscripts/ci fast: 12 passed](https://e.com/a.png)\n" + BEHAVIOUR_IMG), SRC, "test-log screenshot"),
    ("17 unittest inside a word", ev("![python -m unittests: OK (12 tests)](https://e.com/a.png)\n" + BEHAVIOUR_IMG), SRC, "test-log screenshot"),
    ("17 scripts/ci passes", ev("![scripts/ci fast: 1061 passed](https://e.com/a.png)\n" + BEHAVIOUR_IMG), SRC, None),
    ("17 ./scripts/ci passes", ev("![./scripts/ci fast: 1061 passed](https://e.com/a.png)\n" + BEHAVIOUR_IMG), SRC, None),
    ("17 python -m pytest passes", ev("![python -m pytest -q: 1061 passed](https://e.com/a.png)\n" + BEHAVIOUR_IMG), SRC, None),
]


@pytest.mark.parametrize("name,text,changed,expected", CASES + FIXES, ids=[c[0] for c in CASES + FIXES])


def test_check(name, text, changed, expected):
    problems = checker.check(text, changed)
    if expected is None:
        assert problems == []
    else:
        assert any(expected in p for p in problems), problems


def test_cli_output_and_exit_codes(tmp_path, monkeypatch):
    # CI sets PR_BODY (and CHANGED_FILES), which the CLI prefers over stdin; the test must not inherit them.
    monkeypatch.setenv("PR_BODY", "nothing")
    monkeypatch.setenv("CHANGED_FILES", "x")
    ok = run_cli(stdin_text=body())
    assert (ok.returncode, ok.stdout) == (0, "The pull request description follows the template.\n")
    bad = run_cli(stdin_text="nothing")
    assert bad.returncode == 1
    lines = bad.stdout.splitlines()
    assert lines[0] == "The pull request description does not follow the template:"
    assert all(ln.startswith("- ") for ln in lines[1:])


def test_render_log_smoke(tmp_path):
    log = tmp_path / "t.log"
    log.write_text("\x1b[1m\x1b[32m337 passed\x1b[0m in 1.2s <ok>\n\x1b[31mred\x1b[0m\n")
    out = tmp_path / "out.png"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "render_log.py"), str(log), str(out), "--title", "$ pytest -q"],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    produced = [p for p in (out, out.with_suffix(".html")) if p.exists()]
    assert produced and produced[0].stat().st_size > 0
    if produced[0].suffix == ".html":
        page = produced[0].read_text()
        assert "337 passed" in page and "&lt;ok&gt;" in page


def run_cli(args=(), env_extra=None, stdin_text=""):
    env = {k: v for k, v in __import__("os").environ.items() if k not in ("PR_BODY", "CHANGED_FILES")}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "check_pr_body.py"), *args],
                          input=stdin_text, capture_output=True, text=True, env=env, check=False)


def test_template_fails_only_as_unfilled():
    template = (ROOT / ".github" / "pull_request_template.md").read_text()
    problems = checker.check(template, SRC)
    assert problems
    assert not any("link to an AI assistant" in p for p in problems), problems


def test_template_checklist_matches_required_items():
    template = (ROOT / ".github" / "pull_request_template.md").read_text()
    items = [m[1] for m in map(checker.parse_checkbox, template.splitlines()) if m]
    assert items == checker.REQUIRED_CHECKLIST


HOST_NEEDLES = ("claude." + "ai/code/" + "session", "claude." + "ai/", "//claude." + "ai")  # built from parts
# Every tracked file that decodes as UTF-8 text is scanned, whatever its name (no suffix list:
# .gitignore, LICENSE files, .svg, .ts ...); binaries (a NUL byte, or not UTF-8) are skipped.
# Nothing is excluded: the vendored three.js and three.LICENSE hold no such URL.


def _text_of(path: Path) -> str | None:
    data = path.read_bytes()
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _ignored(rel: str, patterns: list[str]) -> bool:
    """Whether a path (relative, posix) is excluded by simple .gitignore patterns: `name/` for a
    directory anywhere, else a glob matched against the path or any of its parts."""
    import fnmatch

    parts = rel.split("/")
    for pat in patterns:
        if pat.endswith("/"):
            if any(fnmatch.fnmatch(d, pat.rstrip("/")) for d in parts[:-1]):
                return True
        elif fnmatch.fnmatch(rel, pat.lstrip("/")) or any(fnmatch.fnmatch(x, pat) for x in parts):
            return True
    return False


def repo_files(root: Path, git: str | None) -> list[Path]:
    """The repository's tracked files (`git ls-files`); without git, or outside a git checkout,
    every file under root minus .git/ and what .gitignore excludes. Local notes, evidence and
    other untracked files are never part of the repository's text."""
    if git is not None:
        r = subprocess.run([git, "ls-files", "-z"], cwd=root, capture_output=True, check=False)
        if r.returncode == 0:
            return [root / f for f in r.stdout.decode("utf-8", "surrogateescape").split("\0") if f]
    ignore = root / ".gitignore"
    patterns = [x.strip() for x in ignore.read_text().splitlines()] if ignore.is_file() else []
    patterns = [x for x in patterns if x and not x.startswith(("#", "!"))]
    out = []
    for path in root.rglob("*"):
        rel = path.relative_to(root).as_posix()
        if path.is_file() and ".git" not in path.parts and not _ignored(rel, patterns):
            out.append(path)
    return out


def files_with_host_url(root: Path, git: str | None) -> list[str]:
    found = []
    for path in repo_files(root, git):
        rel = path.relative_to(root).as_posix()
        text = _text_of(path) if path.is_file() else None
        if text is not None:
            if any(n in text.lower() for n in HOST_NEEDLES):
                found.append(rel)
    return found


def test_no_session_url_literal_in_repo():
    """No session link, and no URL on the Claude web app's host of any kind, in any tracked text
    file of the repository (untracked local notes are not the repository)."""
    assert files_with_host_url(ROOT, shutil.which("git")) == []


def test_host_url_scan_covers_tracked_files_only(tmp_path):
    """Both ways of listing the repository: git's tracked files, and the .gitignore-aware walk."""
    url = "see https://claude." + "ai/code here\n"
    (tmp_path / ".gitignore").write_text("notes/\n*.log\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "ok.py").write_text("x = 1\n")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "local.md").write_text(url)  # ignored: never scanned
    (tmp_path / "run.log").write_text(url)
    (tmp_path / "src" / "bad.js").write_text(url)
    for suffix in (".json", ".jsonl", ".cfg"):  # data and config files are text too
        (tmp_path / "src" / f"data{suffix}").write_text(url)
    (tmp_path / "src" / "NOTICE").write_text(url)  # no suffix
    (tmp_path / "src" / "pic.svg").write_text(url)  # a suffix nobody listed
    (tmp_path / "src" / "blob.bin").write_bytes(b"\x00\xff" + url.encode())  # binary: sniffed and skipped
    assert sorted(files_with_host_url(tmp_path, None)) == [
        "src/NOTICE", "src/bad.js", "src/data.cfg", "src/data.json", "src/data.jsonl", "src/pic.svg"]
    git = shutil.which("git")
    if git is None:
        return
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    subprocess.run([git, "init", "-q"], cwd=tmp_path, check=True, env=env)
    subprocess.run([git, "add", ".gitignore", "src/ok.py"], cwd=tmp_path, check=True, env=env)
    assert files_with_host_url(tmp_path, git) == []  # bad.js is untracked
    subprocess.run([git, "add", "src/bad.js", "src/data.json"], cwd=tmp_path, check=True, env=env)
    assert sorted(files_with_host_url(tmp_path, git)) == ["src/bad.js", "src/data.json"]  # tracked (staged) files are scanned


def test_cli_tty_without_input_exits_2(monkeypatch, capsys):
    monkeypatch.delenv("PR_BODY", raising=False)
    monkeypatch.delenv("CHANGED_FILES", raising=False)

    class Tty:
        def isatty(self):
            return True

        def read(self):
            raise AssertionError("must not block on a TTY")

    monkeypatch.setattr(sys, "stdin", Tty())
    assert checker.main([]) == 2
    err = capsys.readouterr().err
    assert "usage" in err.lower() and "PR_BODY" in err


def test_cli_missing_file_exits_2(tmp_path):
    r = run_cli(["--file", str(tmp_path / "nope.md")])
    assert r.returncode == 2


def test_cli_env_and_changed_files(tmp_path):
    changed = tmp_path / "c.txt"
    changed.write_text("docs/a.md\n")
    r = run_cli(["--changed-files", str(changed)], {"PR_BODY": body(Evidence=BEHAVIOUR_IMG, How_it_was_verified="- `python scripts/check_pr_body.py`: exit 0")})
    assert r.returncode == 0, r.stdout
    changed.write_text("")
    r = run_cli(["--changed-files", str(changed)], {"PR_BODY": body()})
    assert r.returncode == 1 and "changed files is empty" in r.stdout


LINEAR_UNITS = [
    "<a ", '<a "', "<a '", "<a \"x\" '", "<a href='x' <b ", "` ", "`` ` ", "<!-- ` ", "`<!--\n", "```\n<!--\n~~~\n",
    "` <!--", "`\n", "<!-- ", "![", "![a](", "![a](b ", "![a](b", "](a.mp4", "](a.mp4)", "](aaa", "\n", "## ", "## a ",
    "- [x] a ", "- [", "![[]", "![a [b] ", "![\\]", "![[[[[]", "[x] ", "] ", "1 ", "1/", "exit ", "\\`", "\\", "&#x", "%2", "\u200b",
    "https://github.com/user-attachments/assets/a \t", "\t ", "- [x] x\n",
]


# Growing an input LINEAR_GROWTH times costs about LINEAR_GROWTH times as much in a linear scan
# (up to about 28x measured, with allocation and cache effects), and its square (256x) in a quadratic
# one, such as a regex that backtracks over the rest of the text from every start. A ratio measured
# within one process does not depend on how loaded the machine is, so small inputs suffice. The
# limit sits between the two: a scan fails it once a quadratic part costs more than about 10-13% of
# it at LINEAR_SMALL chars (a planted one at a sixth of the heaviest units' cost measured 74-81).
LINEAR_SMALL, LINEAR_GROWTH = 2_000, 16
LINEAR_MAX_RATIO = 3 * LINEAR_GROWTH


def _unit_text(unit, size, padded):
    """`unit` repeated to `size` chars; `padded` ends it with a whitespace run an eighth as long."""
    text = unit * (size // len(unit))
    return text + " " * (size // 8) + "x" if padded else text


def _scan_calls(text):
    third = text[: len(text) * 3 // 10]
    return (
        lambda: checker.collect_media(text),
        lambda: checker.check("## Evidence\n" + text),
        lambda: checker.check("## Summary\n" + third + "\n## How it was verified\n" + third + "\n## Checklist\n" + third),
    )


def _growth(unit, padded, small_reps, big_reps):
    """Per scanning call, how many times slower the LINEAR_GROWTH times longer input is.

    Compares the fastest runs of each. The small and big runs alternate, so a change in machine load
    during the measurement slows both rather than only one.
    """
    small = _scan_calls(_unit_text(unit, LINEAR_SMALL, padded))
    big = _scan_calls(_unit_text(unit, LINEAR_SMALL * LINEAR_GROWTH, padded))
    ratios = []
    for calls in zip(small, big, strict=True):
        best = [math.inf, math.inf]
        for i in range(max(small_reps, big_reps)):
            for k, reps in enumerate((small_reps, big_reps)):
                if i < reps:
                    start = time.perf_counter()
                    calls[k]()
                    best[k] = min(best[k], time.perf_counter() - start)
        ratios.append(best[1] / best[0])
    return ratios


@pytest.mark.parametrize("unit", LINEAR_UNITS, ids=[repr(u) for u in LINEAR_UNITS])
def test_scanning_is_linear(unit):
    for padded in (False, True):
        ratios = _growth(unit, padded, small_reps=3, big_reps=2)
        if max(ratios) > LINEAR_MAX_RATIO:  # measure again, longer, so one descheduling cannot fail it
            ratios = _growth(unit, padded, small_reps=7, big_reps=7)
        assert max(ratios) <= LINEAR_MAX_RATIO, (padded, ratios)


def test_single_huge_whitespace_runs_are_linear():
    ws = " " * 200_000
    start = time.perf_counter()
    checker.check(f"## Evidence\n## a{ws}b\n- [x] a{ws}b\n![pytest{ws}x](https://x.io/a.png)\n1{ws}x")
    assert time.perf_counter() - start < 1.0


def test_media_scanners_match_documented_semantics():
    assert checker.md_images("x ![alt text](<https://a.io/i.png> \"t\") y") == [(2, 39, "alt text", "https://a.io/i.png")]
    assert checker.md_images("![a](") == []
    assert checker.md_images("![a [b] c](u)")[0][2:] == ("a [b] c", "u")
    assert checker.md_images("![a \\] c](u)")[0][2:] == ("a \\] c", "u")
    assert checker.media_links("[v](https://a.io/v.mp4?x=1) [w](https://a.io/w.txt)") == ["https://a.io/v.mp4"]
    assert checker.media_links("[v](https://a.io/v.mp4#t) [w](<https://a.io/w.gif> \"t\")") == [
        "https://a.io/v.mp4", "https://a.io/w.gif"]
    assert checker.media_links("[v](https://a.io/v.mp4.exe) [w](https://a.io/w.gifs) [x](a.gif/b)") == []
    assert checker.is_test_log("pytest -q: 3 passed") and checker.is_test_log("scripts/ci fast: 3 passed")
    assert not checker.is_test_log("notpytest -q: 3 passed") and not checker.is_test_log("xscripts/ci: 3 passed")
    assert checker.code_spans("a `b` ``c ` d`` e `f") == [(2, 5), (6, 15)]


def test_blank_tags_matches_html_tag_semantics():
    assert checker.blank_tags('x <img alt="a>b" src=y> z <a b') == "x   z <a b"
    assert checker.blank_tags("<a <b>") == " "
    assert checker.blank_tags("<a \"q <b>") == "<a \"q  "


# The CodeAnt review bot rewrites a description after it is opened.
BOT_TAIL = (
    "\n---\n_Generated by [Claude Code](https://example.invalid/code)_\n\n\n___\n\n"
    "## **CodeAnt-AI Description**\n**Summary line**\n\n### What Changed\n- a change\n\n### Impact\n"
    "<!-- note -->\n- an impact\n\n### Talking to CodeAnt AI\n<pre>\n<code>@codeant-ai: review</code>\n</pre>\n"
)


def wrapped(text, head="## **User description**\n", tail=BOT_TAIL):
    return head + text + tail


def test_wrapped_body_passes_when_user_section_is_valid():
    assert checker.check(wrapped(body()), SRC) == []
    assert checker.check(wrapped(body()).replace("\n", "\r\n"), SRC) == []
    assert checker.check(body() + BOT_TAIL, SRC) == []
    assert checker.check(wrapped(body(), tail=""), SRC) == []


def test_wrapped_body_with_invalid_user_section_fails_like_unwrapped():
    for bad in (body(drop=("Why",)), body(Checklist="- [ ] nope"), body() + "\n## Extra\nx\n"):
        plain = checker.check(bad, SRC)
        assert plain
        assert checker.check(wrapped(bad), SRC) == plain


def test_only_the_trailing_bot_block_is_ignored():
    fake = "___\n\n## **CodeAnt-AI Description**\nhidden\n"
    # fake heading mid-body, then real sections: still an unknown section
    assert any("codeant-ai description" in p for p in checker.check(body() + "\n" + fake + "\n## Extra\nx\n" + BOT_TAIL, SRC))
    mid = body(Checklist=DEFAULTS["Checklist"] + "\n\n" + fake)
    assert any("codeant-ai description" in p for p in checker.check(wrapped(mid), SRC))
    # author content after the heading cannot hide a section behind it
    hidden = body() + "\n___\n## **CodeAnt-AI Description**\n## Extra\nx\n"
    assert any("Unknown section" in p for p in checker.check(hidden, SRC))
    # bare heading without the ___ rule, wrong case, or a different rule line is not the bot block
    for tail in ("\n## **CodeAnt-AI Description**\nx\n", "\n___\n## **codeant-ai description**\nx\n", "\n---\n## **CodeAnt-AI Description**\nx\n", "\n___\ntext\n## **CodeAnt-AI Description**\nx\n"):
        assert any("Unknown section" in p for p in checker.check(body() + tail, SRC)), tail
    # the user header is only ignored as the very first line
    assert any("user description" in p for p in checker.check("\n## **User description**\n" + body(), SRC))
    assert any("user description" in p for p in checker.check(body() + "\n## **User description**\n", SRC))
    assert any("user description" in p for p in checker.check("## **User description** \n" + body(), SRC))


SECTIONS_ALL = checker.SECTIONS


def test_lone_user_description_line_is_ignored():
    problems = checker.check("## **User description**\n", SRC)
    assert problems == [f"Missing section: '## {n}'." for n in SECTIONS_ALL]
    assert checker.check("## **User description**", SRC) == problems


def test_session_link_inside_bot_block_still_fails():
    link = SESSION + "_01abc"
    assert any("session" in p for p in checker.check(wrapped(body(), tail=BOT_TAIL + link), SRC))


FOOTER = "\n---\n_Generated by [Claude Code](https://example.invalid/code)_\n"


def test_footer_may_sit_before_or_after_the_bot_block():
    block = BOT_TAIL.split("___", 1)[1]
    after = "## **User description**\n" + body() + "\n___" + block + "\n\n\n" + FOOTER
    assert checker.check(after, SRC) == []
    assert checker.check(after.replace("\n", "\r\n"), SRC) == []
    before = "## **User description**\n" + body() + FOOTER + "\n\n___" + block
    assert checker.check(before, SRC) == []
    assert checker.check(body() + FOOTER, SRC) == []
    # an invalid user section still fails the same way with the footer last
    bad = body(drop=("Why",))
    assert checker.check("## **User description**\n" + bad + "\n___" + block + FOOTER, SRC) == checker.check(bad, SRC)


FORGE = "\n___\n\n## **CodeAnt-AI Description**\n"


@pytest.mark.parametrize(
    "hidden,expected",
    [
        ("- [ ] Tests were run on the PR's head commit.\n", "task-list"),
        ("- [x] Tests were run on the PR's head commit.\n", "task-list"),
        ("1. [ ] unticked\n", "task-list"),
        ("![the picture of a thing](http://evil.example/a.png)\n", "https"),
        ("![the picture of a thing](https://evil.example/a.png)\n", "media"),
        ("<img alt='a picture of x' src='http://e.com/a.png'>\n", "https"),
        ("https://github.com/user-attachments/assets/1234-abcd\n", "media"),
        ("[clip](http://e.com/a.mp4)\n", "https"),
        ("AKIAIOSFODNN7EXAMPLE " + SESSION + "_01abc\n", "AI assistant coding session"),
    ],
)
def test_forged_bot_block_cannot_hide_hazards(hidden, expected):
    problems = checker.check(body() + FORGE + hidden, SRC)
    assert any(expected in p for p in problems), problems
    assert any(expected in p for p in checker.check(wrapped(body(), tail=FORGE + hidden), SRC))


def test_tail_hazards_inside_comment_or_fence_are_still_seen():
    for hidden in ("<!-- x -->\n- [ ] hidden\n", "```\n- [ ] hidden\n```\n", "<!--\n- [ ] hidden\n"):
        assert any("task-list" in p for p in checker.check(body() + FORGE + hidden, SRC)), hidden


def test_real_bot_block_without_hazards_passes():
    for text in (body() + BOT_TAIL, wrapped(body()), wrapped(body(), tail=BOT_TAIL + "\n\n" + FOOTER)):
        assert checker.check(text, SRC) == []
    link_tail = FORGE + "See [the dashboard](https://app.codeant.ai).\n"
    assert checker.check(body() + link_tail, SRC) == []


def test_lone_cr_and_session_link_in_wrapped_user_section():
    assert checker.check(wrapped(body()).replace("\n", "\r"), SRC) == []
    problems = checker.check(wrapped(body(Summary="see " + SESSION + "_01abc")), SRC)
    assert any("AI assistant coding session" in p for p in problems)


def test_comment_opened_before_forged_block_fails_closed():
    opened = body(Summary="text <!-- opened")
    problems = checker.check(opened + FORGE + "x\n", SRC)
    assert problems
    assert problems == checker.check(opened, SRC)


REF_IMG = "![a picture of a thing][r]\n\n[r]: http://evil.example/a.png\n"


@pytest.mark.parametrize(
    "hidden,expected",
    [
        (REF_IMG, "https"),
        ("![a picture of a thing][]\n\n[a picture of a thing]: https://e.com/a.png\n", "images or media"),
        ("![a picture of a thing]\n\n[a picture of a thing]: https://e.com/a.png\n", "images or media"),
        ("<http://evil.example/a.png>\n", "autolink"),
        ("<https://evil.example/clip.mp4>\n", "autolink"),
        ("> - [ ] Tests were run on the PR's head commit.\n", "task-list"),
        (">- [ ] x\n", "task-list"),
        ("> > * [x] x\n", "task-list"),
        ("  >   1. [ ] x\n", "task-list"),
    ],
)
def test_bot_block_rejects_reference_images_autolinks_and_quoted_checkboxes(hidden, expected):
    assert any(expected in p for p in checker.check(body() + FORGE + hidden, SRC))
    assert any(expected in p for p in checker.check(wrapped(body(), tail=FORGE + hidden), SRC))


def test_author_text_reference_image_must_use_https():
    text = body(Summary="Look:\n\n" + REF_IMG)
    assert any("must use https" in p for p in checker.check(text, SRC))
    ok = body(Summary="Look:\n\n" + REF_IMG.replace("http://", "https://"))
    assert checker.check(ok, SRC) == []
    # a reference image inside code is not rendered and not checked
    code = body(Summary=f"{FENCE}\n{REF_IMG}{FENCE}")
    assert checker.check(code, SRC) == []


def test_fenced_heading_like_line_in_bot_block_does_not_defeat_stripping():
    tail = BOT_TAIL + "\n### Example\n```\n## Example\n# comment\n```\n~~~\n## Other\n~~~\n"
    assert checker.check(wrapped(body(), tail=tail), SRC) == []
    assert checker.check(body() + tail, SRC) == []
    # hazards inside the fence are still seen
    hazard = BOT_TAIL + "\n```\n## Example\n- [ ] hidden\n```\n"
    assert any("task-list" in p for p in checker.check(body() + hazard, SRC))


def test_unclosed_fence_or_unfenced_heading_in_bot_block_still_fails():
    for tail in (BOT_TAIL + "\n```\n## Example\n", BOT_TAIL + "\n```\nx\n```\n## Example\nx\n", BOT_TAIL + "\n## Example\n"):
        assert any("Unknown section" in p for p in checker.check(body() + tail, SRC)), tail
