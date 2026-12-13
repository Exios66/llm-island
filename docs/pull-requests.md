# Pull requests

Every PR description follows `.github/pull_request_template.md`. GitHub pre-fills it when you open a PR.

## What reviewers expect

- **Evidence of behaviour**: a screenshot or screen recording of what the change does. Before/after is preferred. Alt text must describe what the image shows (at least 15 characters and 3 words). A linked recording counts when its URL path ends in `.mp4`, `.mov`, `.webm` or `.gif` (a `?query` or `#fragment` may follow; `video.mp4.exe` is not a recording). Media inside code blocks or inline code does not count. Required for every PR, docs-only PRs included; the test-log image never counts as behaviour evidence.
- **Evidence of tests**: for any code change, a screenshot of the terminal test log showing the full command and the final result line. The alt text names the command (`pytest`, `unittest` or `scripts/ci`, as a whole word) and a numeric result, e.g. `pytest -q: 337 passed`, `2 failed` or `OK (12 tests)`. This must be a separate image (a different URL) from the behaviour evidence. Docs-only PRs (only Markdown `*.md` files changed) can skip the test-log image, but still need behaviour evidence.
- **Verification**: the exact commands you ran, in backticks, each on the same line as a passing numeric result (`337 passed`, `exit 0`). A fraction such as `3/5 passed` only counts when both numbers are equal (`5/5 passed`).
- Only the template's `##` sections, each once and in order.
- A fully ticked checklist containing every item from the template, with no secrets, personal data or AI assistant session links anywhere.

The CodeAnt review bot rewrites a description after the PR is opened. The checker ignores exactly two things it adds, before it looks at sections: a first line that is exactly `## **User description**`, and a trailing block that starts with a line that is exactly `___`, followed (after blank lines) by a line that is exactly `## **CodeAnt-AI Description**`, and that runs to the end of the body with no further `#` or `##` heading. Nothing else is skipped: the same heading in the middle of the body, a block followed by more sections, or a different spelling is reported as an unknown section, and the author's own text is checked as usual. The removed block is not trusted: the checker still rejects session links anywhere in the body, and rejects task-list items (`- [ ]`, `- [x]`, also inside blockquotes), any image (inline or reference-style) or media, and autolinks in the block, found on the raw text so comments and code fences cannot hide them. The real bot block has none of these. The checker has no scan for secret-shaped strings anywhere in the body, so none runs on the block either; the checklist item about secrets remains a human check.

## Making the test-log screenshot

```sh
python -m pytest -q 2>&1 | tee /tmp/t.log
scripts/render_log.py /tmp/t.log evidence.png --title '$ python -m pytest -q'
```

`render_log.py` turns the log (ANSI colours included) into a dark terminal-style page and screenshots it with Playwright when `node` and `playwright` are installed. Otherwise it writes `evidence.html` and tells you to screenshot that. `-` as the log file reads stdin.

## Attaching images and recordings

- Drag the file into the GitHub PR description editor. GitHub uploads it and inserts a `github.com/user-attachments` URL. A video URL alone on its own line renders as a player.
- Or commit the image and link it with an `https` URL.
- Always write descriptive alt text: `![Run view before and after: status line shows the seed](URL)`.

## Checking the description locally

```sh
PR_BODY="$(cat body.md)" python scripts/check_pr_body.py --changed-files <(git diff --name-only origin/main...HEAD)
```

The body can also come from `--file PATH` or stdin; changed files from `--changed-files PATH` or the `CHANGED_FILES` env var. Without a changed-files list, or with an empty one, the checker assumes code changed and requires the test-log screenshot. It exits 0 on success, 1 with one `- problem` line per issue, and 2 on usage errors (for example no body given on a terminal).

## CI (optional)

The checker is plain Python 3.11+ with no dependencies, so any CI service can run it: provide the body in `PR_BODY` and the changed paths in a file. `.github/workflows/pr-body.yml` is a thin optional GitHub Actions adapter that does exactly that. It runs only on PRs into `main` or `staging`, when one is opened, edited or pushed to.

### The check is advisory

The workflow runs `scripts/check_pr_body.py` from the PR's own ref, so a PR can edit the checker to always pass. Treat a green check as a convenience for authors and reviewers, not as a security boundary. To make it binding, protect `scripts/` and `.github/` with a `CODEOWNERS` entry (for example `/scripts/ @owners` and `/.github/ @owners`) so changes to the checker need an owner's review. The job has `timeout-minutes: 5`, read-only `contents` permission, and receives the PR body and base branch only through environment variables, never through shell interpolation. `fetch-depth: 0` is used so the changed-file list can be computed against the base branch.
