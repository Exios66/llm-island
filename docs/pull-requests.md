# Pull requests

Every PR description follows `.github/pull_request_template.md`. GitHub pre-fills it when you open a PR.

## What reviewers expect

- **Evidence of behaviour**: a screenshot or screen recording of what the change does. Before/after is preferred. Alt text must describe what the image shows.
- **Evidence of tests**: for any code change, a screenshot of the terminal test log showing the full command and the final result line. The alt text names the command and result, e.g. `pytest -q: 337 passed`. Docs-only PRs (only `docs/` or `*.md`) can skip this.
- **Verification**: the exact commands you ran, in backticks, with a numeric result.
- A fully ticked checklist, with no secrets, personal data or AI assistant session links anywhere.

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

The body can also come from `--file PATH` or stdin; changed files from `--changed-files PATH` or the `CHANGED_FILES` env var. Without a changed-files list the checker assumes code changed and requires the test-log screenshot. It exits 0 on success and 1 with one `- problem` line per issue.

## CI (optional)

The checker is plain Python 3.11+ with no dependencies, so any CI service can run it: provide the body in `PR_BODY` and the changed paths in a file. `.github/workflows/pr-body.yml` is a thin optional GitHub Actions adapter that does exactly that.
