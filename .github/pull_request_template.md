## Summary
<!-- One or two sentences: what does this PR do? Write it for a reviewer who has not seen the issue. -->

## Why
<!-- The problem or need behind the change. Link the issue if there is one. -->

## What changed
<!--
List the files or modules touched and what changed in each, one bullet per item.
If events.jsonl / measures.jsonl output changes, say so here and explain why.
-->

## Evidence
<!--
Reviewers should not have to check out the branch to see that it works. Provide BOTH of the following.

(a) Behaviour or output: a screenshot or screen recording of what the change does.
    Before/after is preferred for changes. Every image needs descriptive alt text that says
    what it shows (at least 15 characters and 3 words; not "image" or "screenshot").
    Example: ![Run view before (left) and after (right): the status line now shows the seed](URL)

(b) Test log: for any code change, a screenshot of the terminal output of the test run,
    made with scripts/render_log.py (see docs/pull-requests.md). The alt text must name
    the command and a numeric result. This must be a separate image from (a).
    Example: ![pytest -q: 337 passed](URL)

How to attach media:
  - Drag the image or recording into this editor. GitHub uploads it and inserts a
    github.com/user-attachments URL. A video URL on its own line is rendered as a player.
  - Or link an image committed to the repository, using an https URL.

Docs-only PRs (only Markdown *.md files change) do not need (b).
-->

## How it was verified
<!--
List the exact commands you ran, in backticks, with their results, e.g.
- `python -m pytest -q`: 337 passed
-->

## Risks and follow-ups
<!-- What could go wrong, what is deliberately left out. Write "None known." if nothing. -->

## Checklist
- [ ] Every claim above has a screenshot or recording under Evidence.
- [ ] The test-log screenshot shows the full command and its final result line.
- [ ] Tests were run on the PR's head commit.
- [ ] Deterministic outputs (events.jsonl / measures.jsonl) are unchanged, or the change is explained under What changed.
- [ ] No secrets, API keys or personal data in the description, screenshots or logs.
- [ ] No links to AI assistant coding sessions.
