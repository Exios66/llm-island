#!/usr/bin/env python3
"""Check that a pull request description follows .github/pull_request_template.md.

Body source: env PR_BODY, or --file PATH, or stdin.
Changed files (optional): --changed-files PATH, or env CHANGED_FILES (newline separated).
Exit 0 when the body follows the template, 1 otherwise, 2 on usage errors.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

OK_MESSAGE = "The pull request description follows the template."
FAIL_HEADER = "The pull request description does not follow the template:"

SECTIONS = [
    "Summary",
    "Why",
    "What changed",
    "Evidence",
    "How it was verified",
    "Risks and follow-ups",
    "Checklist",
]

MIN_ALT = 15
GENERIC_ALT = re.compile(
    r"^(screenshot|screen shot|screen recording|image|img|picture|pasted image|untitled)"
    r"[\s\d\-_.:]*(at[\s\d\-_.:]*)?(am|pm)?$",
    re.I,
)
PLACEHOLDER_LINE = re.compile(r"^(todo|tbd)\b|^n/?a\.?$|^(\.{2,}|…|-+)$", re.I)

MD_IMAGE = re.compile(r"!\[([^\]]*)\]\(\s*<?([^)\s>]*)>?[^)]*\)")
HTML_IMG = re.compile(r"<img\b[^>]*>", re.I | re.S)
HTML_VIDEO = re.compile(r"<video\b[^>]*>(?:.*?</video>)?", re.I | re.S)
BARE_ATTACHMENT = re.compile(r"^\s*(https?://github\.com/user-attachments/assets/\S+)\s*$", re.M)
MEDIA_LINK = re.compile(r"\]\(\s*<?([^)\s>]+\.(?:mp4|mov|webm|gif))(?:\?[^)\s>]*)?>?[^)]*\)", re.I)
INLINE_CODE = re.compile(r"`[^`\n]+`")
RESULT_NUMBER = re.compile(
    r"\b\d+\s*/\s*\d+\b"
    r"|\b\d+\s*(?:tests?\s+)?(?:passed|passes|pass|failed|failures?|errors?|ok)\b"
    r"|\bexit(?:ed)?(?:\s+(?:code|status))?\s*[:=]?\s*\d+",
    re.I,
)
TEST_COMMAND = re.compile(r"pytest|scripts/ci|llm-island|python -m pytest", re.I)
TEST_RESULT = re.compile(r"\d+ passed|passed|exit 0|\bOK\b", re.I)
SESSION_LINK = re.compile(r"claude\.ai/code/session[_\w-]", re.I)
CHECKBOX = re.compile(r"^\s*[-*+]\s*\[( |x|X)\]\s*(.*?)\s*$")


def strip_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.S)


def split_sections(text: str):
    """Return (headings, sections). headings: list of (name, line_index); sections: name -> body."""
    lines = text.splitlines()
    found = []  # (normalised name, index)
    in_fence = False
    for i, line in enumerate(lines):
        if re.match(r"^\s*(```|~~~)", line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = re.match(r"^##[ \t]+(.+?)[ \t]*#*[ \t]*$", line)
        if m:
            found.append((m.group(1).strip().lower(), i))
    sections = {}
    for n, (name, idx) in enumerate(found):
        end = found[n + 1][1] if n + 1 < len(found) else len(lines)
        sections.setdefault(name, "\n".join(lines[idx + 1 : end]).strip())
    return found, sections


def is_placeholder(content: str) -> bool:
    lines = [re.sub(r"^\s*[-*+]\s*", "", ln).strip() for ln in content.splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        return True
    return all(PLACEHOLDER_LINE.match(ln) for ln in lines)


def attrs(tag: str, name: str):
    m = re.search(r"\b%s\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s>]+))" % name, tag, re.I)
    if not m:
        return None
    return next(g for g in m.groups() if g is not None)


def collect_media(evidence: str):
    """Return (images [(alt, url)], other_media [url])."""
    images = [(m.group(1).strip(), m.group(2)) for m in MD_IMAGE.finditer(evidence)]
    for m in HTML_IMG.finditer(evidence):
        images.append(((attrs(m.group(0), "alt") or "").strip(), attrs(m.group(0), "src") or ""))
    others = []
    for m in HTML_VIDEO.finditer(evidence):
        urls = [attrs(t, "src") for t in re.findall(r"<(?:video|source)\b[^>]*>", m.group(0), re.I)]
        others.extend(u for u in urls if u)
    others.extend(m.group(1) for m in BARE_ATTACHMENT.finditer(evidence))
    others.extend(m.group(1) for m in MEDIA_LINK.finditer(evidence))
    return images, others


def needs_test_log(changed_files) -> bool:
    if changed_files is None:
        return True
    return any(not (f.startswith("docs/") or f.lower().endswith(".md")) for f in changed_files)


def check(body: str, changed_files=None) -> list[str]:
    problems: list[str] = []
    if SESSION_LINK.search(body):
        problems.append("The description contains a link to an AI assistant session (claude.ai/code/session); remove it.")
    text = strip_comments(body.replace("\r\n", "\n"))
    found, sections = split_sections(text)

    wanted = [s.lower() for s in SECTIONS]
    missing = [s for s, w in zip(SECTIONS, wanted) if w not in sections]
    for s in missing:
        problems.append(f"Missing section: '## {s}'.")
    present = [w for w in wanted if w in sections]
    first_pos = {}
    for name, idx in found:
        first_pos.setdefault(name, idx)
    if [w for w in sorted(present, key=first_pos.get)] != present:
        problems.append("Sections are out of order; expected: " + ", ".join(SECTIONS) + ".")

    for s in SECTIONS:
        if s.lower() not in sections:
            continue
        content = sections[s.lower()]
        if not content.strip():
            problems.append(f"Section '{s}' is empty.")
        elif s != "Checklist" and is_placeholder(content):
            problems.append(f"Section '{s}' contains only placeholder text.")

    evidence = sections.get("evidence", "")
    if evidence.strip():
        images, others = collect_media(evidence)
        if not images and not others:
            problems.append(
                "Evidence has no screenshot or recording (markdown image, <img>, <video>, "
                "user-attachments URL, or a link to .mp4/.mov/.webm/.gif)."
            )
        for alt, url in images:
            label = f"'{alt}'" if alt else "(no alt text)"
            if len(alt) < MIN_ALT or GENERIC_ALT.match(alt):
                problems.append(
                    f"Image alt text {label} is missing, too short (< {MIN_ALT} characters) or generic; "
                    "describe what the image shows."
                )
            if not url.lower().startswith("https://"):
                problems.append(f"Image URL '{url}' must use https.")
        for url in others:
            if url and not url.lower().startswith("https://"):
                problems.append(f"Media URL '{url}' must use https.")
        if needs_test_log(changed_files):
            ok = any(TEST_COMMAND.search(alt) and TEST_RESULT.search(alt) for alt, _ in images)
            if not ok:
                problems.append(
                    "Evidence needs a test-log screenshot whose alt text names the test command and "
                    "result (e.g. 'pytest -q: 337 passed'); required unless only docs/ or *.md changed."
                )

    verified = sections.get("how it was verified", "")
    if verified.strip():
        if not INLINE_CODE.search(verified):
            problems.append("'How it was verified' must name at least one command in backticks.")
        if not RESULT_NUMBER.search(verified):
            problems.append(
                "'How it was verified' must give a result with a number (e.g. '337 passed', 'exit 0')."
            )

    checklist = sections.get("checklist", "")
    if checklist.strip():
        items = [CHECKBOX.match(ln) for ln in checklist.splitlines()]
        items = [m for m in items if m]
        if not items:
            problems.append("Checklist has no items.")
        for m in items:
            if m.group(1) == " ":
                problems.append(f"Checklist item is not checked: '{m.group(2)}'.")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", help="read the PR body from this file (default: env PR_BODY, else stdin)")
    ap.add_argument("--changed-files", help="file listing changed paths, one per line (default: env CHANGED_FILES)")
    args = ap.parse_args(argv)

    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            body = fh.read()
    elif "PR_BODY" in os.environ:
        body = os.environ["PR_BODY"]
    else:
        body = sys.stdin.read()

    changed = None
    if args.changed_files:
        with open(args.changed_files, encoding="utf-8") as fh:
            raw = fh.read()
        changed = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    elif "CHANGED_FILES" in os.environ:
        changed = [ln.strip() for ln in os.environ["CHANGED_FILES"].splitlines() if ln.strip()]

    problems = check(body, changed)
    if not problems:
        print(OK_MESSAGE)
        return 0
    print(FAIL_HEADER)
    for p in problems:
        print(f"- {p}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
