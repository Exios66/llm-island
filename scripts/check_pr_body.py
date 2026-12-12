#!/usr/bin/env python3
"""Check that a pull request description follows .github/pull_request_template.md.

Body source: env PR_BODY, or --file PATH, or stdin.
Changed files (optional): --changed-files PATH, or env CHANGED_FILES (newline separated).
Exit 0 when the body follows the template, 1 otherwise, 2 on usage errors.
"""
from __future__ import annotations

import argparse
import bisect
import html
import os
import re
import sys
import urllib.parse
from html.parser import HTMLParser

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
MIN_ALT_WORDS = 3
GENERIC_ALT = re.compile(
    r"^(screenshot|screen shot|screen recording|image|img|picture|pasted image|untitled)"
    r"[\s\d\-_.:]*(at[\s\d\-_.:]*)?(am|pm)?$",
    re.I,
)
PLACEHOLDER_LINE = re.compile(
    r"^(todo|tbd|fixme|wip)\b|^lorem ipsum|^n/?a\.?$|^(\.{2,}|\u2026|-+|x+|\?+|_+)$", re.I
)

MD_IMAGE = re.compile(r"!\[([^\]]*)\]\(\s*<?([^)\s>]*)>?[^)]*\)")
TAG_START = re.compile(r"<[a-zA-Z][a-zA-Z0-9]*(?=[\s/>])")
TAG_DELIM = re.compile(r"[>\"']")
BARE_ATTACHMENT = re.compile(r"^[ \t]*(https?://github\.com/user-attachments/assets/\S+)[ \t]*$", re.M)
MEDIA_LINK = re.compile(r"\]\(\s*<?([^)\s>]+\.(?:mp4|mov|webm|gif))(?:\?[^)\s>]*)?>?[^)]*\)", re.I)
INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)", re.S)
RESULT_NUMBER = re.compile(
    r"\b(?!0+\b)\d+\s*/\s*\d+\s+(?:tests?\s+)?(?:passed|ok)\b"
    r"|\b(?!0+\b)\d+\s+(?:tests?\s+)?(?:passed|ok)\b"
    r"|\bOK\s*\(\d+\s+tests?\)"
    r"|\bexit(?:ed)?(?:\s+(?:code|status))?\s*[:=]?\s*0\b",
    re.I,
)
TEST_COMMAND = re.compile(r"pytest|scripts/ci|unittest", re.I)
TEST_RESULT = re.compile(
    r"\b(?!0+\b)\d+\s+(?:tests?\s+)?passed\b|\b\d+\s+(?:tests?\s+)?failed\b|\bOK\s*\(\d+\s+tests?\)|\bexit(?:ed)?(?:\s+(?:code|status))?\s*[:=]?\s*0\b",
    re.I,
)
SESSION_LINK = re.compile(r"claude\.(?:ai|com)/code/session", re.I)
ZERO_WIDTH = re.compile("[\u200b-\u200d\u2060\ufeff\u00ad]")
CHECKBOX = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s*\[(.*?)\]\s*(.*?)\s*$")
FENCE_OPEN = re.compile(r"^\s*(`{3,}|~{3,})")

# The checklist items that .github/pull_request_template.md requires; a test keeps them in sync.
REQUIRED_CHECKLIST = [
    "Every claim above has a screenshot or recording under Evidence.",
    "The test-log screenshot shows the full command and its final result line.",
    "Tests were run on the PR's head commit.",
    "Deterministic outputs (events.jsonl / measures.jsonl) are unchanged, or the change is explained under What changed.",
    "No secrets, API keys or personal data in the description, screenshots or logs.",
    "No links to AI assistant coding sessions.",
]


def has_session_link(text: str) -> bool:
    """True if text links an AI assistant session, also when obfuscated by URL/HTML encoding or zero-width characters."""
    for _ in range(4):
        if SESSION_LINK.search(ZERO_WIDTH.sub("", text)):
            return True
        decoded = html.unescape(urllib.parse.unquote(text))
        if decoded == text:
            break
        text = decoded
    return bool(SESSION_LINK.search(ZERO_WIDTH.sub("", text)))


def _fence_closes(line: str, opener: str) -> bool:
    s = line.strip()
    return len(s) >= len(opener) and set(s) == {opener[0]}


TICKS = re.compile(r"`+")
COMMENT_OR_TICKS = re.compile(r"<!--|`+")


def clean(text: str) -> str:
    """Remove HTML comments (also unclosed ones) outside code, as GitHub hides them.

    One pass that understands fenced blocks and inline code spans first: `<!--` inside code is literal
    text. A code span closes within its paragraph (no blank line or fence line in between); an
    unmatched backtick run is literal. Inside a comment nothing but `-->` is recognised, so a comment
    hides fence markers and backticks. Linear: backtick runs are indexed once and closers found by bisect.
    """
    lines = text.split("\n")
    n = len(lines)
    runs: dict[int, list[tuple[int, int]]] = {}  # run length -> [(line, col)] in text order
    for i, line in enumerate(lines):
        if "`" in line:
            for m in TICKS.finditer(line):
                runs.setdefault(m.end() - m.start(), []).append((i, m.start()))
    para_end = [n] * (n + 1)  # first line at or after i that is blank or looks like a fence line
    for i in range(n - 1, -1, -1):
        para_end[i] = i if (not lines[i].strip() or FENCE_OPEN.match(lines[i])) else para_end[i + 1]

    out, fence, in_comment, i = [], None, False, 0
    while i < n:
        line = lines[i]
        if fence:
            out.append(line)
            if _fence_closes(line, fence):
                fence = None
            i += 1
            continue
        if not in_comment:
            m = FENCE_OPEN.match(line)
            if m:
                fence = m.group(1)
                out.append(line)
                i += 1
                continue
        kept, pos, cur = [], 0, i  # kept: pieces of the output line; pos: column in lines[cur]
        while True:
            line = lines[cur]
            if in_comment:
                j = line.find("-->", pos)
                if j < 0:
                    break
                in_comment, pos = False, j + 3
                continue
            m = COMMENT_OR_TICKS.search(line, pos)
            if not m:
                kept.append(line[pos:])
                break
            if m.group() == "<!--":
                kept.append(line[pos : m.start()])
                in_comment, pos = True, m.end()
                continue
            length = m.end() - m.start()
            lst = runs[length]
            k = bisect.bisect_right(lst, (cur, m.start()))
            if k < len(lst) and lst[k][0] < para_end[cur]:  # closing run of the same length
                cl, cc = lst[k]
                if cl == cur:
                    kept.append(line[pos : cc + length])
                else:
                    out.append("".join(kept) + line[pos:])
                    out.extend(lines[cur + 1 : cl])
                    kept, cur = [lines[cl][: cc + length]], cl
                pos = cc + length
            else:
                kept.append(line[pos : m.end()])  # unmatched run: literal
                pos = m.end()
        out.append("".join(kept))
        i = cur + 1
    return "\n".join(out)


def iter_lines(text: str):
    """Yield (line, in_fence); fence delimiter lines count as in_fence."""
    fence = None
    for line in text.split("\n"):
        if fence:
            yield line, True
            if _fence_closes(line, fence):
                fence = None
            continue
        m = FENCE_OPEN.match(line)
        if m:
            fence = m.group(1)
            yield line, True
            continue
        yield line, False


def _tag_end(text: str, d: int, memo: dict) -> int:
    """End (exclusive) of the tag whose first quote or '>' after its name is at d, or -1 if unterminated."""
    path = []
    while True:
        if d in memo:
            res = memo[d]
            break
        path.append(d)
        ch = text[d]
        if ch == ">":
            res = d + 1
            break
        c = text.find(ch, d + 1)
        m = TAG_DELIM.search(text, c + 1) if c >= 0 else None
        if m is None:
            res = -1
            break
        d = m.start()
    for p in path:
        memo[p] = res
    return res


def blank_tags(text: str) -> str:
    """Replace every complete HTML start tag by a space, in linear time.

    Starts that share the same first quote or '>' share the same fate, so each delimiter is resolved once.
    """
    out, pos, scan, memo = [], 0, 0, {}  # pos: copied up to here; scan: where to look for the next tag
    d = -1  # first delimiter at or after the last tag name end
    while True:
        m = TAG_START.search(text, scan)
        if not m:
            break
        if d < m.end():
            dm = TAG_DELIM.search(text, m.end())
            if dm is None:
                break  # no later tag can be terminated either
            d = dm.start()
        end = _tag_end(text, d, memo)
        if end < 0:
            scan = m.start() + 1
            continue
        out.append(text[pos : m.start()])
        out.append(" ")
        pos = scan = end
    out.append(text[pos:])
    return "".join(out)


def strip_code(text: str) -> str:
    """Drop fenced blocks and inline code spans: media inside them is not rendered by GitHub."""
    text = "\n".join(line for line, fenced in iter_lines(text) if not fenced)
    return INLINE_CODE.sub(" ", text)


def split_sections(text: str):
    """Return (headings, sections). headings: list of (name, line_index); sections: name -> body."""
    lines = text.split("\n")
    found = []  # (normalised name, index)
    for i, (line, fenced) in enumerate(iter_lines(text)):
        if fenced:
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


class _MediaParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.images: list[tuple[str, str]] = []
        self.others: list[str] = []
        self._video = 0

    @staticmethod
    def _attr(attrs, name):
        for k, v in attrs:  # browsers use the first occurrence
            if k == name:
                return v or ""
        return None

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            self.images.append(((self._attr(attrs, "alt") or "").strip(), self._attr(attrs, "src") or ""))
        elif tag == "video":
            self._video += 1
            src = self._attr(attrs, "src")
            if src:
                self.others.append(src)
        elif tag == "source" and self._video:
            src = self._attr(attrs, "src")
            if src:
                self.others.append(src)

    def handle_endtag(self, tag):
        if tag == "video" and self._video:
            self._video -= 1


def collect_media(text: str):
    """Return (images [(alt, url)], other_media [url]) that GitHub would render from text."""
    text = strip_code(text)
    parser = _MediaParser()
    parser.feed(text)
    parser.close()
    images = list(parser.images)
    others = list(parser.others)
    no_tags = blank_tags(text)  # markup inside attribute values is not markdown
    images += [(m.group(1).strip(), m.group(2)) for m in MD_IMAGE.finditer(no_tags)]
    no_images = MD_IMAGE.sub(" ", no_tags)
    others.extend(m.group(1) for m in BARE_ATTACHMENT.finditer(no_images))
    others.extend(m.group(1) for m in MEDIA_LINK.finditer(no_images))
    return images, others


def is_test_log(alt: str) -> bool:
    return bool(TEST_COMMAND.search(alt) and TEST_RESULT.search(alt))


def is_docs_file(path: str) -> bool:
    p = path.strip().replace("\\", "/")
    return p.lower().endswith(".md") and ".." not in p.split("/")


def needs_test_log(changed_files) -> bool:
    if not changed_files:
        return True
    return any(not is_docs_file(f) for f in changed_files)


def norm_item(text: str) -> str:
    text = re.sub(r"\s*/\s*", "/", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def item_matches(listed: str, required: str) -> bool:
    """A listed item matches when it starts with the required text (minus its trailing period) at a word boundary."""
    base = norm_item(required).rstrip(".")
    return listed.startswith(base) and not re.match(r"\w", listed[len(base) :])


def check(body: str, changed_files=None) -> list[str]:
    problems: list[str] = []
    if has_session_link(body):
        problems.append("The description contains a link to an AI assistant coding session; remove it.")
    if changed_files is not None and not changed_files:
        problems.append("The list of changed files is empty; cannot tell whether a test log is required.")
    text = clean(body.replace("\r\n", "\n").replace("\r", "\n"))
    found, sections = split_sections(text)

    wanted = [s.lower() for s in SECTIONS]
    seen = set()
    for name, _ in found:
        if name not in wanted:
            problems.append(f"Unknown section: '## {name}'; use only the template's sections.")
        elif name in seen:
            problems.append(f"Duplicate section: '## {name}'.")
        seen.add(name)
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

    all_images, all_others = collect_media(text)
    for url in [u for _, u in all_images] + all_others:
        if not url.lower().startswith("https://"):
            problems.append(f"Media URL '{url}' must use https.")

    evidence = sections.get("evidence", "")
    if evidence.strip():
        images, others = collect_media(evidence)
        if not images and not others:
            problems.append(
                "Evidence has no screenshot or recording (markdown image, <img>, <video>, "
                "user-attachments URL, or a link to .mp4/.mov/.webm/.gif); media inside code is ignored."
            )
        for alt, _url in images:
            label = f"'{alt}'" if alt else "(no alt text)"
            if len(alt) < MIN_ALT or len(alt.split()) < MIN_ALT_WORDS or GENERIC_ALT.match(alt):
                problems.append(
                    f"Image alt text {label} is missing, too short (< {MIN_ALT} characters or "
                    f"< {MIN_ALT_WORDS} words) or generic; describe what the image shows."
                )
        logs = [i for i in images if is_test_log(i[0])]
        behaviour = [i for i in images if not is_test_log(i[0])] + others
        if needs_test_log(changed_files):
            if not logs:
                problems.append(
                    "Evidence needs a test-log screenshot whose alt text names the test command and a "
                    "numeric result (e.g. 'pytest -q: 337 passed'); required unless only *.md files changed."
                )
            if not behaviour and (images or others):
                problems.append(
                    "Evidence needs a behaviour screenshot or recording in addition to the test-log screenshot."
                )

    verified = sections.get("how it was verified", "")
    if verified.strip():
        vlines = verified.splitlines()
        has_code = bool(INLINE_CODE.search(verified))
        has_result = bool(RESULT_NUMBER.search(verified))
        if not has_code:
            problems.append("'How it was verified' must name at least one command in backticks.")
        if not has_result:
            problems.append(
                "'How it was verified' must give a passing result with a number (e.g. '337 passed', 'exit 0')."
            )
        if has_code and has_result and not any(INLINE_CODE.search(ln) and RESULT_NUMBER.search(ln) for ln in vlines):
            problems.append("'How it was verified' must give the command and its result on the same line.")

    checklist = sections.get("checklist", "")
    if checklist.strip():
        items = []
        for ln, fenced in iter_lines(checklist):
            m = None if fenced else CHECKBOX.match(ln)
            if m:
                items.append(m)
        if not items:
            problems.append("Checklist has no items.")
        for m in items:
            if m.group(1) not in ("x", "X"):
                problems.append(f"Checklist item is not checked: '{m.group(2)}'.")
        listed = {norm_item(m.group(2)) for m in items}
        for req in REQUIRED_CHECKLIST:
            if items and not any(item_matches(t, req) for t in listed):
                problems.append(f"Checklist is missing the required item: '{req}'.")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", help="read the PR body from this file (default: env PR_BODY, else stdin)")
    ap.add_argument("--changed-files", help="file listing changed paths, one per line (default: env CHANGED_FILES)")
    args = ap.parse_args(argv)

    try:
        if args.file:
            with open(args.file, encoding="utf-8") as fh:
                body = fh.read()
        elif "PR_BODY" in os.environ:
            body = os.environ["PR_BODY"]
        elif sys.stdin.isatty():
            ap.print_usage(sys.stderr)
            print("error: give the PR body via env PR_BODY, --file PATH, or pipe it on stdin.", file=sys.stderr)
            return 2
        else:
            body = sys.stdin.read()
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    changed = None
    if args.changed_files:
        try:
            with open(args.changed_files, encoding="utf-8") as fh:
                raw = fh.read()
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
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
