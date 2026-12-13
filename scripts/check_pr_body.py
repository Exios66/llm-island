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
    re.IGNORECASE,
)
PLACEHOLDER_LINE = re.compile(
    r"^(todo|tbd|fixme|wip)\b|^lorem ipsum|^n/?a\.?$|^(\.{2,}|\u2026|-+|x+|\?+|_+)$", re.IGNORECASE
)

ALT_TOKEN = re.compile(r"\\.|\[|\]", re.DOTALL)
MAX_ALT, MAX_ALT_DEPTH = 1000, 3
IMG_URL = re.compile(r"\s*<?([^\s>]{0,2048})")
TAG_START = re.compile(r"<[a-zA-Z][a-zA-Z0-9]*(?=[\s/>])")
TAG_DELIM = re.compile(r"[>\"']")
BARE_ATTACHMENT = re.compile(r"^[ \t]*(https?://github\.com/user-attachments/assets/\S+)[ \t]*$", re.MULTILINE)
# The extension ends the URL's path: only a ?query or #fragment may follow, then the end of the
# link, a '>' or the whitespace before a title. So video.mp4.exe and clip.gif/page are not media.
MEDIA_URL = re.compile(
    r"\s*<?([^\s>\]?#]{1,2048}\.(?:mp4|mov|webm|gif))(?:[?#][^\s>\]]{0,2048})?(?=[\s>]|$)", re.IGNORECASE
)
TICK_RUN = re.compile(r"`+")
RESULT_NUMBER = re.compile(
    r"\b(?!0+\b)\d+\s*/\s*(?!0+\b)\d+\s+(?:tests?\s+)?(?:passed|ok)\b"
    r"|(?<!/)\b(?!0+\b)\d+\s+(?:tests?\s+)?(?:passed|ok)\b"
    r"|\bOK\s*\((?!0+\s)\d+\s+tests?\)"
    r"|\bexit(?:ed)?(?:\s+(?:code|status))?\s*[:=]?\s*0\b",
    re.IGNORECASE,
)
FRACTION = re.compile(r"(\d+)\s*/\s*(\d+)")
# Whole words only: notpytest or myscripts/ci is not a test command; ./scripts/ci and
# python -m pytest are.
TEST_COMMAND = re.compile(r"\b(?:pytest|scripts/ci|unittest)\b", re.IGNORECASE)
TEST_RESULT = re.compile(
    r"\b(?!0+\b)\d+\s+(?:tests?\s+)?passed\b|\b\d+\s+(?:tests?\s+)?failed\b|\bOK\s*\((?!0+\s)\d+\s+tests?\)|\bexit(?:ed)?(?:\s+(?:code|status))?\s*[:=]?\s*0\b",
    re.IGNORECASE,
)
SESSION_LINK = re.compile(r"claude\.(?:ai|com)/code/session", re.IGNORECASE)
ZERO_WIDTH = re.compile("[\u200b-\u200d\u2060\ufeff\u00ad]")
LIST_MARKER = re.compile(r"(?:[-*+]|\d+[.)])")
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

    Fails closed: only fenced blocks and inline code spans that sit on ONE line, with an unescaped
    opening backtick run and a closing run of the same length, shield a `<!--`. Anything doubtful
    (multi-line spans, escaped or unmatched backticks) leaves `<!--` a comment. Inside a comment only
    `-->` is recognised, so a comment hides fence markers and backticks. Linear time.
    """
    out, fence, in_comment = [], None, False
    for line in text.split("\n"):
        if fence:
            out.append(line)
            if _fence_closes(line, fence):
                fence = None
            continue
        if not in_comment:
            m = FENCE_OPEN.match(line)
            if m:
                fence = m.group(1)
                out.append(line)
                continue
        closers: dict[int, list[int]] = {}  # run length -> columns, built once per line when needed
        if not in_comment and "`" in line and "<!--" in line:
            for m in TICKS.finditer(line):
                closers.setdefault(m.end() - m.start(), []).append(m.start())
        kept, pos = [], 0
        while True:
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
            slashes, q = 0, m.start() - 1
            while q >= 0 and line[q] == "\\":
                slashes, q = slashes + 1, q - 1
            lst = closers.get(length, [])
            k = bisect.bisect_right(lst, m.start())
            if slashes % 2 == 0 and k < len(lst):  # unescaped opener with a same-length closer on this line
                end = lst[k] + length
                kept.append(line[pos:end])
                pos = end
            else:
                kept.append(line[pos : m.end()])
                pos = m.end()
        out.append("".join(kept))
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


def code_spans(text: str) -> list[tuple[int, int]]:
    """Inline code spans (start, end): a backtick run closed by the next run of the same length. Linear."""
    runs = [(m.start(), m.end()) for m in TICK_RUN.finditer(text)]
    starts: dict[int, list[int]] = {}
    for s, e in runs:
        starts.setdefault(e - s, []).append(s)
    spans, consumed = [], 0
    for s, e in runs:
        if s < consumed:
            continue
        lst = starts[e - s]
        k = bisect.bisect_left(lst, e + 1)
        if k < len(lst):
            consumed = lst[k] + (e - s)
            spans.append((s, consumed))
    return spans


def _alt_end(text: str, start: int) -> int:
    """Index of the ']' closing alt text that begins at start, or -1. Allows balanced [..] (depth <= 3) and
    backslash escapes; alt text is capped at 1000 characters. Cost is bounded per call."""
    depth = 0
    for m in ALT_TOKEN.finditer(text, start, start + MAX_ALT + 1):
        t = m.group()
        if t == "[":
            depth += 1
            if depth > MAX_ALT_DEPTH:
                return -1
        elif t == "]":
            if depth == 0:
                return m.start()
            depth -= 1
    return -1


def md_images(text: str):
    """Markdown images ![alt](url ...) as (start, end, alt, url); url is capped at 2048 characters."""
    found, pos, cp = [], 0, -1
    while True:
        i = text.find("![", pos)
        if i < 0:
            break
        rb = _alt_end(text, i + 2)
        if rb < 0 or text[rb + 1 : rb + 2] != "(":
            pos = i + 1
            continue
        if cp < rb + 2:
            cp = text.find(")", rb + 2)
            if cp < 0:
                break
        m = IMG_URL.match(text, rb + 2, cp)
        found.append((i, cp + 1, text[i + 2 : rb], m.group(1)))
        pos = cp + 1
    return found


def media_links(text: str) -> list[str]:
    """URLs of ](url.mp4|mov|webm|gif ...) links (url without ']' or whitespace, at most 2048 characters;
    the extension ends the path, before any ?query or #fragment, which is not returned). Linear."""
    found, pos, cp = [], 0, -1
    while True:
        i = text.find("](", pos)
        if i < 0:
            break
        if cp < i + 2:
            cp = text.find(")", i + 2)
            if cp < 0:
                break
        m = MEDIA_URL.match(text, i + 2, cp)
        if m:
            found.append(m.group(1))
            pos = cp + 1
        else:
            pos = i + 1
    return found


def strip_code(text: str) -> str:
    """Drop fenced blocks and inline code spans: media inside them is not rendered by GitHub."""
    text = "\n".join(line for line, fenced in iter_lines(text) if not fenced)
    out, last = [], 0
    for st, en in code_spans(text):
        out.append(text[last:st])
        out.append(" ")
        last = en
    out.append(text[last:])
    return "".join(out)


def parse_checkbox(line: str):
    """(box text, item text) for a task-list line like '- [x] item', else None. Linear."""
    rest = line.lstrip()
    m = LIST_MARKER.match(rest)
    if not m:
        return None
    rest = rest[m.end() :].lstrip()
    if not rest.startswith("["):
        return None
    close = rest.find("]")
    if close < 0:
        return None
    return rest[1:close], rest[close + 1 :].strip()


def parse_heading(line: str):
    """Lower-cased name of a '## Name' heading (closing #s dropped), else None. Linear."""
    indent = len(line) - len(line.lstrip(" "))
    if indent > 3 or not line[indent:].startswith("##"):
        return None
    rest = line[indent + 2 :]
    body = rest.lstrip(" \t")
    k = len(rest) - len(body)
    if k == 0:
        return None
    name = body.rstrip(" \t").rstrip("#").rstrip(" \t")
    if not name:
        if body:
            name = body[0]
        elif k >= 2:
            name = rest[-1]
        else:
            return None
    return name.strip().lower()


def split_sections(text: str):
    """Return (headings, sections). headings: list of (name, line_index); sections: name -> body."""
    lines = text.split("\n")
    found = []  # (normalised name, index)
    for i, (line, fenced) in enumerate(iter_lines(text)):
        if fenced:
            continue
        name = parse_heading(line)
        if name is not None:
            found.append((name, i))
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
    imgs = md_images(no_tags)
    images += [(alt.strip(), url) for _, _, alt, url in imgs]
    parts, last = [], 0
    for st, en, _, _ in imgs:
        parts += [no_tags[last:st], " "]
        last = en
    parts.append(no_tags[last:])
    no_images = "".join(parts)
    others.extend(m.group(1) for m in BARE_ATTACHMENT.finditer(no_images))
    others.extend(media_links(no_images))
    return images, others


REF_IMAGE = re.compile(r"!\[([^\[\]\n]{0,200})\](?:\[([^\[\]\n]{0,200})\])?")
REF_DEF = re.compile(r"^ {0,3}\[([^\[\]\n]{1,200})\]:[ \t]*<?([^\s>]{1,2048})", re.MULTILINE)
QUOTE_PREFIX = re.compile(r"^[ \t]*(?:>[ \t]*)+")
AUTOLINK = re.compile(r"<[A-Za-z][A-Za-z0-9+.\-]*:[^\s<>]*>")


def _label(text: str) -> str:
    return " ".join(text.split()).lower()


def ref_image_urls(text: str) -> list[str]:
    """URLs of reference-style images (![alt][label], ![label][], ![label]) whose label is defined."""
    text = blank_tags(strip_code(text))
    defs = {}
    for m in REF_DEF.finditer(text):
        defs.setdefault(_label(m.group(1)), m.group(2))
    urls = []
    for m in REF_IMAGE.finditer(text):
        if text[m.end() : m.end() + 1] == "(":
            continue  # inline image, handled by md_images
        url = defs.get(_label(m.group(2) if m.group(2) else m.group(1)))
        if url:
            urls.append(url)
    return urls


def _norm_url(url: str) -> str:
    """Strip the URL and lowercase its scheme and host; the path, query and fragment are case-sensitive."""
    url = url.strip()
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return url
    return urllib.parse.urlunsplit(parts._replace(scheme=parts.scheme.lower(), netloc=_norm_netloc(parts)))


def _norm_netloc(parts) -> str:
    netloc = parts.netloc
    userinfo, at, hostport = netloc.rpartition("@")
    return userinfo + at + hostport.lower()


def has_result_number(text: str) -> bool:
    """True if text has a passing result; an 'n/m passed' fraction only counts when n == m."""
    for m in RESULT_NUMBER.finditer(text):
        f = FRACTION.match(m.group(0))
        if f is None or f.group(1).lstrip("0") == f.group(2).lstrip("0"):
            return True
    return False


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


BOT_HEADER = "## **User description**"
BOT_RULE = "___"
BOT_TITLE = "## **CodeAnt-AI Description**"
TOP_HEADING = re.compile(r" {0,3}#{1,2}(\s|$)")


def _has_top_heading(lines: list[str]) -> bool:
    """True if a `#` or `##` line appears outside a closed code fence; fails closed on an unclosed fence."""
    if any(TOP_HEADING.match(line) and not fenced for line, fenced in iter_lines("\n".join(lines))):
        return True
    fence = None
    for line in lines:  # an unclosed fence at the end hides nothing: scan every line instead
        if fence:
            if _fence_closes(line, fence):
                fence = None
            continue
        m = FENCE_OPEN.match(line)
        if m:
            fence = m.group(1)
    return fence is not None and any(TOP_HEADING.match(line) for line in lines)


def strip_bot_wrapper(text: str) -> tuple[str, str]:
    """Split the wrapper the CodeAnt review bot adds off a description: (author text, stripped tail).

    Only two exact shapes are removed: a first line equal to `## **User description**`, and a
    trailing block that starts with a line equal to `___`, then (after blank lines) a line equal to
    `## **CodeAnt-AI Description**`, and runs to the end of the body without any further `#` or `##`
    heading line. The last such pair wins. Anything else (a fake heading mid-body, a block followed
    by author sections) is left in place and fails as an unknown section. The removed tail is not
    ignored: check() still scans it for hazards (see check_bot_tail).
    """
    lines = text.split("\n")
    tail: list[str] = []
    if lines[0] == BOT_HEADER:
        lines = lines[1:]
    for i in range(len(lines) - 1, -1, -1):
        if lines[i] != BOT_RULE:
            continue
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines) and lines[j] == BOT_TITLE:
            if not _has_top_heading(lines[j + 1 :]):
                lines, tail = lines[:i], lines[i:]
            break
    return "\n".join(lines), "\n".join(tail)


def check_bot_tail(tail: str) -> list[str]:
    """Fail-closed checks for the stripped bot block, which has no checkboxes and no media.

    Works on the raw tail, so a comment or fence cannot hide anything. The session-link scan
    already covers the whole body.
    """
    problems = []
    for line in tail.split("\n"):
        if parse_checkbox(line) or parse_checkbox(QUOTE_PREFIX.sub("", line)):
            problems.append("The CodeAnt block must not contain task-list items; they are not checked there.")
            break
    images, others = collect_media(tail)
    refs = ref_image_urls(tail)
    urls = [u for _, u in images] + others + refs
    for url in urls:
        if not url.lower().startswith("https://"):
            problems.append(f"Media URL '{url}' must use https.")
    if urls or "![" in tail:
        problems.append("The CodeAnt block must not contain images or media.")
    if AUTOLINK.search(tail):
        problems.append("The CodeAnt block must not contain autolinks.")
    return problems


def check(body: str, changed_files=None) -> list[str]:
    problems: list[str] = []
    if has_session_link(body):
        problems.append("The description contains a link to an AI assistant coding session; remove it.")
    if changed_files is not None and not changed_files:
        problems.append("The list of changed files is empty; cannot tell whether a test log is required.")
    author, tail = strip_bot_wrapper(body.replace("\r\n", "\n").replace("\r", "\n"))
    problems += check_bot_tail(tail)
    text = clean(author)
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
    for url in [u for _, u in all_images] + all_others + ref_image_urls(text):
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
        log_urls = {_norm_url(u) for _a, u in logs}
        behaviour = [i for i in images if not is_test_log(i[0]) and _norm_url(i[1]) not in log_urls]
        behaviour += [u for u in others if _norm_url(u) not in log_urls]
        log_needed = needs_test_log(changed_files)
        if log_needed and not logs:
            problems.append(
                "Evidence needs a test-log screenshot whose alt text names the test command and a "
                "numeric result (e.g. 'pytest -q: 337 passed'); required unless only *.md files changed."
            )
        if not behaviour and (images or others):
            problems.append(
                "Evidence needs a behaviour screenshot or recording in addition to the test-log screenshot "
                "(a different image from the log)."
                if log_needed
                else "Evidence needs a behaviour screenshot or recording; the test-log screenshot does not count "
                "as behaviour evidence."
            )

    verified = sections.get("how it was verified", "")
    if verified.strip():
        vlines = verified.splitlines()
        has_code = bool(code_spans(verified))
        has_result = has_result_number(verified)
        if not has_code:
            problems.append("'How it was verified' must name at least one command in backticks.")
        if not has_result:
            problems.append(
                "'How it was verified' must give a passing result with a number (e.g. '337 passed', 'exit 0')."
            )
        if has_code and has_result and not any(code_spans(ln) and has_result_number(ln) for ln in vlines):
            problems.append("'How it was verified' must give the command and its result on the same line.")

    checklist = sections.get("checklist", "")
    if checklist.strip():
        items = []
        for ln, fenced in iter_lines(checklist):
            m = None if fenced else parse_checkbox(ln)
            if m:
                items.append(m)
        if not items:
            problems.append("Checklist has no items.")
        for m in items:
            if m[0] not in ("x", "X"):
                problems.append(f"Checklist item is not checked: '{m[1]}'.")
        listed = {norm_item(m[1]) for m in items}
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
