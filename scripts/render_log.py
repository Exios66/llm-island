#!/usr/bin/env python3
"""Render terminal output (with ANSI colours) as a dark-theme terminal screenshot.

Usage: render_log.py LOGFILE OUT.png [--title "$ cmd"]     (LOGFILE '-' reads stdin)

Writes a self-contained HTML page, then screenshots it to OUT.png when node and
playwright are available; otherwise leaves OUT.html and says how to screenshot it.
"""
from __future__ import annotations

import argparse
import html
import os
import re
import subprocess
import sys

COLOURS = {
    30: "#6e7681", 31: "#ff7b72", 32: "#3fb950", 33: "#d29922",
    34: "#58a6ff", 35: "#bc8cff", 36: "#39c5cf", 37: "#c9d1d9",
    90: "#8b949e", 91: "#ffa198", 92: "#56d364", 93: "#e3b341",
    94: "#79c0ff", 95: "#d2a8ff", 96: "#56d4dd", 97: "#f0f6fc",
}
CSI = re.compile(r"\x1b\[([0-9;?]*)([ -/]*[@-~])")
OSC = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")

PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>
html {{ background: #0d1117; }}
body {{ margin: 0; padding: 20px; }}
#term {{ width: 960px; box-sizing: border-box; background: #161b22; color: #c9d1d9;
  border: 1px solid #30363d; border-radius: 8px; padding: 16px 20px; }}
pre {{ margin: 0; font: 14px/1.45 ui-monospace, "SFMono-Regular", Menlo, Consolas, "DejaVu Sans Mono", monospace;
  white-space: pre-wrap; overflow-wrap: anywhere; }}
.title {{ color: #f0f6fc; font-weight: bold; margin-bottom: 8px; }}
.b {{ font-weight: bold; }}
</style></head><body><div id="term">
{title_html}<pre>{body}</pre>
</div></body></html>
"""

SHOT_JS = """
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1000, height: 600 }, deviceScaleFactor: 2 });
  await p.goto('file://' + process.env.RL_HTML);
  await p.screenshot({ path: process.env.RL_OUT, fullPage: true });
  await b.close();
})().catch(e => { console.error(e); process.exit(1); });
"""


def _open(colour, bold) -> str:
    if not (colour or bold):
        return ""
    style = f"color:{colour};" if colour else ""
    return f'<span class="{"b" if bold else ""}" style="{style}">'


def ansi_to_html(text: str) -> str:
    text = OSC.sub("", text.replace("\r\n", "\n"))
    out_lines = []
    colour, bold = None, False
    for line in text.split("\n"):
        if "\r" in line:  # carriage return: later text overwrites (progress bars)
            parts = [p for p in line.split("\r") if p]
            line = parts[-1] if parts else ""
        out = [_open(colour, bold)]  # carry colour state over from the previous line
        pos = 0
        for m in CSI.finditer(line):
            out.append(html.escape(line[pos:m.start()]))
            pos = m.end()
            if m.group(2) != "m":
                continue
            if out[-1:] and (colour or bold):
                out.append("</span>")
            codes = [int(c) for c in m.group(1).split(";") if c.isdigit()] or [0]
            for c in codes:
                if c == 0:
                    colour, bold = None, False
                elif c == 1:
                    bold = True
                elif c == 22:
                    bold = False
                elif c == 39:
                    colour = None
                elif c in COLOURS:
                    colour = COLOURS[c]
            out.append(_open(colour, bold))
        out.append(html.escape(line[pos:]))
        out.append("</span>" if (colour or bold) else "")
        out_lines.append("".join(out))
    return "\n".join(out_lines).rstrip("\n")


def build_page(text: str, title: str | None) -> str:
    title_html = f'<div class="title">{html.escape(title)}</div>\n' if title else ""
    return PAGE.format(title=html.escape(title or "terminal output"), title_html=title_html, body=ansi_to_html(text))


def have_playwright() -> bool:
    try:
        return subprocess.run(["node", "-e", "require('playwright')"], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logfile", help="terminal output file, or - for stdin")
    ap.add_argument("out", help="output PNG path")
    ap.add_argument("--title", help='command line shown on top, e.g. "$ python -m pytest -q"')
    args = ap.parse_args(argv)

    if args.logfile == "-":
        text = sys.stdin.read()
    else:
        with open(args.logfile, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    page = build_page(text, args.title)

    out = os.path.abspath(args.out)
    html_path = os.path.splitext(out)[0] + ".html"
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(page)

    if shutil_which("node") and have_playwright():
        env = dict(os.environ, RL_HTML=html_path, RL_OUT=out)
        r = subprocess.run(["node", "-e", SHOT_JS], env=env, capture_output=True, text=True)
        if r.returncode == 0 and os.path.exists(out):
            os.remove(html_path)
            print(out)
            return 0
        print(f"screenshot failed: {r.stderr.strip()}", file=sys.stderr)
    print(html_path)
    print(f"Open {html_path} in a browser and take a full-page screenshot, or install playwright "
          f"(npm i playwright) and re-run to get {out}.", file=sys.stderr)
    return 0


def shutil_which(name: str):
    import shutil
    return shutil.which(name)


if __name__ == "__main__":
    sys.exit(main())
