"""Build the self-contained viewer HTML: digest, vendored three.js and app files in one page."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
from pathlib import Path

import click

from llm_island.viz.digest import DETAIL_LEVELS, RunFiles, build_digest, load_run
from llm_island.viz.vendored import read_three

APP_FILES: tuple[str, ...] = ("util.js", "look.js", "scene.js", "sky.js", "water.js", "quality.js", "agents.js", "social.js", "panel.js", "main.js")
DIGEST_BUDGET_BYTES = 2_500_000
HTML_BUDGET_BYTES = 3_500_000
REFERENCE_HTML_BYTES = 1_200_000

_VIZ_DIR = Path(__file__).resolve().parent
_APP_DIR = _VIZ_DIR / "app"
_PLACEHOLDER = re.compile(r"\{\{(TITLE|CSP|CSS|DIGEST|THREE|APP)\}\}")
_FORBIDDEN_IN_SCRIPT = re.compile(r"</script|<!--", re.IGNORECASE)
_JSON_ESCAPES = {"<": "\\u003c", ">": "\\u003e", "&": "\\u0026"}


def embed_json(obj: object) -> str:
    """Compact, ASCII-only JSON in which `<`, `>` and `&` are escaped, so `</script>` cannot occur."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    for char, escape in _JSON_ESCAPES.items():
        text = text.replace(char, escape)
    return text


def fit_digest(run: RunFiles) -> tuple[dict, str]:
    """The digest at the first detail level whose embedded JSON fits the budget, else `no_text`.

    The layout is built once (with the first digest) and reused for every level.
    """
    digest, layout = None, None
    for level in DETAIL_LEVELS:
        digest = build_digest(run, level, layout=layout)
        layout = digest["layout"]
        text = embed_json(digest)
        if len(text) <= DIGEST_BUDGET_BYTES:
            break
    else:
        click.echo(f"warning: viz digest is {len(text)} bytes at no_text (budget {DIGEST_BUDGET_BYTES})", err=True)
    return digest, text


def _read_app() -> str:
    parts = [(_APP_DIR / name).read_text(encoding="utf-8") for name in APP_FILES]
    return "\n".join(parts)


def build_html(run_dir: Path) -> str:
    run = load_run(Path(run_dir))
    digest, digest_json = fit_digest(run)
    three = read_three()
    app = _read_app()
    for what, text in (("three.js", three), ("app script", app)):
        if _FORBIDDEN_IN_SCRIPT.search(text):
            raise RuntimeError(f"{what} contains a sequence that would end its script element")
    meta = digest["meta"]
    parts = [str(x) for x in (meta.get("experiment"), meta.get("condition")) if x is not None]
    if meta.get("seed") is not None:
        parts.append(f"seed {meta['seed']}")
    title = html.escape("LLM Island — " + ("/".join(parts) if parts else "no run_start logged"))
    app_hash = base64.b64encode(hashlib.sha256(app.encode("utf-8")).digest()).decode("ascii")
    csp = (
        f"default-src 'none'; script-src 'sha256-{app_hash}' blob:; "
        "style-src 'unsafe-inline'; img-src data: blob:"
    )
    values = {
        "TITLE": title,
        "CSP": csp,
        "CSS": (_APP_DIR / "viz.css").read_text(encoding="utf-8"),
        "DIGEST": digest_json,
        "THREE": three,
        "APP": app,
    }
    template = (_VIZ_DIR / "template.html").read_text(encoding="utf-8")
    return _PLACEHOLDER.sub(lambda m: values[m.group(1)], template)


class OutputRefusedError(ValueError):
    """`--out` names an existing file of the run itself (its logs), which must never be overwritten."""


def _check_out(run_dir: Path, out: Path) -> None:
    target, root = out.resolve(), run_dir.resolve()
    if target.is_file() and target.is_relative_to(root) and target.name != "viz.html":
        raise OutputRefusedError(f"refusing to overwrite {out}: it is a file of the run (only viz.html may be replaced)")


def write_html(run_dir: Path, out: Path | None = None) -> Path:
    run_dir = Path(run_dir)
    out = Path(out) if out is not None else run_dir / "viz.html"
    _check_out(run_dir, out)
    page = build_html(run_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = page.encode("utf-8")
    out.write_bytes(data)
    if len(data) > HTML_BUDGET_BYTES:
        click.echo(f"warning: viz.html is {len(data)} bytes (budget {HTML_BUDGET_BYTES})", err=True)
    return out
