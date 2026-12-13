"""The vendored three.js file: pinned by sha256, safe to inline, and shipped as package data."""

import hashlib
import re
import shutil
import tomllib
from pathlib import Path

import pytest

from llm_island.viz import vendored

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
VIZ_DIR = ROOT / "src" / "llm_island" / "viz"

TARBALL_SHA256 = "4a608a355dcaba72e0e5383cdc814303f5b6060b43c238cdf6932dceb699238d"
LICENSE_SHA256 = "4c40a1ef62450b857c3b2aaf294936304cd552d965fbcd9d32d4c5bcf4ba4454"
THREE_LENGTH = 691648


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_vendored_three_pinned():
    vendor = vendored.VENDOR_DIR
    data = (vendor / "three.module.min.js").read_bytes()
    assert vendored.THREE_VERSION == "0.170.0"
    assert vendored.THREE_SHA256 == "08fd7545d13d2c7fb65ab691530a802dafefd638596501854f267d0fb13c39e7"
    assert _sha256(data) == vendored.THREE_SHA256
    assert len(data) == THREE_LENGTH
    assert vendored.read_three() == data.decode("ascii")

    licence = (vendor / "three.LICENSE").read_bytes()
    assert b"The MIT License" in licence
    assert _sha256(licence) == LICENSE_SHA256

    notes = (vendor / "VENDOR.txt").read_text(encoding="utf-8")
    assert "0.170.0" in notes
    assert TARBALL_SHA256 in notes
    assert vendored.THREE_SHA256 in notes
    assert LICENSE_SHA256 in notes
    assert "https://registry.npmjs.org/three/-/three-0.170.0.tgz" in notes


def test_vendored_three_is_safe_to_inline():
    text = vendored.read_three()
    lowered = text.lower()
    for token in ("</script", "<script", "<!--"):
        assert token not in lowered, token
    assert text.isascii()


def test_tampered_three_rejected(monkeypatch, tmp_path):
    copy = tmp_path / "vendor"
    shutil.copytree(vendored.VENDOR_DIR, copy)
    target = copy / "three.module.min.js"
    data = bytearray(target.read_bytes())
    data[1000] = ord("X") if data[1000] != ord("X") else ord("Y")
    target.write_bytes(bytes(data))
    monkeypatch.setattr(vendored, "VENDOR_DIR", copy)
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        vendored.read_three()


def glob_to_regex(pattern: str) -> re.Pattern:
    """Hatch-style glob on a posix path: `**/` is zero or more directories, `*` is within one
    segment. Deliberately not PurePath.match (`**` there is one segment) and not full_match
    (Python 3.13+; the project supports 3.11)."""
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:[^/]+/)*")
            i += 3
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out))


def _wheel_include() -> list[str]:
    cfg = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    return cfg["tool"]["hatch"]["build"]["targets"]["wheel"]["include"]


def _matched(path: str, patterns: list[str]) -> bool:
    return any(glob_to_regex(p).fullmatch(path) for p in patterns)


def test_package_data_patterns():
    patterns = _wheel_include()
    # The helper itself: it matches what it should and nothing else.
    assert _matched("src/llm_island/cli.py", ["src/llm_island/**/*.py"])
    assert _matched("src/llm_island/cli.py", ["src/llm_island/*.py"])
    assert not _matched("src/llm_island/cli.js", ["src/llm_island/**/*.py"])
    assert _matched("src/llm_island/viz/app/main.js", ["src/llm_island/**/*.js"])
    # Non-vacuity: a path no pattern covers is not matched.
    assert not _matched("src/llm_island/viz/x.bin", patterns)

    files = sorted(
        p.relative_to(ROOT).as_posix()
        for p in VIZ_DIR.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    assert files, "no files under src/llm_island/viz"
    unpackaged = [f for f in files if not _matched(f, patterns)]
    assert unpackaged == []
