"""The vendored three.js build the viewer inlines, pinned by sha256."""

from __future__ import annotations

import hashlib
from pathlib import Path

THREE_VERSION = "0.170.0"
THREE_SHA256 = "08fd7545d13d2c7fb65ab691530a802dafefd638596501854f267d0fb13c39e7"
VENDOR_DIR: Path = Path(__file__).resolve().parent / "vendor"
THREE_FILE = "three.module.min.js"


def read_three() -> str:
    """Return the vendored three.js source, refusing any file that is not the pinned build."""
    data = (VENDOR_DIR / THREE_FILE).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != THREE_SHA256:
        raise RuntimeError(
            f"vendored three.js sha256 mismatch: {digest} (expected {THREE_SHA256}) in {VENDOR_DIR / THREE_FILE}"
        )
    return data.decode("ascii")
