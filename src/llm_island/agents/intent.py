"""Structured agent intents."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

INTENT_KINDS = (
    "move", "talk", "take", "contribute", "propose_rule", "vote", "complain", "work", "rest", "other",
)  # fmt: skip


class Intent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    kind: str
    text: str = ""
    destination: str | None = None
    target: str | None = None
    resource: str | None = None
    amount: float | None = None
    rule_id: str | None = None
    vote: bool | None = None
    cap: float | None = None
    secret: bool = False

    @field_validator("kind")
    @classmethod
    def _known_kind(cls, v: str) -> str:
        if v not in INTENT_KINDS:
            raise ValueError(f"unknown intent kind {v!r}")
        return v

    @field_validator("text", mode="before")
    @classmethod
    def _null_text(cls, v: object) -> object:
        return "" if v is None else v

    @field_validator("amount", "cap")
    @classmethod
    def _finite(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError("must be finite")
        return v

    @classmethod
    def rest(cls, reason: str = "") -> Intent:
        return cls(kind="rest", text=reason)

    @classmethod
    def from_dict(cls, d: dict) -> Intent | None:
        try:
            return cls.model_validate(d)
        except (ValidationError, TypeError, ValueError):
            return None
