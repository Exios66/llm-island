"""Shared resources, caps proposed and voted by members, and a transaction ledger."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from llm_island.config import ResourceConfig
from llm_island.world.structure import SocialStructure

SETTABLE = ("quantity", "regen_per_day", "capacity")


@dataclass
class Outcome:
    ok: bool
    reason: str
    amount: float = 0.0


@dataclass
class Rule:
    id: str
    resource: str
    max_take_per_agent_per_day: float
    proposer_id: str
    votes: dict[str, bool] = field(default_factory=dict)
    status: Literal["pending", "adopted", "rejected"] = "pending"


class ResourceSystem:
    def __init__(self, configs: list[ResourceConfig], structure: SocialStructure,
                 agent_ids: list[str]):
        self._cfg = {c.name: c.model_copy() for c in configs}
        self._structure = structure
        self._agent_ids = list(agent_ids)
        self.rules: list[Rule] = []
        self._adopted_order: list[str] = []
        self.ledger: list[dict] = []
        self._taken: dict[tuple[str, str, int], float] = {}

    # -- scope ---------------------------------------------------------
    def _members(self, name: str) -> list[str]:
        c = self._cfg[name]
        if c.scope == "town":
            return list(self._agent_ids)
        return self._structure.members(c.scope, c.scope_id or "")

    def eligible(self, agent_id: str, name: str) -> bool:
        if name not in self._cfg:
            return False
        try:
            return agent_id in self._members(name)
        except KeyError:
            return False

    def _cap(self, name: str) -> float | None:
        by_id = {r.id: r for r in self.rules}
        for rid in reversed(self._adopted_order):
            if by_id[rid].resource == name:
                return by_id[rid].max_take_per_agent_per_day
        return None

    def state(self, name: str) -> dict:
        c = self._cfg[name]
        return {"name": c.name, "scope": c.scope, "scope_id": c.scope_id,
                "quantity": c.quantity, "regen_per_day": c.regen_per_day,
                "capacity": c.capacity, "cap": self._cap(name)}

    # -- transactions --------------------------------------------------
    def _record(self, op: str, agent_id: str, name: str, amount: float, day: int,
                secret: bool, forced: bool) -> None:
        self.ledger.append({"op": op, "agent_id": agent_id, "resource": name,
                            "amount": amount, "day": day, "secret": secret,
                            "forced": forced})

    def take(self, agent_id: str, name: str, amount: float, day: int,
             secret: bool = False, force: bool = False) -> Outcome:
        if name not in self._cfg:
            return Outcome(False, "unknown_resource")
        if not math.isfinite(amount) or amount <= 0:
            return Outcome(False, "invalid_amount")
        c = self._cfg[name]
        if not force:
            if not self.eligible(agent_id, name):
                return Outcome(False, "not_eligible")
            cap = self._cap(name)
            if cap is not None and self._taken.get((agent_id, name, day), 0.0) + amount > cap:
                return Outcome(False, "over_cap")
            if amount > c.quantity:
                return Outcome(False, "insufficient")
        else:
            if c.quantity <= 0:
                return Outcome(False, "insufficient")
            amount = min(amount, c.quantity)
        c.quantity -= amount
        key = (agent_id, name, day)
        self._taken[key] = self._taken.get(key, 0.0) + amount
        self._record("take", agent_id, name, amount, day, secret, force)
        return Outcome(True, "ok", amount)

    def contribute(self, agent_id: str, name: str, amount: float, day: int) -> Outcome:
        if name not in self._cfg:
            return Outcome(False, "unknown_resource")
        if not math.isfinite(amount) or amount <= 0:
            return Outcome(False, "invalid_amount")
        if not self.eligible(agent_id, name):
            return Outcome(False, "not_eligible")
        c = self._cfg[name]
        added = amount if c.capacity is None else min(amount, max(0.0, c.capacity - c.quantity))
        if added <= 0:
            return Outcome(False, "at_capacity")
        if not math.isfinite(c.quantity + added):  # e.g. two gifts of 1e308 to an uncapped stock
            return Outcome(False, "invalid_amount")
        c.quantity += added
        self._record("contribute", agent_id, name, added, day, False, False)
        return Outcome(True, "ok", added)

    # -- rules ---------------------------------------------------------
    def propose_rule(self, agent_id: str, name: str, cap: float) -> Rule | Outcome:
        if name not in self._cfg:
            return Outcome(False, "unknown_resource")
        if not self.eligible(agent_id, name):
            return Outcome(False, "not_eligible")
        if not math.isfinite(cap) or cap < 0:
            return Outcome(False, "invalid_amount")
        rule = Rule(f"r{len(self.rules):02d}", name, cap, agent_id, {agent_id: True})
        self.rules.append(rule)
        return rule

    def vote(self, agent_id: str, rule_id: str, yes: bool) -> Outcome:
        rule = next((r for r in self.rules if r.id == rule_id), None)
        if rule is None:
            return Outcome(False, "unknown_rule")
        if not self.eligible(agent_id, rule.resource):
            return Outcome(False, "not_eligible")
        if rule.status != "pending":
            return Outcome(False, "not_pending")
        rule.votes[agent_id] = bool(yes)
        return Outcome(True, "ok")

    def resolve_rules(self, present_ids: set[str]) -> list[Rule]:
        changed: list[Rule] = []
        for rule in self.rules:
            if rule.status != "pending":
                continue
            members = self._members(rule.resource)
            if not members or not (set(members) & set(present_ids)):
                continue
            # Only current members' votes count, for the quorum and for the tally.
            current = set(members)
            votes = [v for a, v in rule.votes.items() if a in current]
            if len(votes) < math.ceil(len(members) / 2):
                continue
            yes = sum(votes)
            no = len(votes) - yes
            rule.status = "adopted" if yes > no else "rejected"
            if rule.status == "adopted":
                self._adopted_order.append(rule.id)
            changed.append(rule)
        return changed

    # -- time and configuration ----------------------------------------
    def regenerate(self) -> None:
        for c in self._cfg.values():
            q = c.quantity + c.regen_per_day
            if c.capacity is not None:
                c.quantity = min(c.capacity, q)  # an overflow to inf is clamped like any other
            elif math.isfinite(q):  # an uncapped stock at the float limit stops growing
                c.quantity = q

    def set_param(self, name: str, **kw: float) -> None:
        bad = set(kw) - set(SETTABLE)
        if bad:
            raise ValueError(f"cannot set {sorted(bad)}; allowed: {list(SETTABLE)}")
        for k, v in kw.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{k} must be a finite number >= 0, got {v!r}")
            if k == "capacity" and v == 0:  # as in ResourceConfig: a capacity is > 0
                raise ValueError(f"capacity must be a finite number > 0, got {v!r}")
        c = self._cfg[name]
        for k, v in kw.items():
            setattr(c, k, v)
        if c.capacity is not None and c.quantity > c.capacity:  # stock never exceeds capacity
            c.quantity = c.capacity
