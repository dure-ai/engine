"""The rules for the names the operator commands write: org, principal and team ids. Standard library only."""

from __future__ import annotations

from dataclasses import dataclass

from dure_mem.domain.tokens import ROLES, Role

# Audit columns name a person's principal id, or one of these actors for a decision no person made.
SEED_ACTOR = "seed"
ENGINE_ACTOR = "engine"
# The owner id of the org-wide scope.
ORG_WIDE_OWNER = "*"


@dataclass(frozen=True)
class NameRule:
    """What a stored id must look like: not blank, printable (no NUL, tab or newline, which would also break the
    tab-separated `dure token list`), no spaces around it, and not one of the values reserved for this kind of
    id. A reserved value would read as the org-wide scope or as a non-human actor in the audit trail."""

    kind: str
    reserved: frozenset[str] = frozenset()

    def check(self, text: str) -> None:
        """Raise ValueError naming the first problem, if there is one."""
        if not text.strip():
            raise ValueError(f"{self.kind} must not be blank")
        if not text.isprintable():
            raise ValueError(f"{self.kind} must be printable, got {text!r}")
        if text != text.strip():
            raise ValueError(f"{self.kind} must not have surrounding spaces, got {text!r}")
        if text in self.reserved:
            raise ValueError(f"{self.kind} {text!r} is reserved")


NAME = NameRule("name")
PRINCIPAL_ID = NameRule("principal id", frozenset({ORG_WIDE_OWNER, SEED_ACTOR, ENGINE_ACTOR}))
TEAM_ID = NameRule("team id", frozenset({ORG_WIDE_OWNER}))


@dataclass(frozen=True)
class Registration:
    """A principal to register in an org: its id, team and role. It cannot be built with an unusable id or an
    unknown role, so neither the seed nor `principal add` can store one."""

    principal_id: str
    team_id: str
    role: Role

    def __post_init__(self) -> None:
        PRINCIPAL_ID.check(self.principal_id)
        TEAM_ID.check(self.team_id)
        if self.role not in ROLES:
            raise ValueError(f"unknown role {self.role!r}")
