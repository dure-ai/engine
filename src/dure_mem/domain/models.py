"""Domain value objects. Standard library only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ScopeType = Literal["personal", "team", "org"]
Role = Literal["member", "reviewer", "admin"]
TokenKind = Literal["agent", "human", "ci"]


@dataclass(frozen=True)
class ScopeRef:
    org_id: str
    scope_type: ScopeType
    owner_id: str  # org: "*", team: team_id, personal: principal_id


@dataclass(frozen=True)
class CallerPrincipal:
    """Built only by token verification (adapters/mcp/auth.py), never from tool input (11.4).

    org_id and principal_id come from the token row; team_id and role from the server's principals registry.
    Scope checks finish at the adapters/mcp entry; the storage layer looks only at org, team, principal and role.
    """

    org_id: str
    principal_id: str
    team_id: str
    role: Role
    token_kind: TokenKind
    scopes: frozenset[str]  # api_tokens.scopes, used only by the entry scope check
