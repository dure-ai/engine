"""Token kinds, scopes and the caps that decide which scopes a token may carry (13.1)."""

from __future__ import annotations

import hashlib
import secrets
from typing import Literal

TokenKind = Literal["agent", "human"]
Role = Literal["member", "reviewer", "admin"]

TOKEN_KINDS: tuple[TokenKind, ...] = ("agent", "human")
ROLES: tuple[Role, ...] = ("member", "reviewer", "admin")

WRITE_ORG = "memory:write:org"

# The first admin token gets these; memory:write:org is never a default.
DEFAULT_ADMIN_SCOPES = frozenset(
    {
        "memory:read",
        "memory:write:personal",
        "memory:write:team",
        "memory:decide",
        "memory:retract",
        "memory:delete",
        "memory:policy",
        "memory:admin",
    }
)
ALL_SCOPES = DEFAULT_ADMIN_SCOPES | {WRITE_ORG}

# An agent token never decides, retracts, deletes, changes policy or administers.
KIND_CAPS: dict[TokenKind, frozenset[str]] = {
    "agent": ALL_SCOPES
    - {"memory:decide", "memory:retract", "memory:delete", "memory:policy", "memory:admin"},
    "human": ALL_SCOPES,
}

# Only the admin cap is known from the issue text. The member and reviewer caps are in 13.1 item 4,
# which this change could not read, so issuing for those roles fails until they are filled in.
ROLE_CAPS: dict[Role, frozenset[str]] = {
    "admin": ALL_SCOPES,
}


class ScopeError(ValueError):
    pass


def allowed_scopes(kind: TokenKind, role: Role) -> frozenset[str]:
    role_cap = ROLE_CAPS.get(role)
    if role_cap is None:
        raise ScopeError(f"the scope cap for role {role} is not defined yet")
    return KIND_CAPS[kind] & role_cap


def grant_scopes(kind: TokenKind, role: Role, requested: frozenset[str] | None) -> frozenset[str]:
    """The scopes to store on a new token. With no request, everything allowed except memory:write:org.
    A request above the cap fails as a whole; nothing is silently dropped."""
    allowed = allowed_scopes(kind, role)
    if requested is None:
        return allowed - {WRITE_ORG}
    unknown = requested - ALL_SCOPES
    if unknown:
        raise ScopeError(f"unknown scopes: {', '.join(sorted(unknown))}")
    over = requested - allowed
    if over:
        raise ScopeError(f"over the {kind}/{role} cap: {', '.join(sorted(over))}")
    if not requested:
        raise ScopeError("a token needs at least one scope")
    return requested


def new_token() -> str:
    return "dure_" + secrets.token_urlsafe(32)


def hash_token(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()
