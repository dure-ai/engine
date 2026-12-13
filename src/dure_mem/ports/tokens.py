"""Token and principal lookup port (E02a).

Read-only on purpose: the app role may only SELECT api_tokens and principals (12.2). Issuing and revoking
tokens is the operator CLI's job (dure token issue/revoke, #4). Until the Postgres layer lands (E01), the
in-memory store in infra/memory/tokens.py stands behind this port.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from dure_mem.domain.models import Role, TokenKind


@dataclass(frozen=True)
class TokenRecord:
    """One api_tokens row. The plaintext token is never stored, only its SHA-256 hash (8.4)."""

    token_id: str
    token_hash: bytes
    org_id: str
    principal_id: str
    kind: TokenKind
    scopes: frozenset[str]
    expires_at: datetime | None  # None: the token does not expire (expiry policy is open decision 27)
    revoked_at: datetime | None


@dataclass(frozen=True)
class PrincipalRecord:
    """One principals row: the server's own record of a caller's team and role."""

    org_id: str
    principal_id: str
    team_id: str
    role: Role


class TokenStore(Protocol):
    def find_token(self, token_hash: bytes) -> TokenRecord | None: ...

    def find_principal(self, org_id: str, principal_id: str) -> PrincipalRecord | None: ...
