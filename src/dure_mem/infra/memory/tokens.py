"""In-memory TokenStore, for tests and for running before the Postgres layer exists (E01)."""

from __future__ import annotations

import dataclasses
from datetime import datetime

from dure_mem.ports.tokens import PrincipalRecord, TokenRecord


class MemoryTokenStore:
    """add_token, add_principal and revoke stand in for the operator CLI; the port itself is read-only."""

    def __init__(self) -> None:
        self._tokens: dict[bytes, TokenRecord] = {}
        self._principals: dict[tuple[str, str], PrincipalRecord] = {}

    def find_token(self, token_hash: bytes) -> TokenRecord | None:
        return self._tokens.get(token_hash)

    def find_principal(self, org_id: str, principal_id: str) -> PrincipalRecord | None:
        return self._principals.get((org_id, principal_id))

    def add_principal(self, principal: PrincipalRecord) -> None:
        self._principals[(principal.org_id, principal.principal_id)] = principal

    def add_token(self, token: TokenRecord) -> None:
        self._tokens[token.token_hash] = token

    def revoke(self, token_id: str, at: datetime) -> None:
        for key, token in self._tokens.items():
            if token.token_id == token_id:
                self._tokens[key] = dataclasses.replace(token, revoked_at=at)
                return
        raise KeyError(token_id)
