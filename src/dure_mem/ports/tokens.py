"""Token and principal lookup port.

Read-only on purpose: the app role may read api_tokens and principals, and of api_tokens it may change only
last_used_at. Issuing and revoking tokens is the operator CLI's job, with the migration role.

The lookup is async: its implementation waits on the database, and the bearer middleware awaits it on the event loop.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, TypedDict, Unpack

from dure_mem.domain.principals import PrincipalRecord
from dure_mem.domain.tokens import Role, Scope, ScopeError, TokenKind, parse_scopes, scopes_over_cap


class TokenColumns(TypedDict):
    """The api_tokens columns a token is read from, as the database returns them. Every reader selects these
    (infra/postgres/token_store.token_columns) and TokenRecord.from_row takes them; TokenRecord has a field for each,
    and tests/test_token_state.py keeps the two in step. It leaves out the digest: the digest is the lookup key, so
    whoever looks a token up already has it, and a listing never needs it."""

    token_id: str
    org_id: str
    principal_id: str
    kind: TokenKind
    scopes: Sequence[str]
    expires_at: datetime | None
    revoked_at: datetime | None
    last_used_at: datetime | None
    created_by: str
    created_at: datetime


# What a token can be used for at a moment. Revoked wins over expired.
type TokenState = Literal["active", "revoked", "expired"]


@dataclass(frozen=True)
class TokenRecord:
    """One api_tokens row, the one model of a token for every code path that reads the table, built from its
    TokenColumns. The plaintext token is never stored at all."""

    token_id: str
    org_id: str  # a token is found by its digest alone, so its org comes from the row
    principal_id: str
    kind: TokenKind
    scopes: frozenset[Scope]
    expires_at: datetime | None  # None: the token does not expire
    revoked_at: datetime | None
    last_used_at: datetime | None
    created_by: str  # the database role that issued it
    created_at: datetime

    def state_at(self, now: datetime) -> TokenState:
        """The token's state at now, by the caller's one clock. The only Python code that compares revoked_at or
        expires_at: the verifier passes its clock, the operator listing the database's time read with the rows. The
        SQL filter for active tokens (operator_registry.ACTIVE) states the same rule, and a contract test keeps the
        two in step. A token expires at expires_at itself, and an expiry with no time zone cannot be compared, so it
        counts as expired."""
        if self.revoked_at is not None:
            return "revoked"
        if self.expires_at is not None and (self.expires_at.tzinfo is None or self.expires_at <= now):
            return "expired"
        return "active"

    def scopes_over_cap(self, role: Role) -> frozenset[Scope]:
        """The scopes this token carries that a principal with this role may not hold."""
        return scopes_over_cap(self.kind, role, self.scopes)

    @classmethod
    def from_row(cls, **columns: Unpack[TokenColumns]) -> TokenRecord:
        """A stored row. Stored scopes that are not valid refuse the whole row, with a message naming the token
        id, so an operator can revoke it."""
        token_id = columns["token_id"]
        try:
            parsed = parse_scopes(columns["scopes"])
        except ScopeError as e:
            raise ScopeError(f"token {token_id} has {e}") from None
        return cls(
            token_id=token_id,
            org_id=columns["org_id"],
            principal_id=columns["principal_id"],
            kind=columns["kind"],
            scopes=parsed,
            expires_at=columns["expires_at"],
            revoked_at=columns["revoked_at"],
            last_used_at=columns["last_used_at"],
            created_by=columns["created_by"],
            created_at=columns["created_at"],
        )


@dataclass(frozen=True)
class TokenMatch:
    """A token and its principal, read together. principal is None only if the api_tokens -> principals foreign
    key were broken."""

    token: TokenRecord
    principal: PrincipalRecord | None


class TokenLookup(Protocol):
    async def __call__(self, token_hash: bytes) -> TokenMatch | None:
        """The token with this digest and its principal, in one statement, so the identity a request gets comes
        from one consistent state of both tables. Nothing is cached, so the verifier sees a revocation, and a role
        change that narrows the token's scopes, from the next request on.

        A database failure leaves as a StoreError. PrincipalRecord checks the id rules and the role when it is built,
        so an implementation that reads a stored row breaking them gets a ValueError from the constructor. Nothing
        turns that into a refusal on this path: the verifier lets it reach the middleware, which answers 500. The
        operator commands catch it and refuse with the row's id instead."""
        ...
