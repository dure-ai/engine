"""Bearer token verification for every HTTP route except /healthz (E02a; design 8.3, 8.4, 13.1, 13.2).

Identity comes only from the token: its SHA-256 hash finds the api_tokens row (org, principal, kind, scopes),
and team and role come from the server's principals registry. Client-sent team or role headers, tool
arguments and clientInfo are never read here.

The check runs as ASGI middleware rather than a FastAPI dependency so that a mounted sub-app (the MCP
Streamable HTTP app) passes through the same verifier as the REST routes.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from dure_mem.domain.models import CallerPrincipal
from dure_mem.ports.tokens import TokenStore

# Reasons go to this logger only; the caller always gets the same generic 401 (13.2).
security_log = logging.getLogger("dure_mem.security")

AuthReason = Literal["TOKEN_MISSING", "TOKEN_INVALID", "TOKEN_REVOKED", "PRINCIPAL_NOT_REGISTERED"]

MAX_TOKEN_LENGTH = 512  # far above an issued token; stops hashing arbitrarily large header values


class AuthFailure(Exception):
    def __init__(self, reason: AuthReason, token_id: str | None = None) -> None:
        super().__init__(reason)
        self.reason: AuthReason = reason
        self.token_id = token_id  # an id, never token text, so it is safe to log


def hash_token(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def new_token() -> str:
    """A fresh plaintext token, shown once at issue time. 32 random bytes, so a bare SHA-256 is enough."""
    return "dure_" + secrets.token_urlsafe(32)


class TokenVerifier:
    def __init__(self, store: TokenStore, *, clock: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self.store = store
        self.clock = clock

    def verify(self, authorization: list[str]) -> CallerPrincipal:
        """authorization: every Authorization header value on the request. Raises AuthFailure."""
        if not authorization:
            raise AuthFailure("TOKEN_MISSING")
        if len(authorization) > 1:
            raise AuthFailure("TOKEN_INVALID")
        scheme, _, token = authorization[0].strip().partition(" ")
        if scheme.lower() != "bearer":
            raise AuthFailure("TOKEN_MISSING")
        token = token.strip()
        if not token or len(token) > MAX_TOKEN_LENGTH or any(c.isspace() for c in token):
            raise AuthFailure("TOKEN_INVALID")

        # Revocation is read from the store on every request, so it applies from the next request on (8.4).
        row = self.store.find_token(hash_token(token))
        if row is None:
            raise AuthFailure("TOKEN_INVALID")
        if row.revoked_at is not None:
            raise AuthFailure("TOKEN_REVOKED", row.token_id)
        if row.expires_at is not None and row.expires_at <= self.clock():
            raise AuthFailure("TOKEN_INVALID", row.token_id)  # 13.2 files expiry under TOKEN_INVALID

        principal = self.store.find_principal(row.org_id, row.principal_id)
        if principal is None:  # the api_tokens -> principals foreign key should make this impossible
            raise AuthFailure("PRINCIPAL_NOT_REGISTERED", row.token_id)
        return CallerPrincipal(
            org_id=row.org_id,
            principal_id=row.principal_id,
            team_id=principal.team_id,
            role=principal.role,
            token_kind=row.kind,
            scopes=row.scopes,
        )


class BearerAuthMiddleware:
    """Rejects every request outside public_paths with a generic 401 before any route or tool runs (8.3)."""

    def __init__(self, app: ASGIApp, verifier: TokenVerifier, public_paths: frozenset[str]) -> None:
        self.app = app
        self.verifier = verifier
        self.public_paths = public_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket") or scope["path"] in self.public_paths:
            await self.app(scope, receive, send)
            return
        values = [v.decode("latin-1") for k, v in scope["headers"] if k == b"authorization"]
        try:
            caller = self.verifier.verify(values)
        except AuthFailure as e:
            security_log.warning(
                "auth rejected", extra={"reason": e.reason, "token_id": e.token_id, "path": scope["path"]}
            )
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
                return
            response = JSONResponse(
                {"error": "unauthorized"}, status_code=401, headers={"WWW-Authenticate": "Bearer"}
            )
            await response(scope, receive, send)
            return
        scope.setdefault("state", {})["caller"] = caller
        await self.app(scope, receive, send)


def current_caller(request: Request) -> CallerPrincipal:
    """FastAPI dependency for REST routes behind BearerAuthMiddleware."""
    caller = getattr(request.state, "caller", None)
    if not isinstance(caller, CallerPrincipal):
        raise TypeError("route is not behind BearerAuthMiddleware")
    return caller
