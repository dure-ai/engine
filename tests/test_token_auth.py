"""E02a: bearer token verification, the generic 401 and the security log, with the in-memory store."""

import hashlib
import logging
from datetime import UTC, datetime, timedelta
from typing import Annotated

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from dure_mem.adapters.mcp.auth import (
    AuthFailure,
    TokenVerifier,
    current_caller,
    hash_token,
    new_token,
)
from dure_mem.adapters.mcp.server import create_app, create_mcp
from dure_mem.config import TokenSettings
from dure_mem.domain.models import CallerPrincipal, TokenKind
from dure_mem.infra.memory.audit import MemoryAudit
from dure_mem.infra.memory.tokens import MemoryTokenStore
from dure_mem.ports.tokens import PrincipalRecord, TokenRecord

NOW = datetime(2026, 12, 13, 3, 0, tzinfo=UTC)


class World:
    def __init__(self) -> None:
        self.now = NOW
        self.store = MemoryTokenStore()
        self.store.add_principal(PrincipalRecord("org-1", "alice", "team-a", "reviewer"))
        self.verifier = TokenVerifier(self.store, clock=lambda: self.now)

    def issue(
        self,
        *,
        principal_id: str = "alice",
        kind: TokenKind = "agent",
        expires_at: datetime | None = None,
        token_id: str = "tok-1",
        scopes: frozenset[str] = frozenset({"memory:read"}),
    ) -> str:
        token = new_token()
        self.store.add_token(
            TokenRecord(token_id, hash_token(token), "org-1", principal_id, kind, scopes, expires_at, None)
        )
        return token


@pytest.fixture
def world() -> World:
    return World()


def reason_of(world: World, headers: list[str]) -> str:
    with pytest.raises(AuthFailure) as e:
        _ = world.verifier.verify(headers)
    return e.value.reason


def test_valid_token_gives_identity_from_the_token_row_and_the_principals_registry(world: World):
    token = world.issue(kind="human")
    caller = world.verifier.verify([f"Bearer {token}"])
    assert caller == CallerPrincipal("org-1", "alice", "team-a", "reviewer", "human", frozenset({"memory:read"}))


def test_store_keys_tokens_by_sha256_only(world: World):
    token = world.issue()
    row = world.store.find_token(hashlib.sha256(token.encode()).digest())
    assert row is not None and token not in repr(row)


@pytest.mark.parametrize(
    ("headers", "reason"),
    [
        ([], "TOKEN_MISSING"),
        (["Basic YWxpY2U6cHc="], "TOKEN_MISSING"),
        (["Bearer"], "TOKEN_INVALID"),
        (["Bearer two words"], "TOKEN_INVALID"),
        (["Bearer " + "x" * 600], "TOKEN_INVALID"),
        (["Bearer dure_not-issued"], "TOKEN_INVALID"),
    ],
)
def test_bad_headers_are_rejected_with_their_reason(world: World, headers: list[str], reason: str):
    assert reason_of(world, headers) == reason


def test_two_authorization_headers_are_rejected(world: World):
    token = world.issue()
    assert reason_of(world, [f"Bearer {token}", f"Bearer {token}"]) == "TOKEN_INVALID"


def test_scheme_is_case_insensitive(world: World):
    token = world.issue()
    assert world.verifier.verify([f"bearer {token}"]).principal_id == "alice"


def test_revocation_applies_from_the_next_request(world: World):
    token = world.issue()
    _ = world.verifier.verify([f"Bearer {token}"])
    world.store.revoke("tok-1", NOW)
    assert reason_of(world, [f"Bearer {token}"]) == "TOKEN_REVOKED"


def test_expiry_is_token_invalid_and_a_null_expiry_never_expires(world: World):
    expiring = world.issue(expires_at=NOW + timedelta(hours=1), token_id="tok-1")
    lasting = world.issue(expires_at=None, token_id="tok-2")
    world.now = NOW + timedelta(hours=1)
    assert reason_of(world, [f"Bearer {expiring}"]) == "TOKEN_INVALID"
    world.now = NOW + timedelta(days=3650)
    assert world.verifier.verify([f"Bearer {lasting}"]).principal_id == "alice"


def test_token_whose_principal_is_not_registered_is_rejected(world: World):
    token = world.issue(principal_id="ghost")
    assert reason_of(world, [f"Bearer {token}"]) == "TOKEN_INVALID"


def test_token_settings_give_expiry_by_kind():
    settings = TokenSettings()
    assert settings.expires_at("agent", NOW) == NOW + timedelta(days=30)
    assert settings.expires_at("human", NOW) == NOW + timedelta(days=90)
    assert TokenSettings(agent_ttl=None).expires_at("agent", NOW) is None


def app_with_whoami(world: World) -> FastAPI:
    app = create_app(world.verifier, create_mcp(MemoryAudit()))

    @app.get("/whoami")
    def whoami(caller: Annotated[CallerPrincipal, Depends(current_caller)]) -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {"principal_id": caller.principal_id, "team_id": caller.team_id, "role": caller.role}

    return app


def test_healthz_needs_no_token(world: World):
    response = TestClient(create_app(world.verifier, create_mcp(MemoryAudit()))).get("/healthz")
    assert response.status_code == 200


def test_every_failure_gets_the_same_generic_401_and_the_reason_only_in_the_security_log(
    world: World, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.WARNING, logger="dure_mem.security")
    revoked = world.issue(token_id="tok-r")
    world.store.revoke("tok-r", NOW)
    client = TestClient(app_with_whoami(world))
    cases = {
        "TOKEN_MISSING": {},
        "TOKEN_INVALID": {"Authorization": "Bearer dure_forged"},
        "TOKEN_REVOKED": {"Authorization": f"Bearer {revoked}"},
    }
    bodies = set()
    for headers in cases.values():
        response = client.get("/whoami", headers=headers)
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        bodies.add(response.text)
    assert bodies == {'{"error":"unauthorized"}'}
    assert [r.__dict__["reason"] for r in caplog.records] == list(cases)
    logged = "\n".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records)
    assert revoked not in logged and "dure_forged" not in logged


def test_client_sent_team_and_role_are_ignored(world: World):
    token = world.issue()
    client = TestClient(app_with_whoami(world))
    response = client.get(
        "/whoami?team_id=team-b&role=admin",
        headers={"Authorization": f"Bearer {token}", "X-Team-Id": "team-b", "X-Role": "admin"},
    )
    assert response.status_code == 200
    assert response.json() == {"principal_id": "alice", "team_id": "team-a", "role": "reviewer"}


def test_schema_pages_are_not_served_without_a_token(world: World):
    client = TestClient(create_app(world.verifier, create_mcp(MemoryAudit())))
    assert client.get("/openapi.json").status_code == 401
    assert client.get("/docs").status_code == 401
