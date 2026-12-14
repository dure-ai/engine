"""Bearer token verification, the generic 401 and the security log, with the in-memory store."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta
from typing import Annotated

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request
from starlette.websockets import WebSocketDisconnect

from dure_mem.adapters.mcp.auth import AuthFailure, caller_of
from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.server import create_app
from dure_mem.domain.models import CallerPrincipal
from dure_mem.domain.tokens import IssuedToken
from dure_mem.ports.tokens import PrincipalRecord, TokenRecord
from tests.auth_world import NOW, MemoryAudit, World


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
    assert row is not None
    assert token not in repr(row)


def test_an_issued_token_keeps_its_plaintext_out_of_its_repr():
    token = IssuedToken.new()
    assert token.plaintext.startswith("dure_")
    assert token.plaintext not in repr(token)


def test_an_issued_token_digest_is_what_the_verifier_looks_up():
    token = IssuedToken.new()
    assert token.digest == hashlib.sha256(token.plaintext.encode()).digest()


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
    world.store.revoke(world.token_id_of(token), NOW)
    assert reason_of(world, [f"Bearer {token}"]) == "TOKEN_REVOKED"


def test_an_expired_token_is_token_invalid(world: World):
    token = world.issue(expires_at=NOW + timedelta(hours=1))
    world.now = NOW + timedelta(hours=1)
    assert reason_of(world, [f"Bearer {token}"]) == "TOKEN_INVALID"


def test_a_null_expiry_never_expires(world: World):
    token = world.issue(expires_at=None)
    world.now = NOW + timedelta(days=3650)
    assert world.verifier.verify([f"Bearer {token}"]).principal_id == "alice"


def test_an_expiry_without_a_time_zone_is_token_invalid_not_a_crash(world: World):
    token = world.issue(expires_at=datetime(2030, 1, 1))  # naive, so it cannot be compared with the clock
    assert reason_of(world, [f"Bearer {token}"]) == "TOKEN_INVALID"


def test_token_whose_principal_is_not_registered_is_rejected(world: World):
    token = world.issue(principal_id="ghost")
    assert reason_of(world, [f"Bearer {token}"]) == "TOKEN_INVALID"


def app_with_whoami(world: World) -> FastAPI:
    app = create_app(world.verifier, DureMCPServer(MemoryAudit()))

    @app.get("/whoami")
    def whoami(caller: Annotated[CallerPrincipal, Depends(caller_of)]) -> dict[str, str]:
        return {"principal_id": caller.principal_id, "team_id": caller.team_id, "role": caller.role}

    return app


@pytest.mark.parametrize("reason", ["TOKEN_MISSING", "TOKEN_INVALID", "TOKEN_REVOKED"])
def test_every_failure_gets_the_same_generic_401(world: World, reason: str):
    revoked = world.issue()
    world.store.revoke(world.token_id_of(revoked), NOW)
    headers = {
        "TOKEN_MISSING": {},
        "TOKEN_INVALID": {"Authorization": "Bearer dure_forged"},
        "TOKEN_REVOKED": {"Authorization": f"Bearer {revoked}"},
    }[reason]
    response = TestClient(app_with_whoami(world)).get("/whoami", headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.text == '{"error":"unauthorized"}'


def test_the_reason_and_token_id_are_in_the_security_log_message(world: World, caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.WARNING, logger="dure_mem.security")
    revoked = world.issue()
    token_id = world.token_id_of(revoked)
    world.store.revoke(token_id, NOW)
    _ = TestClient(app_with_whoami(world)).get("/whoami", headers={"Authorization": f"Bearer {revoked}"})
    [record] = caplog.records
    assert "TOKEN_REVOKED" in record.getMessage()
    assert f"token_id={token_id}" in record.getMessage()


@pytest.mark.parametrize("kind", ["revoked", "forged"])
def test_the_security_log_never_holds_token_text(world: World, caplog: pytest.LogCaptureFixture, kind: str):
    caplog.set_level(logging.WARNING, logger="dure_mem.security")
    token = world.issue() if kind == "revoked" else "dure_forged"
    if kind == "revoked":
        world.store.revoke(world.token_id_of(token), NOW)
    _ = TestClient(app_with_whoami(world)).get("/whoami", headers={"Authorization": f"Bearer {token}"})
    [record] = caplog.records  # the token reached the log path
    assert token not in f"{record.getMessage()} {record.__dict__}"


class BrokenStore:
    def find_token(self, token_hash: bytes) -> TokenRecord | None:
        raise RuntimeError('connection to server at "db.internal" failed')

    def find_principal(self, org_id: str, principal_id: str) -> PrincipalRecord | None:
        raise AssertionError("not reached")


def test_a_failing_token_store_is_a_generic_500_and_a_security_log_entry(
    world: World, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.ERROR, logger="dure_mem.security")
    world.verifier.store = BrokenStore()
    response = TestClient(app_with_whoami(world)).get("/whoami", headers={"Authorization": "Bearer dure_x"})
    assert response.status_code == 500
    assert response.json() == {"error": "internal"}
    [record] = caplog.records
    assert record.exc_info is not None


def test_client_sent_team_and_role_are_ignored(world: World):
    token = world.issue()
    client = TestClient(app_with_whoami(world))
    response = client.get(
        "/whoami?team_id=team-b&role=admin",
        headers={"Authorization": f"Bearer {token}", "X-Team-Id": "team-b", "X-Role": "admin"},
    )
    assert response.status_code == 200
    assert response.json() == {"principal_id": "alice", "team_id": "team-a", "role": "reviewer"}


@pytest.mark.parametrize("path", ["/openapi.json", "/docs", "/redoc"])
def test_schema_pages_are_not_served(world: World, path: str):
    client = TestClient(create_app(world.verifier, DureMCPServer(MemoryAudit())))
    response = client.get(path, headers={"Authorization": f"Bearer {world.issue()}"})
    assert response.status_code == 404


@pytest.mark.parametrize("path", ["/healthz/", "/healthz/x", "/healthzz", "//healthz"])
def test_only_the_exact_public_path_skips_the_token(world: World, path: str):
    client = TestClient(create_app(world.verifier, DureMCPServer(MemoryAudit())))
    assert client.get(path).status_code == 401


def test_a_websocket_handshake_is_refused(world: World):
    client = TestClient(create_app(world.verifier, DureMCPServer(MemoryAudit())))
    with pytest.raises(WebSocketDisconnect) as e, client.websocket_connect(
        "/healthz", headers={"Authorization": f"Bearer {world.issue()}"}
    ):
        pass
    assert e.value.code == 1008


def test_caller_of_refuses_a_request_that_did_not_pass_the_middleware():
    request = Request({"type": "http", "method": "GET", "path": "/", "headers": [], "query_string": b""})
    with pytest.raises(TypeError):
        _ = caller_of(request)
