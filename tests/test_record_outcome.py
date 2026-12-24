"""The memory_record answer refuses key combinations its outcome does not allow, and the write-scope rules."""

import pytest

from dure_mem.app.candidates import CandidateView
from dure_mem.app.ingest_service import RecordOutcome
from dure_mem.domain.access import may_write, own_scope
from dure_mem.domain.models import HmacKey, ScopeRef, ScopeType
from dure_mem.domain.tokens import Role
from tests.store_db import caller, with_role

VIEW = CandidateView(1, "claim", "quote", (), "new", 0.5, None, None, None)


def test_queued_for_judging_may_carry_a_reason() -> None:
    assert RecordOutcome("queued_for_judging", 1, reason="llm_unavailable").reason == "llm_unavailable"


def test_queued_for_judging_refuses_a_judging_reason() -> None:
    with pytest.raises(ValueError, match="why judging waits"):
        _ = RecordOutcome("queued_for_judging", 1, reason="contradict")


@pytest.mark.parametrize("outcome", ["no_change", "dedup_attached"])
def test_an_outcome_without_a_reason_refuses_one(outcome: str) -> None:
    with pytest.raises(ValueError, match="carries no reason"):
        _ = RecordOutcome(outcome, 1, reason="below_threshold")  # pyright: ignore[reportArgumentType]


def test_no_change_may_list_drop_reasons() -> None:
    assert RecordOutcome("no_change", 1, reasons=("quote_not_found",)).reasons == ("quote_not_found",)


def test_queued_for_judging_lists_no_reasons() -> None:
    with pytest.raises(ValueError, match="lists no reasons"):
        _ = RecordOutcome("queued_for_judging", 1, reasons=("quote_not_found",))


def test_no_change_refuses_a_proposal() -> None:
    with pytest.raises(ValueError, match="carries no proposal"):
        _ = RecordOutcome("no_change", 1, change_set_id=3)


def test_needs_decision_needs_its_reason_among_its_reasons() -> None:
    with pytest.raises(ValueError, match="reasons also lists"):
        _ = RecordOutcome(
            "needs_decision",
            1,
            reason="contradict",
            reasons=("below_threshold",),
            change_set_id=3,
            diff_hash="sha256:x",
            effective_confidence=0.5,
            candidates=(VIEW,),
        )


# llm_unavailable queues a record; reconfirm_superseded belongs to a proposal that a retract or a delete creates.
@pytest.mark.parametrize("reason", ["llm_unavailable", "reconfirm_superseded"])
def test_needs_decision_refuses_a_reason_judging_does_not_give(reason: str) -> None:
    with pytest.raises(ValueError, match="why a person decides"):
        _ = RecordOutcome(
            "needs_decision",
            1,
            reason=reason,  # pyright: ignore[reportArgumentType]
            reasons=(reason,),
            change_set_id=3,
            diff_hash="sha256:x",
            effective_confidence=0.5,
            candidates=(VIEW,),
        )


@pytest.mark.parametrize(
    "reason",
    [
        "gate_failed",
        "core_requires_human",
        "contradict",
        "deleted_verdict",
        "value_change_gate",
        "auto_mode_off",
        "shared_scope",
        "below_threshold",
        "judge_inconsistent",
    ],
)
def test_needs_decision_takes_every_reason_judging_gives(reason: str) -> None:
    result = RecordOutcome(
        "needs_decision",
        1,
        reason=reason,  # pyright: ignore[reportArgumentType]
        reasons=(reason,),
        change_set_id=3,
        diff_hash="sha256:x",
        effective_confidence=0.5,
        candidates=(VIEW,),
    )

    assert result.reason == reason


def test_needs_decision_needs_candidates() -> None:
    with pytest.raises(ValueError, match="candidates"):
        _ = RecordOutcome(
            "needs_decision",
            1,
            reason="contradict",
            reasons=("contradict",),
            change_set_id=3,
            diff_hash="sha256:x",
            effective_confidence=0.5,
        )


def test_auto_approved_needs_its_release() -> None:
    with pytest.raises(ValueError, match="release_id"):
        _ = RecordOutcome("auto_approved", 1, effective_confidence=0.9, threshold_used=0.8)


def test_auto_approved_carries_no_candidates() -> None:
    with pytest.raises(ValueError, match="no candidates"):
        _ = RecordOutcome(
            "auto_approved", 1, release_id=5, effective_confidence=0.9, threshold_used=0.8, candidates=(VIEW,)
        )


def test_auto_approved_carries_no_proposal() -> None:
    with pytest.raises(ValueError, match="no proposal"):
        _ = RecordOutcome(
            "auto_approved", 1, release_id=5, effective_confidence=0.9, threshold_used=0.8, change_set_id=3
        )


@pytest.mark.parametrize(
    ("scope_type", "expected"),
    [
        ("personal", ScopeRef("acme-org", "personal", "bob")),
        ("team", ScopeRef("acme-org", "team", "team-a")),
        ("org", ScopeRef("acme-org", "org", "*")),
    ],
)
def test_a_write_goes_to_the_callers_own_scope(scope_type: str, expected: ScopeRef) -> None:
    assert own_scope(caller(principal="bob"), scope_type) == expected  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(("role", "allowed"), [("member", False), ("reviewer", False), ("admin", True)])
def test_only_an_admin_writes_org(role: Role, allowed: bool) -> None:
    assert may_write(with_role(caller(), role), "org") is allowed


@pytest.mark.parametrize("scope_type", ["personal", "team"])
@pytest.mark.parametrize("role", ["member", "reviewer", "admin"])
def test_every_role_writes_personal_and_team(role: Role, scope_type: ScopeType) -> None:
    assert may_write(with_role(caller(), role), scope_type) is True


def test_an_hmac_key_never_shows_its_secret() -> None:
    assert "kkkk" not in repr(HmacKey("k1", b"k" * 32))


@pytest.mark.parametrize(("key_id", "secret"), [("", b"k" * 32), ("k1", b"k" * 31)])
def test_an_hmac_key_refuses_a_blank_id_or_a_short_secret(key_id: str, secret: bytes) -> None:
    with pytest.raises(ValueError, match="HMAC key"):
        _ = HmacKey(key_id, secret)
