"""can_see_scope, the visibility rule that the store's results are checked against, and Admission, what one
transaction may see."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

import pytest

from dure_mem.domain.access import Admission, can_see_scope
from dure_mem.domain.models import CallerPrincipal, InternalCapability, ScopeRef
from dure_mem.domain.tokens import Role

# Admission called the way untyped input reaches it, so a test can pass a value of the wrong type.
untyped_admission = cast(Callable[..., Admission], Admission)


def _caller(role: Role, principal_id: str = "p1") -> CallerPrincipal:
    return CallerPrincipal(
        org_id="o1",
        principal_id=principal_id,
        team_id="t1",
        role=role,
        token_kind="human",
        scopes=frozenset({"memory:read"}),
    )


CASES = [
    ("own-personal", "member", ScopeRef("o1", "personal", "p1"), False, True),
    ("another-personal", "member", ScopeRef("o1", "personal", "p2"), False, False),
    ("own-team", "member", ScopeRef("o1", "team", "t1"), False, True),
    ("other-team", "member", ScopeRef("o1", "team", "t2"), False, False),
    ("own-org", "member", ScopeRef("o1", "org", "*"), False, True),
    ("another-org", "member", ScopeRef("o2", "org", "*"), False, False),
    ("same-team-id-in-another-org", "member", ScopeRef("o2", "team", "t1"), False, False),
    ("same-principal-id-in-another-org", "member", ScopeRef("o2", "personal", "p1"), False, False),
    ("admin-without-review-another-personal", "admin", ScopeRef("o1", "personal", "p2"), False, False),
    ("admin-without-review-other-team", "admin", ScopeRef("o1", "team", "t2"), False, False),
    ("admin-review-another-personal", "admin", ScopeRef("o1", "personal", "p2"), True, True),
    ("admin-review-other-team", "admin", ScopeRef("o1", "team", "t2"), True, True),
    ("admin-review-another-org", "admin", ScopeRef("o2", "team", "t1"), True, False),
    ("admin-review-by-member", "member", ScopeRef("o1", "personal", "p2"), True, False),
    ("admin-review-by-reviewer", "reviewer", ScopeRef("o1", "team", "t2"), True, False),
    ("admin-review-by-member-keeps-own-personal", "member", ScopeRef("o1", "personal", "p1"), True, True),
    ("admin-review-by-reviewer-keeps-own-team", "reviewer", ScopeRef("o1", "team", "t1"), True, True),
]


@pytest.mark.parametrize(
    ("role", "scope", "admin_review", "expected"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_can_see_scope(role: Role, scope: ScopeRef, admin_review: bool, expected: bool) -> None:
    assert can_see_scope(_caller(role), scope, admin_review=admin_review) is expected


def test_a_team_scope_is_matched_by_team_id_not_principal_id() -> None:
    # A principal whose id happens to equal another team's id does not see that team.
    caller = _caller("member", principal_id="t2")

    assert can_see_scope(caller, ScopeRef("o1", "team", "t2")) is False


def test_a_personal_scope_is_matched_by_principal_id_not_team_id() -> None:
    assert can_see_scope(_caller("member"), ScopeRef("o1", "personal", "t1")) is False


@pytest.mark.parametrize(
    "admin_review",
    ["false", "no", "true", 1, 0, None],
    ids=["false-text", "no-text", "true-text", "one", "zero", "none"],
)
def test_admission_refuses_an_admin_review_that_is_not_a_bool(admin_review: object) -> None:
    # A JSON tool argument passed straight through must not turn admin review on by being truthy.
    with pytest.raises(ValueError, match=r"^invalid admission: admin_review must be a bool, got [a-zA-Z]+$"):
        untyped_admission(_caller("admin"), admin_review=admin_review)


@pytest.mark.parametrize("role", ["member", "reviewer"])
def test_admission_refuses_admin_review_for_a_role_that_is_not_admin(role: Role) -> None:
    with pytest.raises(ValueError, match=r"^invalid admission: admin review needs the admin role$"):
        Admission(_caller(role), admin_review=True)


@pytest.mark.parametrize(
    "caller",
    [None, SimpleNamespace(org_id="o1", principal_id="p1", team_id="t1", role="admin")],
    ids=["none", "look-alike"],
)
def test_admission_refuses_a_caller_that_is_not_a_caller_principal(caller: object) -> None:
    with pytest.raises(ValueError, match=r"^invalid admission: the caller must be an authenticated CallerPrincipal$"):
        untyped_admission(caller)


def test_admission_refuses_a_capability_for_another_org() -> None:
    capability = InternalCapability("auto_confirm", "o2", "test")

    with pytest.raises(ValueError, match=r"^invalid admission: the internal capability is for another org$"):
        Admission(_caller("member"), internal_capability=capability)


@pytest.mark.parametrize(
    "capability",
    [SimpleNamespace(kind="auto_confirm", org_id="o1", reason="test"), "auto_confirm"],
    ids=["look-alike", "string"],
)
def test_admission_refuses_a_capability_that_is_not_one(capability: object) -> None:
    refused = r"^invalid admission: the internal capability must be an InternalCapability$"
    with pytest.raises(ValueError, match=refused):
        untyped_admission(_caller("member"), internal_capability=capability)


def test_admission_reports_type_problems_together() -> None:
    with pytest.raises(ValueError) as refused:
        untyped_admission(_caller("member"), admin_review=1, internal_capability="auto_confirm")

    assert str(refused.value) == (
        "invalid admission: admin_review must be a bool, got int;"
        " the internal capability must be an InternalCapability"
    )


def test_admission_reports_rule_problems_together() -> None:
    capability = InternalCapability("auto_confirm", "o2", "test")

    with pytest.raises(ValueError) as refused:
        Admission(_caller("member"), admin_review=True, internal_capability=capability)

    assert str(refused.value) == (
        "invalid admission: admin review needs the admin role; the internal capability is for another org"
    )


def test_admission_accepts_a_capability_for_the_callers_org() -> None:
    capability = InternalCapability("auto_confirm", "o1", "test")

    assert Admission(_caller("member"), internal_capability=capability).internal_capability == capability


def test_admission_with_review_sees_every_scope_of_the_callers_org() -> None:
    assert Admission(_caller("admin"), admin_review=True).sees(ScopeRef("o1", "personal", "p2")) is True


def test_admission_with_review_does_not_see_another_org() -> None:
    assert Admission(_caller("admin"), admin_review=True).sees(ScopeRef("o2", "org", "*")) is False


def test_admission_without_review_sees_only_the_callers_scopes() -> None:
    assert Admission(_caller("admin")).sees(ScopeRef("o1", "personal", "p2")) is False


def test_admission_without_review_is_never_widened_by_review() -> None:
    admission = Admission(_caller("admin"), admin_review=True)

    assert admission.sees_without_review(ScopeRef("o1", "personal", "p2")) is False


def test_admission_without_review_sees_the_callers_own_scope() -> None:
    admission = Admission(_caller("admin"), admin_review=True)

    assert admission.sees_without_review(ScopeRef("o1", "personal", "p1")) is True
