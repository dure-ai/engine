"""What a record's proposal says as a whole: the verdict it is reviewed under, its confidence and the order of the
reasons a person decides it for.

Expected values are written here, not taken from the code.
"""

from typing import get_args

import pytest

from dure_mem.domain.proposals import (
    REVIEW_ORDER,
    DecisionReason,
    PendingReason,
    Verdict,
    kept_confidence,
    ordered_reasons,
    primary_verdict,
    proposal_confidence,
)


@pytest.mark.parametrize(
    ("verdicts", "expected"),
    [
        (("new", "same", "update", "deleted", "contradict"), "contradict"),
        (("new", "same", "update", "deleted"), "deleted"),
        (("new", "same", "update"), "update"),
        (("new", "same"), "same"),
        (("new", "new"), "new"),
    ],
    ids=["contradict", "deleted", "update", "same", "new"],
)
def test_primary_verdict_is_the_one_a_reviewer_reads_first(verdicts: tuple[Verdict, ...], expected: Verdict) -> None:
    assert primary_verdict(verdicts) == expected


def test_primary_verdict_of_no_candidate_is_refused() -> None:
    with pytest.raises(ValueError, match="a proposal has at least one candidate"):
        _ = primary_verdict(())


def test_reasons_come_with_the_one_no_decision_can_get_past_first() -> None:
    given: tuple[PendingReason, ...] = (
        "below_threshold",
        "shared_scope",
        "auto_mode_off",
        "value_change_gate",
        "deleted_verdict",
        "contradict",
        "core_requires_human",
        "reconfirm_superseded",
        "judge_inconsistent",
        "gate_failed",
    )
    assert ordered_reasons(given) == (
        "gate_failed",
        "judge_inconsistent",
        "reconfirm_superseded",
        "core_requires_human",
        "contradict",
        "deleted_verdict",
        "value_change_gate",
        "auto_mode_off",
        "shared_scope",
        "below_threshold",
    )


def test_every_pending_reason_has_a_place_in_the_order() -> None:
    assert sorted(ordered_reasons(get_args(PendingReason))) == sorted(get_args(PendingReason))


def test_a_reason_given_twice_is_listed_once() -> None:
    assert ordered_reasons(("auto_mode_off", "gate_failed", "auto_mode_off")) == ("gate_failed", "auto_mode_off")


def test_no_reason_gives_no_reason() -> None:
    assert ordered_reasons(()) == ()


def test_a_word_that_is_no_reason_is_refused() -> None:
    with pytest.raises(ValueError, match=r"^'llm_unavailable': not a reason a proposal waits for$"):
        _ = ordered_reasons(("gate_failed", "llm_unavailable"))  # pyright: ignore[reportArgumentType]


def test_every_word_that_is_no_reason_is_named() -> None:
    with pytest.raises(ValueError, match=r"^'aaa', 'zzz': not a reason a proposal waits for$"):
        _ = ordered_reasons(("zzz", "gate_failed", "aaa"))  # pyright: ignore[reportArgumentType]


def test_a_recorded_texts_proposal_waits_for_every_reason_but_the_one_a_reconfirm_has() -> None:
    assert get_args(DecisionReason) == (
        "gate_failed",
        "judge_inconsistent",
        "core_requires_human",
        "contradict",
        "deleted_verdict",
        "value_change_gate",
        "auto_mode_off",
        "shared_scope",
        "below_threshold",
    )
    assert set(get_args(DecisionReason)) == set(get_args(PendingReason)) - {"reconfirm_superseded"}


@pytest.mark.parametrize(
    ("stated", "kept"),
    [(0.8996, 0.899), (0.8999, 0.899), (0.9, 0.9), (0.4, 0.4), (0.0004, 0.0), (0.0, 0.0), (1.0, 1.0)],
)
def test_a_confidence_is_kept_to_three_decimals_and_never_above_the_one_stated(stated: float, kept: float) -> None:
    assert kept_confidence(stated) == kept


def test_a_confidence_of_three_decimals_is_kept_as_it_is() -> None:
    assert [k for k in range(1001) if kept_confidence(k / 1000) != k / 1000] == []


def test_proposal_confidence_is_that_of_its_least_certain_candidate() -> None:
    assert proposal_confidence((0.95, 0.4, 0.8)) == 0.4


def test_proposal_confidence_is_never_above_its_least_certain_candidate() -> None:
    assert proposal_confidence((0.95, 0.8996)) == 0.899


def test_proposal_confidence_of_no_candidate_is_refused() -> None:
    with pytest.raises(ValueError, match="a proposal has at least one candidate"):
        _ = proposal_confidence(())


def test_proposals_are_reviewed_from_the_contradicting_to_the_new() -> None:
    assert REVIEW_ORDER == ("contradict", "deleted", "update", "same", "new")
