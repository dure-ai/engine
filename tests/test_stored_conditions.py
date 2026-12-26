"""Stored conditions read back as values, and damaged ones refused with the reader's own words."""

import pytest

from dure_mem.domain.models import Condition
from dure_mem.errors import StoreError
from dure_mem.infra.postgres.stored_conditions import stored_conditions


def test_a_stored_list_is_read_as_conditions_in_its_order() -> None:
    stored = [
        {"key": "except", "value": "hotfix", "quote_text": "Hotfixes are the exception."},
        {"key": "env", "value": "prod", "quote_text": "in prod"},
    ]

    assert stored_conditions(stored, "damaged") == (
        Condition("except", "hotfix", "Hotfixes are the exception."),
        Condition("env", "prod", "in prod"),
    )


def test_an_empty_list_is_no_condition() -> None:
    assert stored_conditions([], "damaged") == ()


@pytest.mark.parametrize(
    "stored",
    [
        {"key": "except", "value": "hotfix", "quote_text": "q"},
        ["except"],
        [{"key": "except", "value": "hotfix"}],
        [{"key": "except", "value": 1, "quote_text": "q"}],
        [{"key": "env", "value": "prod", "quote_text": "q"}, None],
    ],
    ids=["not-a-list", "item-not-an-object", "a-key-missing", "a-value-not-text", "a-later-item-damaged"],
)
def test_conditions_stored_in_another_shape_are_refused_with_the_readers_words(stored: object) -> None:
    with pytest.raises(StoreError) as refused:
        _ = stored_conditions(stored, "the conditions of revision 7 are damaged")

    assert str(refused.value) == "the conditions of revision 7 are damaged"
