"""Conditions as a row keeps them, read back as values."""

from dure_mem.domain.models import Condition
from dure_mem.errors import StoreError


def stored_conditions(stored: object, damaged: str) -> tuple[Condition, ...]:
    """The conditions a column or an item of a change set holds, as values: a JSON array of objects with a key, a
    value and a quote_text. Anything else is damaged data and raises StoreError with damaged as its text, since a
    reader shown part of the conditions would read something the row does not say."""
    if not isinstance(stored, list):
        raise StoreError(damaged)
    items: list[object] = stored  # pyright: ignore[reportUnknownVariableType]
    try:
        return tuple(Condition.from_json(item) for item in items)
    except ValueError:
        raise StoreError(damaged) from None
