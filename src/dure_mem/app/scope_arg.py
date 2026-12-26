"""The scope argument of a tool, checked once for every use case that takes one."""

from typing import TypeIs, get_args

from dure_mem.domain.models import ScopeType
from dure_mem.errors import DureError


def scope_type_arg(value: str) -> ScopeType:
    """value as a kind of scope. Raises DureError INVALID_ARGUMENT, naming the scope field, for any other word."""
    if not _is_scope_type(value):
        raise DureError("INVALID_ARGUMENT", f"scope must be one of {get_args(ScopeType)}", field="scope")
    return value


def _is_scope_type(value: str) -> TypeIs[ScopeType]:
    return value in get_args(ScopeType)
