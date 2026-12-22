"""The visibility rule for scopes, and the scope a caller's write goes to. Standard library only.

The store applies the same rule in SQL, written separately on purpose, so that a contract test can compare
the store's results with this function for every caller and scope and a mistake in either one shows up as a
mismatch.
"""

from collections.abc import Mapping
from types import MappingProxyType

from dure_mem.domain.models import CallerPrincipal, ScopeRef, ScopeType
from dure_mem.domain.principals import ORG_WIDE_OWNER
from dure_mem.domain.tokens import Role, Scope


def can_see_scope(caller: CallerPrincipal, scope: ScopeRef, *, admin_review: bool = False) -> bool:
    """Whether rows in scope are visible to caller.

    A caller sees the org scope, their own team's scope and their own personal scope, all in their own org.
    Admin review lets an admin see every scope in their own org; it never crosses orgs, and for any other
    role it changes nothing. Only the bool True turns it on: any other value, such as a JSON "false" or 1
    passed through untyped, raises TypeError rather than being read by truthiness.
    """
    if not isinstance(admin_review, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(  # pyright: ignore[reportUnreachable]
            f"admin_review must be a bool, got {type(admin_review).__name__}"
        )
    if scope.org_id != caller.org_id:
        return False
    if admin_review is True and caller.role == "admin":
        return True
    match scope.scope_type:
        case "org":
            return True
        case "team":
            return scope.owner_id == caller.team_id
        case "personal":
            return scope.owner_id == caller.principal_id


# The token scope a write to each kind of scope needs.
WRITE_SCOPE: Mapping[ScopeType, Scope] = MappingProxyType(
    {"personal": "memory:write:personal", "team": "memory:write:team", "org": "memory:write:org"}
)


def own_scope(caller: CallerPrincipal, scope_type: ScopeType) -> ScopeRef:
    """The scope of this type that caller writes to: their own personal scope, their own team's, or their org's.

    A write tool takes only the scope type from its arguments and the owner from the caller, so no argument can
    name another principal's or another team's scope.
    """
    match scope_type:
        case "personal":
            return ScopeRef(caller.org_id, "personal", caller.principal_id)
        case "team":
            return ScopeRef(caller.org_id, "team", caller.team_id)
        case "org":
            return ScopeRef(caller.org_id, "org", ORG_WIDE_OWNER)


def role_may_write(role: Role, scope_type: ScopeType) -> bool:
    """Whether a principal with this role may write to their own scope of this type. Only an admin writes org."""
    return scope_type != "org" or role == "admin"
