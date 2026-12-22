"""The visibility rule for scopes, what one transaction may see, and the scope a caller's write goes to. Standard
library only.

The store applies the same rule in SQL, written separately on purpose, so that a contract test can compare
the store's results with this function for every caller and scope and a mistake in either one shows up as a
mismatch.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from dure_mem.domain.models import CallerPrincipal, InternalCapability, ScopeRef, ScopeType
from dure_mem.domain.principals import ORG_WIDE_OWNER
from dure_mem.domain.tokens import Role, Scope


def can_see_scope(caller: CallerPrincipal, scope: ScopeRef, *, admin_review: bool = False) -> bool:
    """Whether rows in scope are visible to caller.

    A caller sees the org scope, their own team's scope and their own personal scope, all in their own org.
    Admin review lets an admin see every scope in their own org; it never crosses orgs, and for any other
    role it changes nothing. Only the bool True turns it on; Admission refuses any other value before a
    transaction starts.
    """
    if scope.org_id != caller.org_id:
        return False
    if admin_review is True and caller.is_admin:
        return True
    match scope.scope_type:
        case "org":
            return True
        case "team":
            return scope.owner_id == caller.team_id
        case "personal":
            return scope.owner_id == caller.principal_id


@dataclass(frozen=True)
class Admission:
    """What one transaction may see: the authenticated caller, whether the entry granted admin review, and the
    capability of an engine-internal job. Construction checks the three together and reports every problem at
    once, so a transaction never starts with a review a caller may not have or a capability for another org.

    Tool input reaches this value untyped, so each field's type is checked here and not left to the type checker:
    a JSON "false" or 1 must not turn admin review on by being truthy.
    """

    caller: CallerPrincipal
    admin_review: bool = False
    internal_capability: InternalCapability | None = None

    def __post_init__(self) -> None:
        if problems := self._problems(self.caller, self.admin_review, self.internal_capability):
            raise ValueError("invalid admission: " + "; ".join(problems))

    @staticmethod
    def _problems(caller: object, review: object, capability: object) -> list[str]:
        # Taken as objects: the declared types are what this checks, not what it may assume.
        problems: list[str] = []
        principal = caller if isinstance(caller, CallerPrincipal) else None
        if principal is None:
            problems.append("the caller must be an authenticated CallerPrincipal")
        if not isinstance(review, bool):
            problems.append(f"admin_review must be a bool, got {type(review).__name__}")
        elif review and principal is not None and not principal.is_admin:
            problems.append("admin review needs the admin role")
        if capability is not None and not isinstance(capability, InternalCapability):
            problems.append("the internal capability must be an InternalCapability")
        elif (
            isinstance(capability, InternalCapability)
            and principal is not None
            and capability.org_id != principal.org_id
        ):
            problems.append("the internal capability is for another org")
        return problems

    def sees(self, scope: ScopeRef) -> bool:
        """Whether rows in scope are visible in this transaction; admin review widens it to the caller's whole org."""
        return can_see_scope(self.caller, scope, admin_review=self.admin_review)

    def sees_without_review(self, scope: ScopeRef) -> bool:
        """Whether scope is one of the caller's own scopes, as sees answers without admin review. The store uses it
        for what review must not open: the records a request stores and the suppressions it checks them against."""
        return can_see_scope(self.caller, scope)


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
