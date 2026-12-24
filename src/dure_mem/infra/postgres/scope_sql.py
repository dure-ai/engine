"""The SQL forms of the visibility rule and of "live at the pinned release", shared by every repository that reads
knowledge, so a search and a read by id cannot filter differently, and the check of a scope a method is given."""

from psycopg import sql

from dure_mem.domain.access import Admission
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import StoreAccessError

# The SQL form of domain.access.can_see_scope. It is written apart from that function on purpose:
# tests/test_access_contract.py compares the two for every caller and scope.
_CALLER_SCOPES = sql.SQL(
    """org_id = %(scope_org)s AND (
         (scope_type = 'org' AND owner_id = '*')
      OR (scope_type = 'team' AND owner_id = %(scope_team)s)
      OR (scope_type = 'personal' AND owner_id = %(scope_principal)s))"""
)
# Admin review opens every scope of the caller's own org, never another org.
_WHOLE_ORG = sql.SQL("org_id = %(scope_org)s")

# Active and live at the pinned release: added at or before it, and not closed at or before it. Release ids of one
# org grow with its release sequence, because publish_release adds them one at a time under the pointer's row lock.
LIVE_AT = sql.SQL(
    """status = 'active' AND from_release_id <= %(release_id)s
       AND (to_release_id IS NULL OR to_release_id > %(release_id)s)"""
)


def scope_filter(admission: Admission) -> tuple[sql.SQL, dict[str, str]]:
    """The SQL form of admission.sees: the caller's scopes, or the whole org under admin review."""
    return (_WHOLE_ORG if admission.admin_review else _CALLER_SCOPES), _caller_params(admission)


def own_scope_filter(admission: Admission) -> tuple[sql.SQL, dict[str, str]]:
    """The SQL form of admission.sees_without_review: the caller's own scopes, whatever admin review allows."""
    return _CALLER_SCOPES, _caller_params(admission)


def _caller_params(admission: Admission) -> dict[str, str]:
    caller = admission.caller
    return {"scope_org": caller.org_id, "scope_team": caller.team_id, "scope_principal": caller.principal_id}


def check_visible(admission: Admission, scope: ScopeRef) -> None:
    """Refuse a scope the transaction may not see; admin review widens it to the caller's org."""
    if not admission.sees(scope):
        raise StoreAccessError("the caller may not see this scope")


# One scope exactly, with the parameters of scope_params.
SAME_SCOPE = sql.SQL("org_id = %(org)s AND scope_type = %(scope_type)s AND owner_id = %(owner)s")


def scope_params(scope: ScopeRef) -> dict[str, object]:
    return {"org": scope.org_id, "scope_type": scope.scope_type, "owner": scope.owner_id}
