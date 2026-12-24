"""Identity and scope values, and the parts of knowledge every layer passes around. Standard library only.

Each value checks its fields at construction and reports every problem at once, so ordinary code cannot
build an invalid principal, scope or capability. Ids follow the NameRules of domain/principals.py, the same
rules the operator commands apply, and other fields must be one of their Literal's values.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, Self, get_args

from dure_mem.domain.principals import ORG_ID, ORG_WIDE_OWNER, PRINCIPAL_ID, TEAM_ID, NameRule
from dure_mem.domain.tokens import ALL_SCOPES, ROLES, TOKEN_KINDS, Role, Scope, TokenKind

ScopeType = Literal["personal", "team", "org"]

InternalCapabilityKind = Literal[
    "migration",  # applying sql/ with the migration role
    "seed",  # the operator commands: dure seed-org, dure token, dure principal
    "delete_sql",  # targeted delete, only inside a unit of work whose access check has passed
    "judging_retry",  # retrying records whose judgement is pending
    "bench_in_process",  # the harness bench entry point, for the dedicated bench org only
    "auto_confirm",  # automatic confirmation by the ingest service
    "dedup_attach",  # attaching an exact-match source as evidence, by the ingest service
    "canon_sync",  # periodic reconciliation with the canon documents
]

# The owner of a team scope is a team id and the owner of a personal scope a principal id. The org scope's owner
# is always ORG_WIDE_OWNER, which both rules reserve, so no team or principal can own it.
_OWNER_RULES: Mapping[ScopeType, NameRule] = MappingProxyType({"team": TEAM_ID, "personal": PRINCIPAL_ID})


def _id_problems(*checks: tuple[NameRule, object]) -> list[str]:
    return [problem for rule, value in checks if (problem := rule.problem(value)) is not None]


def _literal_problems(*checks: tuple[str, object, tuple[object, ...]]) -> list[str]:
    """One problem for each (field name, value, the values its Literal allows) whose value is not allowed."""
    return [f"{name} {value!r} is not one of {allowed}" for name, value, allowed in checks if value not in allowed]


def _raise_if_any(what: str, problems: list[str]) -> None:
    if problems:
        raise ValueError(f"invalid {what}: " + "; ".join(problems))


@dataclass(frozen=True)
class ScopeRef:
    org_id: str
    scope_type: ScopeType
    owner_id: str  # org: ORG_WIDE_OWNER, team: team_id, personal: principal_id

    def __post_init__(self) -> None:
        problems = _id_problems((ORG_ID, self.org_id))
        type_problems = _literal_problems(("scope_type", self.scope_type, get_args(ScopeType)))
        # The owner's rule depends on the scope type, so the owner is checked only under a known one.
        if type_problems:
            problems += type_problems
        elif self.scope_type == "org":
            if self.owner_id != ORG_WIDE_OWNER:
                problems.append(f"owner_id of an org scope must be {ORG_WIDE_OWNER!r}, got {self.owner_id!r}")
        else:
            problems += _id_problems((_OWNER_RULES[self.scope_type], self.owner_id))
        _raise_if_any("scope", problems)


@dataclass(frozen=True)
class CallerPrincipal:
    """The authenticated caller, built only by token verification (adapters/mcp/auth.py), never from tool
    input. tests/sql_check.py reports a construction outside the modules that tests/sql_registry.py allows. It
    checks its fields at construction and reports every problem at once.

    org_id and principal_id come from the token row; team_id and role from the server's principals registry.
    The storage layer reads org_id, team_id, principal_id and role. scopes is read by the tool entry check,
    which needs one of a tool's scopes, and by a write tool once its target is resolved, to check the exact
    write scope.
    """

    org_id: str
    principal_id: str
    team_id: str
    role: Role
    token_kind: TokenKind
    scopes: frozenset[Scope]  # api_tokens.scopes

    def __post_init__(self) -> None:
        problems = _id_problems((ORG_ID, self.org_id), (PRINCIPAL_ID, self.principal_id), (TEAM_ID, self.team_id))
        problems += _literal_problems(("role", self.role, ROLES), ("token_kind", self.token_kind, TOKEN_KINDS))
        # A frozen dataclass holding a set or a list would still be mutable through that field. Every name must be
        # a known scope, as the field's type says, so a blank or misspelt scope is refused too.
        frozen = isinstance(self.scopes, frozenset)  # pyright: ignore[reportUnnecessaryIsInstance]
        if not (frozen and self.scopes <= ALL_SCOPES):
            problems.append("scopes must be a frozenset of known scopes")
        _raise_if_any("caller principal", problems)

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


@dataclass(frozen=True)
class InternalCapability:
    """Permission for an engine-internal job to act without a person's request, such as automatic
    confirmation. Only engine code builds it, never MCP or HTTP input. tests/sql_check.py reports a
    construction outside the modules that tests/sql_registry.py allows. reason is a short code for audit and
    logs."""

    kind: InternalCapabilityKind
    org_id: str
    reason: str

    def __post_init__(self) -> None:
        problems = _literal_problems(("kind", self.kind, get_args(InternalCapabilityKind)))
        problems += _id_problems((ORG_ID, self.org_id))
        reason = self.reason
        if not isinstance(reason, str) or reason.strip() == "":  # pyright: ignore[reportUnnecessaryIsInstance]
            problems.append("reason is blank")
        _raise_if_any("internal capability", problems)


@dataclass(frozen=True)
class KnowledgeRevision:
    """An active knowledge revision as a caller reads it."""

    revision_id: int
    knowledge_id: int
    scope: ScopeRef
    claim_text: str
    quote_text: str


@dataclass(frozen=True)
class Condition:
    """One condition or exception of a claim. Strict JSON schemas allow no free-key objects, so in JSON it is an
    array item {key, value, quote_text}: in the model's answer, in knowledge_revisions.conditions and in a tool's
    answer alike."""

    key: str
    value: str
    quote_text: str  # copied from the same text as its claim's quote_text

    def to_json(self) -> dict[str, str]:
        return {"key": self.key, "value": self.value, "quote_text": self.quote_text}

    @classmethod
    def from_json(cls, item: object) -> Self:
        """Raises ValueError when item is not an object with string key, value and quote_text."""
        match item:
            case {"key": str(key), "value": str(value), "quote_text": str(quote)}:
                return cls(key, value, quote)
            case _:
                raise ValueError("a condition is not an object with string key, value and quote_text")


# The shortest key the engine accepts: HMAC-SHA256 gains nothing from a longer one, and a shorter one is weaker.
MIN_HMAC_KEY_BYTES = 32


@dataclass(frozen=True)
class HmacKey:
    """The key the engine hashes content and quotes with, and the id stored next to each digest so that a key can
    be replaced while digests made under the old one are still told apart. The secret never appears in repr."""

    key_id: str
    secret: bytes = field(repr=False)

    def __post_init__(self) -> None:
        problems: list[str] = []
        key_id = self.key_id
        if not isinstance(key_id, str) or key_id.strip() == "":  # pyright: ignore[reportUnnecessaryIsInstance]
            problems.append("key_id is blank")
        secret = self.secret
        if not isinstance(secret, bytes) or len(secret) < MIN_HMAC_KEY_BYTES:  # pyright: ignore[reportUnnecessaryIsInstance]
            problems.append(f"secret must be at least {MIN_HMAC_KEY_BYTES} bytes")
        _raise_if_any("HMAC key", problems)
