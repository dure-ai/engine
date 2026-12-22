"""The principals of an org as the operator commands write them: the rules for org, principal and team ids,
the set of principals a seed creates, and the refusals of the registry commands. No database here."""

import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from dure_mem.domain.tokens import ROLES, Role

# Audit columns name a person's principal id, or one of these actors for a decision no person made.
SEED_ACTOR = "seed"
ENGINE_ACTOR = "engine"
# The owner id of the org-wide scope.
ORG_WIDE_OWNER = "*"

# Characters that print as nothing but are letters, marks or symbols, so isprintable() passes them: the
# Default_Ignorable_Code_Point characters of Unicode 16.0.0 outside the format and unassigned categories (which
# isprintable() refuses), and two symbols drawn blank, U+2800 BRAILLE PATTERN BLANK and U+1D159 MUSICAL SYMBOL NULL
# NOTEHEAD. unicodedata does not give the property.
_PRINTS_AS_NOTHING = frozenset(
    chr(code_point)
    for first, last in (
        (0x034F, 0x034F),  # COMBINING GRAPHEME JOINER
        (0x115F, 0x1160),  # HANGUL CHOSEONG FILLER, HANGUL JUNGSEONG FILLER
        (0x17B4, 0x17B5),  # KHMER VOWEL INHERENT AQ, KHMER VOWEL INHERENT AA
        (0x180B, 0x180D),  # MONGOLIAN FREE VARIATION SELECTOR ONE to THREE
        (0x180F, 0x180F),  # MONGOLIAN FREE VARIATION SELECTOR FOUR
        (0x2800, 0x2800),  # BRAILLE PATTERN BLANK
        (0x3164, 0x3164),  # HANGUL FILLER
        (0xFE00, 0xFE0F),  # VARIATION SELECTOR-1 to 16
        (0xFFA0, 0xFFA0),  # HALFWIDTH HANGUL FILLER
        (0x1D159, 0x1D159),  # MUSICAL SYMBOL NULL NOTEHEAD
        (0xE0100, 0xE01EF),  # VARIATION SELECTOR-17 to 256
    )
    for code_point in range(first, last + 1)
)


@dataclass(frozen=True)
class NameRule:
    """What a stored id must look like: not blank, printable (no NUL, tab or newline, which would also break the
    tab-separated `dure token list`), no spaces around it, in NFC, no character that prints as nothing, not starting
    with a combining mark, none of the separator characters, and not one of the values reserved for this kind of id
    in any letter case. A reserved value, or one that differs from it only in case, would read as the org-wide scope
    or as a non-human actor in the audit trail. A composed and a decomposed spelling of one id print the same, and
    so do `ada` and `ada` followed by a Hangul filler or a variation selector, so stored both ways they would be two
    principals that the audit trail cannot tell apart. A combining mark at the start is drawn over whatever is
    printed before the id. An emoji written with a variation selector is refused with the rest."""

    kind: str
    reserved: frozenset[str] = frozenset()
    separators: str = ""
    # Whether to apply the rules only a new id must meet (NFC, nothing that prints as nothing, no combining mark at
    # the start). False for a name that is only looked up, so an id stored before those rules can still be named.
    new_id: bool = True

    def check(self, text: str) -> None:
        """Raise ValueError naming the first problem, if there is one."""
        if (problem := self.problem(text)) is not None:
            raise ValueError(problem)

    # One early return per rule, checked in order, so the message names the first rule broken.
    def problem(self, text: object) -> str | None:  # noqa: PLR0911
        """The first problem with text, or None. For a value object that reports all its fields' problems at
        once; text that is not a string at all is a problem too."""
        if not isinstance(text, str):
            return f"{self.kind} must be a string, got {type(text).__name__}"
        if not text.strip():
            return f"{self.kind} must not be blank"
        if not text.isprintable():
            return f"{self.kind} must be printable, got {text!r}"
        if text != text.strip():
            return f"{self.kind} must not have surrounding spaces, got {text!r}"
        if self.new_id and (problem := self._new_id_problem(text)) is not None:
            return problem
        for separator in self.separators:
            if separator in text:
                return f"{self.kind} must not contain {separator!r}, got {text!r}"
        if text.casefold() in {word.casefold() for word in self.reserved}:
            return f"{self.kind} {text!r} is reserved"
        return None

    def _new_id_problem(self, text: str) -> str | None:
        """The first problem among the rules that a name only looked up skips. Each message shows the code points
        with !a, since the text itself prints as another id would."""
        if not unicodedata.is_normalized("NFC", text):
            return f"{self.kind} must be in Unicode normalization form NFC, got {text!a}"
        if not _PRINTS_AS_NOTHING.isdisjoint(text):
            return f"{self.kind} must not contain a character that prints as nothing, got {text!a}"
        if unicodedata.category(text[0]).startswith("M"):
            return f"{self.kind} must not start with a combining mark, got {text!a}"
        return None


# Any usable name: the operator commands take it for a principal or token they only look up (adapters/cli.py).
# It skips the rules only a new id must meet, so an id stored before one of them can still be named.
NAME = NameRule("name", new_id=False)
# The one rule for an org id. The operator commands and the identity values of domain/models.py both check with
# it, so every org the operator creates is usable there. It reserves nothing and allows ':'.
ORG_ID = NameRule("org id")
# ':' separates the fields of `seed-org --member ID:TEAM:ROLE`. Refusing it in both ids means every principal
# `principal add` accepts can also be named in a seed.
MEMBER_SEPARATOR = ":"
PRINCIPAL_ID = NameRule(
    "principal id", frozenset({ORG_WIDE_OWNER, SEED_ACTOR, ENGINE_ACTOR}), separators=MEMBER_SEPARATOR
)
TEAM_ID = NameRule("team id", frozenset({ORG_WIDE_OWNER}), separators=MEMBER_SEPARATOR)


@dataclass(frozen=True)
class PrincipalRecord:
    """One principals row: the server's own record of a principal's team and role, and the one model of a
    principal for registering and for reading. It carries no org_id, because every read and write of a
    principal already names the org.

    It cannot be built with an unusable id or an unknown role, so nothing can register one, and a stored row
    that breaks these rules fails when it is read instead of passing as a valid principal."""

    principal_id: str
    team_id: str
    role: Role

    def __post_init__(self) -> None:
        PRINCIPAL_ID.check(self.principal_id)
        TEAM_ID.check(self.team_id)
        if self.role not in ROLES:
            raise ValueError(f"unknown role {self.role!r}")


class OperatorError(Exception):
    """A request the operator commands refuse. Nothing has been written when this is raised."""


class NotRegisteredError(OperatorError):
    def __init__(self, principal_id: str, org_id: str) -> None:
        super().__init__(f"principal {principal_id} is not registered in org {org_id}")


class AlreadyRegisteredError(OperatorError):
    def __init__(self, principal_ids: Sequence[str], org_id: str) -> None:
        super().__init__(f"already registered in org {org_id}: {', '.join(principal_ids)}")


class UnknownOrgError(OperatorError):
    def __init__(self, org_id: str) -> None:
        super().__init__(f"org {org_id} does not exist")


@dataclass(frozen=True)
class OrgSeed:
    """The principals seed-org creates: one first admin and the other members. The first admin's role is
    always admin, every id is usable (PrincipalRecord), and no principal id appears twice."""

    admin_id: str
    admin_team: str
    members: tuple[PrincipalRecord, ...] = ()

    def __post_init__(self) -> None:
        counts = Counter(principal.principal_id for principal in self.principals)
        repeated = sorted(principal_id for principal_id, count in counts.items() if count > 1)
        if repeated:
            raise OperatorError(f"principal ids listed twice: {', '.join(repeated)}")

    @property
    def principals(self) -> tuple[PrincipalRecord, ...]:
        return (PrincipalRecord(self.admin_id, self.admin_team, "admin"), *self.members)

    def matches(self, current: frozenset[PrincipalRecord]) -> bool:
        """A rerun is the same seed when the org's principals are exactly these. Which admin was named first is
        not stored, so it is not compared."""
        return current == frozenset(self.principals)
