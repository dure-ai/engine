"""The principals of an org as the operator commands write them: the rules for org, principal and team ids,
the set of principals a seed creates, and the refusals of the registry commands. No database here."""

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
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
# The Hangul compatibility jamo, without U+3164 HANGUL FILLER, which prints as nothing. NFKC would replace each with
# a conjoining jamo, which no keyboard types.
_COMPATIBILITY_JAMO = re.compile("[\u3131-\u3163\u3165-\u318e]")
# The conjoining jamo. NFC leaves them only where they form no modern syllable, and a lone one prints like the
# compatibility jamo the rule keeps: U+1100 like U+3131.
_CONJOINING_JAMO = re.compile("[\u1100-\u11ff\ua960-\ua97f\ud7b0-\ud7ff]")


@dataclass(frozen=True)
class _IdRule:
    """A rule only a new id must meet: whether text holds to it, and the refusal when it does not, a str.format
    template of kind and text. Where the text could print as another id would, the template shows its code points
    with !a."""

    holds: Callable[[str], bool]
    message: str


def _nfkc_between_compatibility_jamo(text: str) -> bool:
    # Each run between compatibility jamo on its own: NFKC of the whole text would also join them into a syllable
    # (ㄱㅏ into 가).
    return all(unicodedata.is_normalized("NFKC", run) for run in _COMPATIBILITY_JAMO.split(text))


# In the order they are checked, so the refusal names the first rule broken. NameRule says why each is there.
_NEW_ID_RULES = (
    _IdRule(
        lambda text: unicodedata.is_normalized("NFC", text),
        "{kind} must be in Unicode normalization form NFC, got {text!a}",
    ),
    _IdRule(_PRINTS_AS_NOTHING.isdisjoint, "{kind} must not contain a character that prints as nothing, got {text!a}"),
    _IdRule(
        lambda text: not unicodedata.category(text[0]).startswith("M"),
        "{kind} must not start with a combining mark, got {text!a}",
    ),
    _IdRule(lambda text: text == text.lower(), "{kind} must be lowercase, got {text!r}"),
    _IdRule(_nfkc_between_compatibility_jamo, "{kind} must be in Unicode normalization form NFKC, got {text!a}"),
    _IdRule(
        lambda text: _CONJOINING_JAMO.search(text) is None,
        "{kind} must not contain a conjoining Hangul jamo, got {text!a}",
    ),
)


@dataclass(frozen=True)
class NameRule:
    """What a stored id must look like:

    - not blank, printable (no NUL, tab or newline, which would also break the tab-separated `dure token list`),
      and without spaces around it;
    - none of the separator characters, and not one of the values reserved for this kind of id in any letter case,
      which would read as the org-wide scope or as a non-human actor in the audit trail;
    - in NFC, with no character that prints as nothing and no combining mark at the start;
    - lowercase, in NFKC except for the Hangul compatibility jamo, and with no conjoining Hangul jamo.

    Two ids that print the same would be two principals that the audit trail cannot tell apart: a composed and a
    decomposed spelling, or `ada` and `ada` followed by a Hangul filler or a variation selector. A combining mark at
    the start is drawn over whatever is printed before the id. An emoji written with a variation selector is
    refused with the rest.

    The last line refuses what a keyboard types by slip: the Shift key (`Ada` next to `ada`), or an input method
    left in full-width mode (`ada` with U+FF41 FULLWIDTH LATIN SMALL LETTER A). A Korean keyboard types a lone
    consonant or vowel as a compatibility jamo (`ㄱ`), so those stay, and the conjoining jamo that would print like
    them are refused. A letter of another script that looks like a Latin one (`ada` with U+0430 CYRILLIC SMALL
    LETTER A) is allowed: typing it takes another keyboard layout, and only the operator creates ids. Refusing it
    would take the Unicode confusables data, which is worth it only if a caller can ever create an id."""

    kind: str
    reserved: frozenset[str] = frozenset()
    separators: str = ""
    # Whether to apply the last two lines of rules, which only a new id must meet. False for a name that is only
    # looked up, so an id stored before one of them can still be named.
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
        for separator in self.separators:
            if separator in text:
                return f"{self.kind} must not contain {separator!r}, got {text!r}"
        # Before the lowercase rule: told to write `SEED` in lowercase, the operator would only be refused again.
        if text.casefold() in {word.casefold() for word in self.reserved}:
            return f"{self.kind} {text!r} is reserved"
        if self.new_id and (problem := self._new_id_problem(text)) is not None:
            return problem
        return None

    def _new_id_problem(self, text: str) -> str | None:
        """The refusal of the first rule in _NEW_ID_RULES that text breaks, or None."""
        for rule in _NEW_ID_RULES:
            if not rule.holds(text):
                return rule.message.format(kind=self.kind, text=text)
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
