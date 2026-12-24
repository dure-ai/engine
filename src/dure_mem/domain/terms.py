"""The text a revision is indexed by, the terms it is indexed by for keyword search, and its length in terms.

passage_text builds the one text that is both embedded and split into terms. The text that is embedded and the text
that is looked up at confirm must both come from passage_text, or the lookup would never find the cached vector.

index_terms splits a text into terms; a search query is split by it. passage_terms is what revision_terms stores for
a revision: index_terms and, in addition, the first syllable of each Hangul run that can start with a word. A stored
term and a query term for the same word meet because both come from index_terms. RevisionIndex.write_at_confirm takes
the passage text and computes passage_terms itself, so no caller can store other terms.

Text is taken in NFC and case-folded, then cut into runs of letters and digits. A run of Hangul syllables is cut
into overlapping two-syllable pieces, because Korean attaches particles and endings to the word: "검색을" and
"검색은" share the piece "검색", where the whole runs would share nothing. A single syllable stays as it is. Other
runs, such as Latin words and numbers, are kept whole.

A one-syllable word with a particle after it ("집에") has no piece of its own, so a passage also stores the first
syllable of such a run ("집"), and the query "집" finds it. The query does not get first syllables: "배포" would
otherwise also meet every passage with a word that starts with "배".

A run that mixes Hangul with other letters, such as "API를", is split where the script changes. Right after a Latin
word or a number, a lone syllable that is a particle ("를" in "API를") is not a term, and a run that starts with
one ("에서" in "API에서") gives no first syllable. Any other syllable there is a word and is kept: "A팀", "3월",
"API키를". After a number, "도" and "만" are units ("30도", "3만"), not particles; after a word that only ends in a
digit ("v2도", "IPv4만") they are particles.

passage_text writes a line break inside a claim or a value as a backslash and "n". passage_terms reads that escape as
the line break it stands for, so the "n" is no term and the next line does not start right after a Latin word.

Two kinds of one-syllable word are not found yet. One inside a compound written without a space ("팀" in "개발팀이")
is neither a first syllable nor a piece of its own. A query that carries its own particle shares no term with the
passage: "키는" against "키를" and "키". Splitting by rule cannot reach either without the noise that first syllables in
the query would bring ("배포" meeting "배열"); a Korean morphological analyzer is the way to cover them.

Standard library only.
"""

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from dure_mem.domain.text_norm import nfc

# Hangul syllables U+AC00 to U+D7A3; after NFC, conjoining jamo that form a syllable are one of these.
_HANGUL = "\uac00-\ud7a3"
_RUN = re.compile(rf"(?P<hangul>[{_HANGUL}]+)|[^\W_{_HANGUL}]+")

# One-syllable particles that are written right after a word without a space.
_PARTICLES = frozenset("은는이가을를에의와과도로만랑")
# Particles that mean a unit after a number: "30도" is thirty degrees, "3만" thirty thousand.
_UNITS_AFTER_NUMBER = frozenset("도만")
# The two escapes passage_text writes, read left to right so an escaped backslash before an "n" stays one escape.
_PASSAGE_ESCAPE = re.compile(r"\\[\\n]")


def passage_text(claim_text: str, conditions: Iterable[tuple[str, str]]) -> str:
    """The claim, then one line "key: value" for each condition, in the order given.

    The conditions are part of what a revision says, so two claims that differ only in a condition get different
    vectors and different terms. The order is the stored order: a different order is a different text. A backslash
    and a newline are escaped in every part, and ": " in a key, so no claim or condition can spell another one's line:
    the claim "a\\nk: v" with no condition and the claim "a" with the condition ("k", "v") give two texts.
    """
    return "\n".join([_escape(claim_text), *(_condition_line(key, value) for key, value in conditions)])


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n")


def _condition_line(key: str, value: str) -> str:
    # The first ": " that is not escaped ends the key, so one inside the key is escaped.
    return _escape(key).replace(": ", ":\\ ") + ": " + _escape(value)


@dataclass(frozen=True)
class _Run:
    """One run of text: its letters, whether they are Hangul, and whether it starts with a particle: a Hangul run that
    follows a Latin word or a number with nothing between them, and whose first syllable is a particle there."""

    text: str
    hangul: bool
    particle_first: bool


def _runs(text: str) -> list[_Run]:
    runs: list[_Run] = []
    previous_end = -1
    after_number = False
    # Two runs with nothing between them are of different scripts: one script's letters would have made one run.
    for match in _RUN.finditer(nfc(text).casefold()):
        run = match.group()
        hangul = match.lastgroup == "hangul"
        particles = _PARTICLES - _UNITS_AFTER_NUMBER if after_number else _PARTICLES
        attached = match.start() == previous_end
        runs.append(_Run(run, hangul, hangul and attached and run[0] in particles))
        previous_end = match.end()
        after_number = run.isdigit()
    return runs


def _pieces(run: _Run) -> list[str]:
    if not run.hangul:
        return [run.text]
    if len(run.text) == 1:
        return [] if run.particle_first else [run.text]
    return [run.text[i : i + 2] for i in range(len(run.text) - 1)]


def index_terms(text: str) -> Counter[str]:
    """Each term of text with the number of times it occurs. Empty when text has no letter or digit."""
    return Counter(piece for run in _runs(text) for piece in _pieces(run))


def passage_terms(text: str) -> Counter[str]:
    """The terms revision_terms stores for a passage: index_terms and the first syllable of each Hangul run of two or
    more syllables that a particle does not start.

    text is passage_text's output, so its escapes are read as the line break and the backslash they stand for, which
    separate terms as a space does. Read as written, the "n" of an escaped line break would be a term, and the
    Hangul run after it would count as attached to a Latin word."""
    runs = _runs(_PASSAGE_ESCAPE.sub(" ", text))
    firsts = (run.text[0] for run in runs if run.hangul and len(run.text) > 1 and not run.particle_first)
    return Counter(piece for run in runs for piece in _pieces(run)) + Counter(firsts)


def doc_len(terms: Mapping[str, int]) -> int:
    """The passage length that BM25 normalizes by: the number of term occurrences."""
    return sum(terms.values())
