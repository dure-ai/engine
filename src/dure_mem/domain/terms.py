"""The text a revision is indexed by, the terms it is indexed by for keyword search, and its length in terms.

passage_text builds the one text that is both embedded and split into terms. The text that is embedded and the text
that is looked up at confirm must both come from passage_text, or the lookup would never find the cached vector.

revision_terms stores what index_terms gives for a revision, and a search query must be split by the same function,
or a stored term and a query term for the same word would never meet.

Text is taken in NFC and case-folded, then cut into runs of letters and digits. A run of Hangul syllables is cut
into overlapping two-syllable pieces, because Korean attaches particles and endings to the word: "검색을" and
"검색은" share the piece "검색", where the whole runs would share nothing. A single syllable stays as it is. Other
runs, such as Latin words and numbers, are kept whole. A run that mixes Hangul with other letters, such as "API를",
is split where the script changes.

Standard library only.
"""

import re
from collections import Counter
from collections.abc import Iterable, Mapping

from dure_mem.domain.text_norm import nfc

# Hangul syllables U+AC00 to U+D7A3; after NFC, conjoining jamo that form a syllable are one of these.
_HANGUL = "\uac00-\ud7a3"
_RUN = re.compile(rf"[{_HANGUL}]+|[^\W_{_HANGUL}]+")
_HANGUL_RUN = re.compile(rf"[{_HANGUL}]+")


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


def _pieces(run: str) -> list[str]:
    if len(run) == 1 or _HANGUL_RUN.fullmatch(run) is None:
        return [run]
    return [run[i : i + 2] for i in range(len(run) - 1)]


def index_terms(text: str) -> Counter[str]:
    """Each term of text with the number of times it occurs. Empty when text has no letter or digit."""
    return Counter(piece for run in _RUN.findall(nfc(text).casefold()) for piece in _pieces(run))


def doc_len(terms: Mapping[str, int]) -> int:
    """The passage length that BM25 normalizes by: the number of term occurrences."""
    return sum(terms.values())
