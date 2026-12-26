"""Gates that decide without an LLM. A candidate either quotes the recorded text character for character or it does not,
and a claim that changes a revision either keeps the values the revision states or it does not.

Standard library only.
"""

import re
from collections import Counter
from collections.abc import Iterable

from dure_mem.domain.text_norm import BlankQuoteError, fold_whitespace, nfc, quote_norm


def quote_span(text: str, quote: str) -> tuple[int, int] | None:
    """[start, end) of the first place quote appears in text, or None when it does not appear.

    Both sides are compared in NFC and the offsets index nfc(text). Nothing else is normalized: a quote that
    differs in spacing or case is not a quote.
    """
    wanted = nfc(quote)
    # Finding an empty or blank quote proves nothing. Blank means what it means for the normalized form of a
    # quote, so every quote found here has such a form.
    if not fold_whitespace(wanted):
        return None
    start = nfc(text).find(wanted)
    return None if start < 0 else (start, start + len(wanted))


def conditions_quoted(text: str, condition_quotes: Iterable[str]) -> bool:
    """Whether every condition's quote is in text.

    A claim whose own quote is found but whose condition is not goes to a person, since the condition may be invented.
    """
    if isinstance(condition_quotes, str):
        # A str is an iterable of its characters, and single characters are nearly always somewhere in the text.
        raise TypeError("condition_quotes must be a collection of quotes, not one string")
    return all(quote_span(text, quote) is not None for quote in condition_quotes)


def same_quote(quote: str, other: str) -> bool:
    """Whether two quotes are one quote in the form quotes are compared in (text_norm.quote_norm): NFC, with every
    run of whitespace as one space. A blank quote is the same as nothing, not even as another blank one.

    With same_condition_quotes for the conditions, this rule lets a claim that a judge calls the same as a revision
    skip a person's review, so no answer of the judge can widen either.
    """
    compared = _compared(quote)
    return compared is not None and compared == _compared(other)


def same_condition_quotes(quotes: Iterable[str], others: Iterable[str]) -> bool:
    """Whether two claims state their conditions in the same words: each condition quote of one is a quote of the
    other (same_quote), as many times, in any order. Two claims without conditions do. A blank quote is the same as
    nothing, as for same_quote.

    A claim that only repeats a revision neither adds a condition to it nor drops one, so same_quote of the claims'
    own quotes is not enough to skip a person's review: this has to hold too.
    """
    if isinstance(quotes, str) or isinstance(others, str):
        # A str is an iterable of its characters, and two texts of the same letters would state the same conditions.
        raise TypeError("the condition quotes must be a collection of quotes, not one string")
    compared = Counter(_compared(quote) for quote in quotes)
    return None not in compared and compared == Counter(_compared(quote) for quote in others)


def _compared(quote: str) -> str | None:
    """quote in the form quotes are compared in, or None for a blank one, which has no such form."""
    try:
        return quote_norm(quote)
    except BlankQuoteError:
        return None


# What the value-preservation gate counts, in text that is in NFC and case-folded. Each kind is found by its
# characters, not by its meaning, so it finds too much: the "안" of "안내" counts as a negation. Occurrences are counted
# and not only noted, so a value that one side states once more than the other is a change.
_SPELLED_MARKS: tuple[re.Pattern[str], ...] = (
    # Numbers. What is written between the digits (a point, a comma, a colon, a slash, a hyphen) stays in the number,
    # and so does a minus sign before it: 1.5 is not 5.1, 2027-03-04 is not 2027-04-03, and -5 is not 5. A hyphen
    # right after a letter or a digit joins two words and is no sign.
    re.compile(r"(?:(?<!\w)[-\u2212])?\d+(?:[.,:/-]\d+)*"),
    # Dates: weekdays and relative days, weeks, weekends and months. Dates written in digits are numbers. An English
    # week, weekend or month ends where no letter follows; a Korean particle may follow at once, and is no word
    # boundary.
    re.compile(
        r"[월화수목금토일]요일|오늘|내일|모레|어제|(?:이번|다음|지난)\s*[주달]"
        + r"|(?:mon|tues|wednes|thurs|fri|satur|sun)day|today|tomorrow|yesterday"
        + r"|(?:this|next|last)\s+(?:week(?:end)?|month)(?![a-z])"
    ),
)
# Negations and exception markers are short and sit inside everyday words, so each is counted as the word it is found
# in, not as the mark: counted alone, the "안" of a "제안" that comes in would stand in for the "안" of an "안 한다" that
# goes, and the two sides would count the same.
_WORD_MARKS: tuple[re.Pattern[str], ...] = (
    # Negations. "not" is found inside a word too; "no" only as a word, since most English text holds the letters.
    re.compile(r"않|안|못|없|금지|불가|not|\bno\b|never"),
    # Exception markers.
    re.compile(r"단|다만|제외|예외|경우|except|unless"),
)
# A contraction is spelled with either apostrophe, U+0027 or U+2019. Written out, it negates with the word "not", as
# "cannot" does once it is two words.
_CONTRACTED_NOT = re.compile(r"n['\u2019]t")
_CANNOT = re.compile(r"\bcannot\b")
# A word from its first letter or digit to its last. One pattern that starts once: two that each strip an end are
# tried again from every place in a run of punctuation inside the word, in time that grows with the square of the run.
_WORD_CORE = re.compile(r"\w(?:.*\w)?", re.DOTALL)
_MINUS_SIGN = "\u2212"


def values_preserved(new: Iterable[str], target: Iterable[str]) -> bool:
    """Whether the texts of a new claim carry the same numbers, dates, negations and exception markers, each as many
    times, as the texts of the revision it would change. new and target are the texts of one kind on each side: the
    claim, the quote, or the condition quotes.

    A claim that changes one of them changes what the knowledge says in the way that is easiest to miss, so it goes
    to a person. The comparison reads characters, not meaning, and is wrong both ways. It reads a change where there
    is none: a spelling it cannot see through, such as "1,000" for "1000" or "2027/03/04" for "2027-03-04", and
    another ending on a word that negates or excepts, such as "않습니다" for "않는다". It misses a change when what
    goes and what comes are spelled alike: a number or a date found inside a word, as the 3 of "S3" for that of
    "3개" or "다음 주소" for "다음 주", and a word that negates on one side and means something else on the other. It
    sees only the spellings its patterns list: a negation such as "아니다" or "without", or the name of a month, is
    not compared at all. The order of the values is not compared, so "3 of 5" and "5 of 3" carry the same numbers.

    The texts of one side are counted together, so a value that goes from one of them and comes in another is
    preserved. A caller that must tell the two apart compares them one call at a time.
    """
    return _value_marks(new) == _value_marks(target)


def _value_marks(parts: Iterable[str]) -> tuple[Counter[str], ...]:
    if isinstance(parts, str):
        # A str is an iterable of its characters, and digits read one at a time are other numbers.
        raise TypeError("the texts must be a collection of texts, not one string")
    counts = tuple(Counter[str]() for _ in (*_SPELLED_MARKS, *_WORD_MARKS))
    # Each part is read on its own, so the end of one and the start of the next never read as one number or date.
    for part in parts:
        for count, found in zip(counts, _marks_of(nfc(part).casefold()), strict=True):
            count.update(found)
    return counts


def _marks_of(text: str) -> tuple[list[str], ...]:
    """What each kind of mark finds in one text, in the order of _SPELLED_MARKS and then _WORD_MARKS."""
    spelled = ([_spelled_once(found) for found in marks.findall(text)] for marks in _SPELLED_MARKS)
    words = [_core(word) for word in _CANNOT.sub("can not", _CONTRACTED_NOT.sub(" not", text)).split()]
    return (*spelled, *([word for word in words if marks.search(word)] for marks in _WORD_MARKS))


def _core(word: str) -> str:
    """word without the punctuation at its ends: "단," is "단" and "(not" is "not"."""
    found = _WORD_CORE.search(word)
    return found.group() if found else ""


def _spelled_once(mark: str) -> str:
    """One spelling for a number or a date that has several: no spacing inside it, and a hyphen for the minus
    sign."""
    return "".join(mark.split()).replace(_MINUS_SIGN, "-")
