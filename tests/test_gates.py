"""The gates that decide without an LLM: a candidate's quote and its condition quotes must be in the recorded text,
character for character, and a claim that changes a revision must keep its numbers, dates, negations and exception
markers."""

import time

import pytest

from dure_mem.domain.gates import (
    conditions_quoted,
    quote_span,
    same_condition_quotes,
    same_quote,
    values_preserved,
)

TEXT = "회의 결과: 금요일에는 배포하지 않는다. 단, 장애 대응 핫픽스는 예외로 한다."

# "금요일" as separate jamo, spelled by code point so that no editor can compose the literal.
FRIDAY_DECOMPOSED = "".join(map(chr, (0x1100, 0x1173, 0x11B7, 0x110B, 0x116D, 0x110B, 0x1175, 0x11AF)))
FRIDAY_COMPOSED = "금요일"


def test_a_quote_in_the_text_gives_its_offsets() -> None:
    assert quote_span(TEXT, "금요일에는 배포하지 않는다") == (7, 21)


def test_the_offsets_select_the_quote() -> None:
    span = quote_span(TEXT, "장애 대응 핫픽스")
    assert span is not None
    assert TEXT[span[0] : span[1]] == "장애 대응 핫픽스"


def test_a_repeated_quote_gives_its_first_place() -> None:
    assert quote_span("배포 금지. 배포 금지.", "배포 금지") == (0, 5)


@pytest.mark.parametrize(
    "quote",
    [
        "토요일에는 배포하지 않는다",
        "금요일에는  배포하지 않는다",
        "금요일에는\n배포하지 않는다",
        "금요일에는 배포하지 않는다!",
        "",
        " ",
        "\n\t",
    ],
    ids=["other-words", "extra-space", "newline-for-space", "extra-mark", "empty", "blank", "blank-controls"],
)
def test_a_quote_that_is_not_in_the_text_is_not_found(quote: str) -> None:
    assert quote_span(TEXT, quote) is None


IDEOGRAPHIC_SPACE = chr(0x3000)
NO_BREAK_SPACE = chr(0xA0)
SEPARATOR_CONTROL = chr(0x1C)


@pytest.mark.parametrize(
    "blank",
    [" ", "\n", "\t ", IDEOGRAPHIC_SPACE, NO_BREAK_SPACE + " "],
    ids=["space", "line-break", "tab-and-space", "ideographic", "no-break-and-space"],
)
def test_a_blank_quote_is_not_found_even_where_the_text_holds_it(blank: str) -> None:
    text = "배포" + blank + "금지"
    assert blank in text
    assert quote_span(text, blank) is None


def test_a_separator_control_is_not_blank() -> None:
    # Python counts it as a space, the White_Space property does not. The gate follows the property, as the
    # normalized form of a quote does, so what the gate finds always has a normalized form.
    assert SEPARATOR_CONTROL.isspace()
    assert quote_span("배포" + SEPARATOR_CONTROL + "금지", SEPARATOR_CONTROL) == (2, 3)


def test_case_is_part_of_the_quote() -> None:
    assert quote_span("Do not deploy on Friday.", "do not deploy") is None


def test_a_composed_quote_is_found_in_decomposed_text() -> None:
    # The text is 14 code points as typed and 9 in NFC; the offsets index the NFC form.
    assert quote_span(FRIDAY_DECOMPOSED + " 배포 금지", FRIDAY_COMPOSED) == (0, 3)


def test_a_decomposed_quote_is_found_in_composed_text() -> None:
    assert quote_span("다음 " + FRIDAY_COMPOSED, FRIDAY_DECOMPOSED) == (3, 6)


def test_every_condition_quote_in_the_text_passes() -> None:
    assert conditions_quoted(TEXT, ["장애 대응 핫픽스는 예외로 한다", "단,"]) is True


def test_a_claim_without_conditions_passes() -> None:
    assert conditions_quoted(TEXT, []) is True


@pytest.mark.parametrize(
    "quotes",
    [
        ["보안 패치는 예외로 한다"],
        ["장애 대응 핫픽스는 예외로 한다", "보안 패치는 예외로 한다"],
        ["장애 대응 핫픽스는 예외로 한다", ""],
    ],
    ids=["missing", "one-of-two-missing", "empty"],
)
def test_a_condition_quote_that_is_not_in_the_text_fails(quotes: list[str]) -> None:
    assert conditions_quoted(TEXT, quotes) is False


PERMIT_TEXT = "배포 허용, 삭제 금지"
# Not in PERMIT_TEXT as a quote, yet each of its characters is: read one character at a time it would pass.
OPPOSITE_QUOTE = "배포금지"


def test_the_opposite_quote_is_made_of_characters_from_the_text() -> None:
    assert all(character in PERMIT_TEXT for character in OPPOSITE_QUOTE)


def test_the_opposite_quote_fails_as_a_quote() -> None:
    assert conditions_quoted(PERMIT_TEXT, [OPPOSITE_QUOTE]) is False


@pytest.mark.parametrize("quotes", [OPPOSITE_QUOTE, ""], ids=["one-quote", "empty"])
def test_one_string_in_place_of_the_quotes_is_refused(quotes: str) -> None:
    with pytest.raises(TypeError, match="not one string"):
        _ = conditions_quoted(PERMIT_TEXT, quotes)


# The same-quote shortcut


def test_a_quote_is_the_same_as_itself() -> None:
    assert same_quote("금요일에는 배포하지 않는다", "금요일에는 배포하지 않는다") is True


@pytest.mark.parametrize(
    "other",
    [
        "  금요일에는 배포하지 않는다 ",
        "금요일에는\n배포하지   않는다",
        "금요일에는" + IDEOGRAPHIC_SPACE + "배포하지 않는다",
    ],
    ids=["at-the-ends", "line-break-and-run", "ideographic-space"],
)
def test_white_space_alone_does_not_make_another_quote(other: str) -> None:
    assert same_quote("금요일에는 배포하지 않는다", other) is True


def test_a_decomposed_quote_is_the_same_as_the_composed_one() -> None:
    assert same_quote(FRIDAY_DECOMPOSED + " 배포 금지", FRIDAY_COMPOSED + " 배포 금지") is True


@pytest.mark.parametrize(
    ("quote", "other"),
    [
        ("Do not deploy on Friday.", "do not deploy on Friday."),
        ("Do not deploy on Friday.", "Do not deploy on Friday"),
        ("1~3일 뒤에 배포한다", "13일 뒤에 배포한다"),
        ("배포 금지", "배포금지"),
        ("5일 뒤", "５일 뒤"),
    ],
    ids=["case", "punctuation", "a-symbol", "a-space-against-none", "width"],
)
def test_any_other_difference_makes_another_quote(quote: str, other: str) -> None:
    assert same_quote(quote, other) is False


@pytest.mark.parametrize(("quote", "other"), [("", ""), (" ", "\n"), ("배포 금지", ""), ("", "배포 금지")])
def test_a_blank_quote_is_the_same_as_nothing(quote: str, other: str) -> None:
    assert same_quote(quote, other) is False


# The conditions of a claim that repeats a revision

HOTFIX = "핫픽스는 예외다"
ROLLBACK = "롤백은 언제든 한다"


def test_two_claims_without_conditions_state_the_same_conditions() -> None:
    assert same_condition_quotes([], []) is True


@pytest.mark.parametrize(
    ("quotes", "others"),
    [
        ([HOTFIX], [HOTFIX]),
        ([HOTFIX, ROLLBACK], [ROLLBACK, HOTFIX]),
        ([HOTFIX], [" 핫픽스는\n예외다 "]),
        ([FRIDAY_DECOMPOSED + "은 예외다"], [FRIDAY_COMPOSED + "은 예외다"]),
    ],
    ids=["the-same", "another-order", "white-space", "decomposed"],
)
def test_conditions_quoted_in_the_same_words_are_the_same(quotes: list[str], others: list[str]) -> None:
    assert same_condition_quotes(quotes, others) is True


@pytest.mark.parametrize(
    ("quotes", "others"),
    [
        ([], [HOTFIX]),
        ([HOTFIX], []),
        ([HOTFIX], [HOTFIX, ROLLBACK]),
        ([HOTFIX], [ROLLBACK]),
        ([HOTFIX], ["핫픽스는 예외다."]),
        ([HOTFIX, HOTFIX], [HOTFIX]),
    ],
    ids=["dropped", "added", "one-more", "another", "punctuation", "repeated"],
)
def test_a_condition_that_only_one_side_quotes_makes_them_differ(quotes: list[str], others: list[str]) -> None:
    assert same_condition_quotes(quotes, others) is False


@pytest.mark.parametrize("blank", ["", " \n"])
def test_a_blank_condition_quote_is_the_same_as_nothing(blank: str) -> None:
    assert same_condition_quotes([blank], [blank]) is False


@pytest.mark.parametrize("side", ["quotes", "others"])
def test_one_string_in_place_of_the_condition_quotes_is_refused(side: str) -> None:
    quotes, others = (HOTFIX, [HOTFIX]) if side == "quotes" else ([HOTFIX], HOTFIX)

    with pytest.raises(TypeError, match="not one string"):
        _ = same_condition_quotes(quotes, others)


# The value-preservation gate


def test_the_same_words_preserve_their_values() -> None:
    assert values_preserved([TEXT], [TEXT]) is True


def test_other_words_around_the_same_values_preserve_them() -> None:
    assert values_preserved(["Deploys stop for 3 days"], ["We halt every deploy for 3 days"]) is True


@pytest.mark.parametrize(
    ("new", "target"),
    [
        ("배포는 5일간 멈춘다", "배포는 3일간 멈춘다"),
        ("배포는 3일간 멈춘다", "배포는 멈춘다"),
        ("3일 뒤, 다시 3일 뒤", "3일 뒤"),
        ("the limit is 5.1 GB", "the limit is 1.5 GB"),
        ("the limit is 1.5 GB", "the limit is 15 GB"),
        ("배포는 ５일간 멈춘다", "배포는 ３일간 멈춘다"),
        ("배포는 2027-04-03에 한다", "배포는 2027-03-04에 한다"),
        ("회의는 02:10에 한다", "회의는 10:02에 한다"),
        ("위원의 4/3이 찬성했다", "위원의 3/4이 찬성했다"),
        ("5-3일 걸린다", "3-5일 걸린다"),
        ("보관 온도는 -5°C다", "보관 온도는 5°C다"),
        ("보관 온도는 \u22125°C다", "보관 온도는 5°C다"),
    ],
    ids=[
        "other-number",
        "number-added",
        "number-repeated",
        "digits-swapped",
        "decimal-point",
        "fullwidth-digits",
        "date-parts-swapped",
        "time-parts-swapped",
        "fraction-parts-swapped",
        "range-ends-swapped",
        "sign-added",
        "minus-sign-added",
    ],
)
def test_a_changed_number_is_not_preserved(new: str, target: str) -> None:
    assert values_preserved([new], [target]) is False


@pytest.mark.parametrize(
    ("new", "target"),
    [
        ("배포는 금요일에 멈춘다", "배포는 목요일에 멈춘다"),
        ("Deploys stop on Fridays", "Deploys stop on Thursdays"),
        ("내일 배포한다", "오늘 배포한다"),
        ("모레 배포한다", "어제 배포했다"),
        ("이번 주에 배포한다", "다음 주에 배포한다"),
        ("지난 달에 배포했다", "지난 주에 배포했다"),
        ("It ships tomorrow", "It ships today"),
        ("It shipped yesterday", "It ships today"),
        ("It ships last week", "It ships next week"),
        ("It ships next month", "It ships next week"),
        ("It ships this month", "It ships this week"),
        ("We meet last weekend", "We meet last week"),
        ("We meet next weekend", "We meet last weekend"),
        ("배포는 next month로 정했다", "배포는 next week로 정했다"),
    ],
    ids=[
        "weekday-ko",
        "weekday-en",
        "tomorrow-ko",
        "day-after-ko",
        "this-week-ko",
        "last-month-ko",
        "tomorrow-en",
        "yesterday-en",
        "last-week-en",
        "next-month-en",
        "this-month-en",
        "weekend-is-not-a-week",
        "weekend-en",
        "en-date-before-a-korean-particle",
    ],
)
def test_a_changed_date_is_not_preserved(new: str, target: str) -> None:
    assert values_preserved([new], [target]) is False


@pytest.mark.parametrize(
    ("new", "target"),
    [
        ("금요일에 배포하지 않는다", "금요일에 배포한다"),
        ("안내 메일을 안 보낸다", "안내 메일을 보낸다"),
        ("금요일에 배포 못 한다", "금요일에 배포한다"),
        ("예비 서버가 없다", "예비 서버가 있다"),
        ("금요일 배포 금지", "금요일 배포 허용"),
        ("금요일 배포 불가", "금요일 배포 가능"),
        ("Deploys do not run on Friday", "Deploys run on Friday"),
        ("Deploys don't run on Friday", "Deploys run on Friday"),
        ("Deploys don\u2019t run on Friday", "Deploys run on Friday"),
        ("Deploys cannot run on Friday", "Deploys can run on Friday"),
        ("No deploys run on Friday", "Deploys run on Friday"),
        ("Deploys never run on Friday", "Deploys run on Friday"),
        ("보안 패치를 주말에도 배포하자는 제안이 승인됐다", "보안 패치는 주말에 배포 안 한다"),
        ("잘못된 설정은 바꾼다", "설정을 바꾸지 못한다"),
        ("Deploys run on Fridays, see the note.", "Deploys do not run on Fridays."),
        ("A는 안 하고 B는 한다", "A는 안 하고 B도 안 한다"),
    ],
    ids=[
        "ko-anh",
        "ko-an-next-to-a-word-holding-it",
        "ko-mot",
        "ko-eop",
        "ko-forbidden",
        "ko-impossible",
        "en-not",
        "en-contraction",
        "en-typographic-contraction",
        "en-cannot",
        "en-no",
        "en-never",
        "ko-an-goes-and-a-word-holding-it-comes",
        "ko-mot-goes-and-a-word-holding-it-comes",
        "en-not-goes-and-a-word-holding-it-comes",
        "ko-one-of-two-goes",
    ],
)
def test_a_changed_negation_is_not_preserved(new: str, target: str) -> None:
    assert values_preserved([new], [target]) is False


@pytest.mark.parametrize(
    ("new", "target"),
    [
        ("배포를 멈춘다. 단, 핫픽스는 한다", "배포를 멈춘다. 핫픽스는 한다"),
        ("배포를 멈춘다. 다만 핫픽스는 한다", "배포를 멈춘다. 핫픽스는 한다"),
        ("핫픽스를 제외하고 배포를 멈춘다", "배포를 멈춘다"),
        ("배포를 멈춘다. 핫픽스는 예외다", "배포를 멈춘다"),
        ("장애가 난 경우 배포한다", "배포한다"),
        ("Deploys stop, except hotfixes", "Deploys stop"),
        ("Deploys stop unless a hotfix is due", "Deploys stop"),
        ("금요일 판단 기준에서 제외", "단, 금요일은 제외"),
    ],
    ids=[
        "ko-dan",
        "ko-daman",
        "ko-excluding",
        "ko-exception",
        "ko-in-case",
        "en-except",
        "en-unless",
        "ko-dan-goes-and-a-word-holding-it-comes",
    ],
)
def test_a_changed_exception_marker_is_not_preserved(new: str, target: str) -> None:
    assert values_preserved([new], [target]) is False


@pytest.mark.parametrize(
    ("new", "target"),
    [
        ("deploys stop on thursday", "Deploys stop on THURSDAY"),
        ("Deploys stop on Thursdays", "Deploys stop on Thursday"),
        ("다음주에 배포한다", "다음 주에 배포한다"),
        ("Deploys don't run", "Deploys do not run"),
        ("Deploys don\u2019t run", "Deploys do not run"),
        ("Deploys can't run", "Deploys cannot run"),
        ("금요일에는 배포하지 않는다.", "배포는 금요일에 하지 않는다"),
        ("단 핫픽스는 한다", "단, 핫픽스는 한다"),
        ("Deploys run (not on Friday)", "Deploys run, not on Friday"),
        ("Lunch is at midday", "Lunch is at noon"),
        (FRIDAY_DECOMPOSED + "에 멈춘다", FRIDAY_COMPOSED + "에 멈춘다"),
        ("보관 온도는 \u22125°C다", "보관 온도는 -5°C다"),
        ("모델 X-5를 쓴다", "모델 X5를 쓴다"),
        ("목록:\n- 5대를 둔다", "5대를 둔다"),
    ],
    ids=[
        "case",
        "plural-weekday",
        "spacing-in-a-relative-date",
        "contraction-of-not",
        "typographic-contraction-of-not",
        "contraction-of-cannot",
        "full-stop-after-a-negation",
        "comma-after-an-exception-marker",
        "bracket-before-a-negation",
        "no-inside-a-word",
        "decomposed-hangul",
        "minus-sign-for-a-hyphen",
        "hyphen-after-a-letter",
        "hyphen-of-a-list-item",
    ],
)
def test_another_spelling_of_the_same_value_preserves_it(new: str, target: str) -> None:
    assert values_preserved([new], [target]) is True


@pytest.mark.parametrize(
    ("new", "target"),
    [("금요일에 배포하지 않습니다", "금요일에 배포하지 않는다"), ("핫픽스는 제외한다", "핫픽스는 제외")],
    ids=["negation", "exception-marker"],
)
def test_another_ending_on_a_word_that_negates_or_excepts_reads_as_a_change(new: str, target: str) -> None:
    # The price of counting the word: the mark alone would let an unrelated word that holds it stand in for it.
    assert values_preserved([new], [target]) is False


def test_the_values_of_every_part_count_together() -> None:
    # A value that the claim states and the quote repeats is one value on each side, wherever each side puts it.
    assert values_preserved(["배포를 멈춘다", "3일 동안"], ["3일 동안 배포를 멈춘다"]) is True


def test_digits_in_two_parts_are_two_numbers() -> None:
    assert values_preserved(["1", "5"], ["15"]) is False


def test_a_relative_date_does_not_reach_from_one_part_into_the_next() -> None:
    assert values_preserved(["다음", "주간 보고를 낸다"], ["다음 주에 보고를 낸다"]) is False


def test_a_long_run_of_punctuation_inside_a_word_is_read_in_little_time() -> None:
    # As long as a recorded text may be. Trimming a word in time that grows with the square of the run takes seconds
    # here, on the event loop.
    word = "not" + "-" * 60_000 + "x"
    started = time.perf_counter()

    assert values_preserved([word], [word]) is True
    assert time.perf_counter() - started < 1


@pytest.mark.parametrize("side", ["new", "target"])
def test_one_string_in_place_of_the_parts_is_refused(side: str) -> None:
    parts = {"new": ["3일"], "target": ["3일"]} | {side: "3일"}
    with pytest.raises(TypeError, match="not one string"):
        _ = values_preserved(parts["new"], parts["target"])
