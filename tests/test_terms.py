"""index_terms, passage_terms and doc_len: the terms a search query is split into and revision_terms stores."""

import unicodedata
from collections import Counter

import pytest

from dure_mem.domain.terms import doc_len, index_terms, passage_terms, passage_text


@pytest.mark.parametrize("text", ["", "   ", "\n\t ", "!?.,-_", "\u3000"])
def test_text_without_letters_or_digits_has_no_terms(text: str):
    assert index_terms(text) == Counter()
    assert doc_len(index_terms(text)) == 0


def test_latin_words_and_numbers_are_kept_whole_and_case_folded():
    assert index_terms("Deploys FREEZE on Fridays, deploys 2026") == Counter(
        {"deploys": 2, "freeze": 1, "on": 1, "fridays": 1, "2026": 1}
    )


def test_case_folding_goes_beyond_lowercase():
    assert index_terms("STRASSE Straße") == Counter({"strasse": 2})


def test_hangul_runs_become_overlapping_two_syllable_pieces():
    assert index_terms("배포는 금요일") == Counter({"배포": 1, "포는": 1, "금요": 1, "요일": 1})


def test_a_passage_also_stores_the_first_syllable_of_each_hangul_run():
    assert passage_terms("배포는 금요일") == index_terms("배포는 금요일") + Counter({"배": 1, "금": 1})


def test_a_query_gets_no_first_syllable_so_it_does_not_meet_every_word_that_starts_like_it():
    assert not set(index_terms("배포")) & set(passage_terms("배열을 바꾼다"))


@pytest.mark.parametrize(
    ("passage", "query"),
    [
        ("집에 책상", "집"),
        ("API 키를 회전한다", "키"),
        ("API키를 회전한다", "키"),
        ("값이 바뀐다", "값"),
        ("팀은 둘이다", "팀"),
        ("A팀이 맡는다", "팀"),
        ("3시에 2팀이 모인다", "팀"),
    ],
    ids=["jip", "ki-spaced", "ki-attached", "gap", "tim", "a-tim", "2-tim"],
)
def test_a_one_syllable_word_is_found_with_a_particle_after_it(passage: str, query: str):
    assert set(index_terms(query)) <= set(passage_terms(passage))


def test_a_word_with_different_particles_shares_its_stem_piece():
    assert set(index_terms("검색을")) & set(index_terms("검색은")) == {"검색"}
    assert set(passage_terms("검색을")) & set(passage_terms("검색은")) == {"검색", "검"}


def test_a_single_hangul_syllable_stays_whole():
    assert index_terms("이 값") == Counter({"이": 1, "값": 1})
    assert passage_terms("이 값") == index_terms("이 값")


def test_a_run_mixing_scripts_is_split_where_the_script_changes():
    assert index_terms("API계정 v2서버") == Counter({"api": 1, "계정": 1, "v2": 1, "서버": 1})


@pytest.mark.parametrize(
    ("text", "terms"),
    [
        ("API를 v2로", {"api": 1, "v2": 1}),
        ("API도 바꾼다", {"api": 1, "바꾼": 1, "꾼다": 1}),
        ("A1이", {"a1": 1}),
        ("v2도 바꾼다", {"v2": 1, "바꾼": 1, "꾼다": 1}),
        ("Python3도", {"python3": 1}),
        ("IPv4만 쓴다", {"ipv4": 1, "쓴다": 1}),
    ],
    ids=["reul-ro", "do", "i", "do-after-v2", "do-after-python3", "man-after-ipv4"],
)
def test_a_particle_right_after_a_latin_word_or_a_number_is_not_a_term(text: str, terms: dict[str, int]):
    assert index_terms(text) == Counter(terms)


def test_a_lone_syllable_after_a_space_is_still_a_term():
    assert index_terms("API 키") == Counter({"api": 1, "키": 1})
    assert index_terms("API 를") == Counter({"api": 1, "를": 1})


@pytest.mark.parametrize(
    ("text", "terms"),
    [
        ("A팀", {"a": 1, "팀": 1}),
        ("3층", {"3": 1, "층": 1}),
        ("2026년 12월", {"2026": 1, "년": 1, "12": 1, "월": 1}),
        ("30도", {"30": 1, "도": 1}),
        ("3만", {"3": 1, "만": 1}),
    ],
    ids=["a-tim", "3-cheung", "year-month", "30-do", "3-man"],
)
def test_a_word_right_after_a_latin_word_or_a_number_is_kept(text: str, terms: dict[str, int]):
    assert index_terms(text) == Counter(terms)


def test_a_counter_after_a_number_tells_the_two_apart():
    assert index_terms("3월") != index_terms("3일")


def test_a_hangul_run_that_starts_with_a_particle_after_a_latin_word_gives_no_first_syllable():
    assert passage_terms("API에서") == Counter({"api": 1, "에서": 1})


def test_a_hangul_run_that_starts_with_a_word_after_a_latin_word_gives_its_first_syllable():
    assert passage_terms("API키를") == Counter({"api": 1, "키를": 1, "키": 1})


def test_composed_and_decomposed_hangul_give_the_same_terms():
    text = "배포 일정"
    assert index_terms(unicodedata.normalize("NFD", text)) == index_terms(text)
    assert passage_terms(unicodedata.normalize("NFD", text)) == passage_terms(text)


def test_underscore_separates_terms():
    assert index_terms("snake_case") == Counter({"snake": 1, "case": 1})


def test_doc_len_counts_every_occurrence():
    assert doc_len(Counter({"a": 2, "b": 1})) == 3


def test_a_passage_is_the_claim_then_one_line_per_condition_in_order():
    conditions = [("env", "prod"), ("region", "eu")]
    assert passage_text("Deploys freeze on Fridays", conditions) == "Deploys freeze on Fridays\nenv: prod\nregion: eu"
    assert passage_text("Deploys freeze on Fridays", []) == "Deploys freeze on Fridays"


@pytest.mark.parametrize(
    ("one", "other"),
    [
        (("a\nk: v", list[tuple[str, str]]()), ("a", [("k", "v")])),
        (("a", [("k: x", "v")]), ("a", [("k", "x: v")])),
        (("a\\", [("k", "v")]), ("a\\\nk: v", list[tuple[str, str]]())),
    ],
    ids=["newline-in-claim", "separator-in-key", "backslash"],
)
def test_no_claim_or_condition_can_spell_another_ones_line(
    one: tuple[str, list[tuple[str, str]]], other: tuple[str, list[tuple[str, str]]]
):
    assert passage_text(*one) != passage_text(*other)


def test_condition_order_and_values_change_the_passage():
    claim = "Deploys freeze on Fridays"
    base = passage_text(claim, [("env", "prod"), ("region", "eu")])
    assert passage_text(claim, [("region", "eu"), ("env", "prod")]) != base
    assert passage_text(claim, [("env", "dev"), ("region", "eu")]) != base
    assert index_terms(base) - index_terms(claim) == Counter({"env": 1, "prod": 1, "region": 1, "eu": 1})


@pytest.mark.parametrize(
    ("passage", "one_line"),
    [
        (passage_text("집계 규칙\n도 단위로 집계한다", []), passage_text("집계 규칙 도 단위로 집계한다", [])),
        (passage_text("양치 규칙\n이를 닦는다", []), passage_text("양치 규칙 이를 닦는다", [])),
        (passage_text("범위", [("대상", "운영\n만 해당")]), passage_text("범위", [("대상", "운영 만 해당")])),
    ],
    ids=["do-on-the-next-line", "first-syllable-on-the-next-line", "man-in-a-condition-value"],
)
def test_a_line_break_in_a_claim_or_a_value_splits_the_passage_like_a_space(passage: str, one_line: str):
    """passage_text writes the line break as a backslash and "n"; neither is a term, and the next line's first
    syllable is not taken for a particle after a Latin word "n"."""
    terms = passage_terms(passage)

    assert terms == passage_terms(one_line)
    assert "n" not in terms
    assert doc_len(terms) == doc_len(passage_terms(one_line))


def test_an_escaped_backslash_before_an_n_keeps_the_word_that_follows():
    passage = passage_text("C:\\new 경로", [])

    assert passage_terms(passage) == Counter({"c": 1, "new": 1, "경로": 1, "경": 1})
    assert index_terms("C:\\new") == Counter({"c": 1, "new": 1})
