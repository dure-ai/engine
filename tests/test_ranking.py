"""fuse: reciprocal rank fusion of the keyword and the vector candidates."""

from dure_mem.domain.ranking import fuse


def test_an_id_high_in_both_lists_comes_first():
    # 3: 2/61; 2: 1/63 + 1/62; 1: 1/62; 4: 1/63.
    assert fuse([3, 1, 2], [3, 2, 4]) == [3, 2, 1, 4]


def test_an_id_in_one_list_only_still_ranks():
    # 1: 1/61 + 1/63; 9: 1/61; 2 and 5: 1/62 each, tied and ordered by id.
    assert fuse([1, 2], [9, 5, 1]) == [1, 9, 2, 5]


def test_ties_are_broken_by_the_smaller_id():
    assert fuse([7], [4]) == [4, 7]


def test_two_ranks_count_more_than_one_better_rank():
    # 8: 1/62 + 1/62 = 0.03226; 5: 1/61 = 0.01639.
    assert fuse([5, 8], [6, 8]) == [8, 5, 6]


def test_only_the_first_rank_of_a_repeated_id_counts():
    assert fuse([2, 2, 2], [1]) == [1, 2]


def test_no_candidates_fuse_to_nothing():
    assert fuse([], []) == []


def test_one_list_keeps_its_order():
    assert fuse([], [5, 3, 9]) == [5, 3, 9]


def _at_rank(revision_id: int, rank: int) -> list[int]:
    """A list with revision_id at rank, after filler ids that appear nowhere else."""
    return [*range(10_000 + rank * 100, 10_000 + rank * 100 + rank - 1), revision_id]


def test_the_fusion_constant_is_60():
    # One list's first place scores 1/61. Equal places in both lists score 2/(60 + rank): more at rank 61, the same
    # at 62, less at 63. Another constant moves where the two cross.
    lead = [1, *range(20_000, 20_100)]
    for rank, expected in ((61, [2, 1]), (62, [1, 2]), (63, [1, 2])):
        both = _at_rank(2, rank)
        assert [i for i in fuse(lead, both, both) if i in (1, 2)] == expected
