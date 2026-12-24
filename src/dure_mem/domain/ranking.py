"""Reciprocal rank fusion: one order from several ranked lists of revision ids. Standard library only.

Each list adds 1 / (RRF_K + rank) to every id it holds, rank counted from 1. Only ranks count, never the lists' own
scores, so a BM25 score and a cosine distance never have to be put on one scale.
"""

from collections import defaultdict
from collections.abc import Sequence

# The usual constant from the method's paper: a larger one flattens the difference between the top ranks.
RRF_K = 60


def fuse(*ranked: Sequence[int]) -> list[int]:
    """Every id of the lists, best first; a tie goes to the smaller id, so the order is the same on every run. An id
    a list repeats counts at its first rank in that list only."""
    scores: defaultdict[int, float] = defaultdict(float)
    for ids in ranked:
        for rank, revision_id in enumerate(dict.fromkeys(ids), start=1):
            scores[revision_id] += 1 / (RRF_K + rank)
    return sorted(scores, key=lambda revision_id: (-scores[revision_id], revision_id))
