"""vector_problem: the one rule for a vector that can be stored and compared, shared by the embedder and the store."""

import math

import pytest

from dure_mem.domain.vectors import FLOAT32_MAX, vector_problem

DIM = 4
NOT_COMPARABLE = "has a squared length outside float32's normal range, so pgvector cannot compare it"


@pytest.mark.parametrize(
    "value",
    [
        [1.0, 0.0, 0.0, 0.0],
        (0.5, -0.5, 0.25, 0),
        [1.8e19, 0.0, 0.0, 0.0],
        [1.1e-19, 0.0, 0.0, 0.0],
        [3, 0, 0, 0],
    ],
    ids=["list", "tuple-with-int", "longest", "shortest", "ints"],
)
def test_a_vector_of_dim_float32_numbers_with_a_direction_has_no_problem(value: object) -> None:
    assert vector_problem(value, DIM) is None


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        ("1234", "is not a list of numbers"),
        ({0: 1.0}, "is not a list of numbers"),
        (None, "is not a list of numbers"),
        ([1.0, 0.0, 0.0], "has 3 values, not 4"),
        ([1.0, 0.0, 0.0, 0.0, 0.0], "has 5 values, not 4"),
        ([1.0, True, 0.0, 0.0], "value 1 is not a number float32 can hold"),
        ([1.0, 0.0, "0", 0.0], "value 2 is not a number float32 can hold"),
        ([1.0, 0.0, 0.0, math.nan], "value 3 is not a number float32 can hold"),
        ([math.inf, 0.0, 0.0, 0.0], "value 0 is not a number float32 can hold"),
        ([1.0, -1e39, 0.0, 0.0], "value 1 is not a number float32 can hold"),
        ([10**400, 0.0, 0.0, 0.0], "value 0 is not a number float32 can hold"),
        ([0.0, 0.0, 0.0, 0.0], "is all zeros once stored as float32, so it has no direction"),
        ([1e-50, -1e-50, 0.0, 0.0], "is all zeros once stored as float32, so it has no direction"),
        ([1e-30, 0.0, 0.0, 0.0], NOT_COMPARABLE),
        ([1.4e19, -1.4e19, 0.0, 0.0], NOT_COMPARABLE),
        ([FLOAT32_MAX, 0.0, 0.0, 0.0], NOT_COMPARABLE),
    ],
    ids=[
        "str",
        "dict",
        "none",
        "too-short",
        "too-long",
        "bool",
        "str-value",
        "nan",
        "inf",
        "past-float32",
        "past-float",
        "zeros",
        "zero-once-stored",
        "squares-to-zero",
        "squares-sum-past-float32",
        "float32-max",
    ],
)
def test_a_vector_that_cannot_be_stored_or_compared_names_its_problem(value: object, problem: str) -> None:
    assert vector_problem(value, DIM) == problem
