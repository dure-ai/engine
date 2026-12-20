"""The rule for an embedding vector that can be stored and compared: the adapter applies it to the provider's answer,
and the store to what it is asked to write or search with, so the two cannot drift apart."""

import math
import struct
from collections.abc import Sequence
from typing import cast

# The largest finite float32. pgvector stores each value as a float32, so a larger value cannot be stored.
FLOAT32_MAX = 3.4028234663852886e38
# The smallest float32 that keeps full precision. A smaller square loses digits, and below about 1e-45 it is 0.
_FLOAT32_MIN_NORMAL = 2.0**-126


def vector_problem(value: object, dim: int) -> str | None:
    """Why value cannot be stored as a pgvector vector(dim) and compared by cosine distance, or None when it can.

    It must be a list or tuple of dim numbers (a bool is not one), each within float32's range; abs() <= the maximum is
    False for NaN and the infinities too. It must also not be all zeros once stored as float32: a vector with no length
    has no direction, so its cosine distance to anything is undefined (pgvector answers NaN), and a value too small for
    float32, such as 1e-50, is stored as 0.

    Its squared length must be within float32's normal range as well, because pgvector adds up the squares in float32.
    Past that range the sum is 0 or infinity although each value is stored: [1e-30, 0, ...] is then at distance 0 from
    every vector it has a positive dot product with, so it would come back as the nearest one, and NaN from itself.
    """
    if not isinstance(value, list | tuple):
        return "is not a list of numbers"
    items = cast("Sequence[object]", value)
    if len(items) != dim:
        return f"has {len(items)} values, not {dim}"
    numbers: list[float] = []
    for i, item in enumerate(items):
        if isinstance(item, bool) or not isinstance(item, int | float) or not abs(item) <= FLOAT32_MAX:
            return f"value {i} is not a number float32 can hold"
        numbers.append(float(item))
    stored = struct.unpack(f"{dim}f", struct.pack(f"{dim}f", *numbers))
    if not any(stored):
        return "is all zeros once stored as float32, so it has no direction"
    if not _FLOAT32_MIN_NORMAL <= math.sumprod(stored, stored) <= FLOAT32_MAX:
        return "has a squared length outside float32's normal range, so pgvector cannot compare it"
    return None
