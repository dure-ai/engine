"""The barrier fixture that async race tests line their tasks up with."""

from collections.abc import Callable

import anyio
import pytest

from tests.async_barrier import Barrier

pytestmark = pytest.mark.anyio


async def test_the_barrier_holds_each_party_until_the_last_arrives(barrier: Callable[[int], Barrier]) -> None:
    start = barrier(3)
    passed: list[int] = []
    arrived = 0

    async def party(n: int) -> None:
        nonlocal arrived
        arrived += 1
        await start.wait()
        passed.append(arrived)

    async with anyio.create_task_group() as tasks:
        for n in range(3):
            tasks.start_soon(party, n)

    assert passed == [3, 3, 3]


async def test_a_barrier_short_of_a_party_fails_instead_of_hanging() -> None:
    start = Barrier(2, timeout_s=0.1)

    with pytest.raises(TimeoutError):
        await start.wait()


def test_a_barrier_needs_a_party() -> None:
    with pytest.raises(ValueError, match="at least one party"):
        _ = Barrier(0, timeout_s=1.0)
