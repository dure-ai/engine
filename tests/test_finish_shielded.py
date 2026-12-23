"""finish_shielded and write_bound_s: a write for an attempt that already happened runs to its end although its caller
is cancelled, within a bound larger than every wait inside it."""

import anyio
import anyio.lowlevel
import pytest

from dure_mem.config import PoolSettings
from dure_mem.errors import StoreUnavailableError
from dure_mem.infra.postgres.session import SETTLE_S, finish_shielded, write_bound_s

pytestmark = pytest.mark.anyio


async def test_a_write_that_finishes_in_time_returns() -> None:
    done: list[str] = []

    async def write() -> None:
        await anyio.lowlevel.checkpoint()
        done.append("written")

    await finish_shielded(write, bound_s=1.0, what="the row")

    assert done == ["written"]


async def test_a_cancel_meanwhile_reaches_the_caller_once_the_write_is_done() -> None:
    reached: list[str] = []

    async def write() -> None:
        await anyio.sleep(0.1)
        reached.append("written")

    with anyio.CancelScope() as scope:
        scope.cancel()
        await finish_shielded(write, bound_s=1.0, what="the row")
        reached.append("returned")
        await anyio.sleep(1)
        reached.append("not cancelled")

    assert scope.cancelled_caught
    assert reached == ["written", "returned"]


async def test_a_write_past_its_bound_is_cut_and_is_not_retryable() -> None:
    reached: list[str] = []

    async def write() -> None:
        await anyio.sleep(5)
        reached.append("written")

    with pytest.raises(StoreUnavailableError) as caught:
        await finish_shielded(write, bound_s=0.05, what="the row")

    assert reached == []
    assert (str(caught.value), caught.value.retryable) == ("the row did not finish within 0.05 s", False)


async def test_a_pending_cancel_wins_over_a_write_past_its_bound() -> None:
    async def write() -> None:
        await anyio.sleep(5)

    with anyio.move_on_after(0.01) as scope:
        await finish_shielded(write, bound_s=0.1, what="the row")

    assert scope.cancelled_caught


def test_the_bound_with_the_default_settings_outlasts_every_wait_inside_it() -> None:
    """With the defaults the checkout times out at 5 s and a statement, its lock waits included, at 30 s; the bound
    must be longer than the checkout and every statement together, so each ends as its own error and a slow but
    healthy write is kept."""
    defaults = PoolSettings()
    assert (defaults.checkout_timeout_s, defaults.statement_timeout_s, SETTLE_S) == (5.0, 30.0, 5.0)
    assert write_bound_s(defaults, statements=1) == 5.0 + 30.0 + 5.0
    assert write_bound_s(defaults, statements=2) == 5.0 + 2 * 30.0 + 5.0
