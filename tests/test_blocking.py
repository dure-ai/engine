"""The Blocker that slow doubles wait on, and the check that /healthz answers while one of them waits."""

import time

import anyio
import pytest
from fastapi import FastAPI

from tests.blocking import Blocker, assert_healthz_answers
from tests.mcp_http_client import serving

pytestmark = pytest.mark.anyio


async def test_a_held_call_returns_only_after_release() -> None:
    blocker = Blocker()
    seen: list[str] = []

    async def held() -> None:
        await blocker.hold()
        seen.append("returned")

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(held)
        await anyio.wait_all_tasks_blocked()
        seen.append("still held")
        blocker.release()

    assert seen == ["still held", "returned"]


async def test_entered_returns_once_a_call_is_held() -> None:
    blocker = Blocker()
    order: list[str] = []

    async def held() -> None:
        order.append("call arrived")
        await blocker.hold()

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(held)
        await blocker.entered()
        order.append("entered returned")
        blocker.release()

    assert order == ["call arrived", "entered returned"]


async def test_a_hold_that_is_never_released_fails_at_the_bound() -> None:
    blocker = Blocker(timeout_s=0.05)

    with pytest.raises(TimeoutError):
        await blocker.hold()


async def test_waiting_for_a_call_that_never_comes_fails_at_the_bound() -> None:
    blocker = Blocker(timeout_s=0.05)

    with pytest.raises(TimeoutError):
        await blocker.entered()


async def test_a_call_after_release_is_not_held() -> None:
    blocker = Blocker(timeout_s=0.05)
    blocker.release()

    await blocker.hold()


async def test_released_is_false_until_release() -> None:
    blocker = Blocker()
    before = blocker.released

    blocker.release()

    assert (before, blocker.released) == (False, True)


def app_whose_healthz(status: int, *, takes_s: float = 0.0) -> FastAPI:
    app = FastAPI()

    @app.get("/healthz", status_code=status)
    async def healthz() -> dict[str, str]:
        await anyio.sleep(takes_s)
        return {}

    return app


async def test_the_healthz_check_passes_for_a_prompt_200() -> None:
    async with serving(app_whose_healthz(200)) as client:
        await assert_healthz_answers(client)


async def test_the_healthz_check_fails_for_another_status() -> None:
    async with serving(app_whose_healthz(503)) as client:
        with pytest.raises(AssertionError):
            await assert_healthz_answers(client)


async def test_the_healthz_check_fails_when_the_answer_takes_longer_than_allowed() -> None:
    async with serving(app_whose_healthz(200, takes_s=0.5)) as client:
        with pytest.raises(TimeoutError):
            await assert_healthz_answers(client, within_s=0.05)


def app_whose_healthz_blocks_the_loop(for_s: float) -> FastAPI:
    app = FastAPI()

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        # On purpose: nothing else runs on the loop meanwhile, the time limit's cancel included.
        time.sleep(for_s)  # noqa: ASYNC251
        return {}

    return app


async def test_the_healthz_check_fails_when_the_event_loop_is_blocked_longer_than_allowed() -> None:
    async with serving(app_whose_healthz_blocks_the_loop(0.3)) as client:
        with pytest.raises(AssertionError, match="took"):
            await assert_healthz_answers(client, within_s=0.05)
