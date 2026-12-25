"""Test doubles shared by the Solar client tests: a scripted transport, a gate that holds calls, a recording ledger,
and one builder for the PaidCalls they run through.

Each test file keeps its own date constant: the chat and embedding tests sit in different price bands on purpose.
"""

import json
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import override

import anyio

from dure_mem.domain.models import ScopeRef
from dure_mem.domain.text_norm import hmac_sha256
from dure_mem.infra.upstage.budget import BudgetGuard, MemoryBudgetStore
from dure_mem.infra.upstage.paid_call import PaidCalls
from dure_mem.infra.upstage.slots import CallSlots
from dure_mem.infra.upstage.transport import HttpResponse, Sleep, Transport
from dure_mem.ports.budget import BudgetHold, OverCap
from dure_mem.ports.ledger import LedgerRow, LedgerSink
from tests.blocking import Blocker

SCOPE = ScopeRef("org-1", "team", "team-a")
PROMPT_HMAC = hmac_sha256(b"test-hmac-key")
# The key every rig sends with; a client's settings must name the same one.
API_KEY = "test-key"

type Request = dict[str, object]


@dataclass(frozen=True)
class Sent:
    """One request a scripted transport got."""

    url: str
    headers: dict[str, str]
    body: Request
    raw: bytes
    timeout: float


@dataclass(frozen=True)
class Unsent:
    """A transport failure before the request's body was written whole, such as a refused connection."""

    error: Exception


# A step of a Script: a response, a failure after the body was written whole (a bare exception), a failure before it
# (Unsent), or a function of the request that answers it.
type Step = HttpResponse | Exception | Unsent | Callable[[Request], HttpResponse]


class Script:
    """A Transport that answers from a list of steps and keeps what it was sent."""

    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.sent: list[Sent] = []

    async def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float, *, on_sent: Callable[[], None]
    ) -> HttpResponse:
        request: Request = json.loads(body)
        self.sent.append(Sent(url, dict(headers), request, body, timeout))
        step = self.steps.pop(0)
        if isinstance(step, Unsent):
            raise step.error
        on_sent()
        if isinstance(step, Exception):
            raise step
        return step if isinstance(step, HttpResponse) else step(request)


class Gate:
    """A Transport that holds every call, once its body is sent, until blocker is released, and counts the calls in
    flight per org. org_of reads the org from the request; answer makes the response."""

    def __init__(self, org_of: Callable[[Request], str], answer: Callable[[Request], HttpResponse]) -> None:
        self.blocker = Blocker()
        self._org_of = org_of
        self._answer = answer
        self.in_flight: dict[str, int] = {}
        self.peak: dict[str, int] = {}
        self.total = 0
        self.peak_total = 0

    async def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float, *, on_sent: Callable[[], None]
    ) -> HttpResponse:
        request: Request = json.loads(body)
        org = self._org_of(request)
        on_sent()
        self.in_flight[org] = self.in_flight.get(org, 0) + 1
        self.peak[org] = max(self.peak.get(org, 0), self.in_flight[org])
        self.total += 1
        self.peak_total = max(self.peak_total, self.total)
        try:
            await self.blocker.hold()
        finally:
            self.in_flight[org] -= 1
            self.total -= 1
        return self._answer(request)


class Hang:
    """A Transport that hangs until cancelled, before or after it reports the body written whole."""

    def __init__(self, *, written: bool) -> None:
        self._written = written

    async def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float, *, on_sent: Callable[[], None]
    ) -> HttpResponse:
        if self._written:
            on_sent()
        await anyio.sleep_forever()
        raise AssertionError("sleep_forever returned")


async def cancel_when_blocked(run: Callable[[], Coroutine[object, object, object]]) -> None:
    """Starts run, cancels it once every task is waiting, and checks that the cancel left it."""
    with anyio.CancelScope() as scope:
        async with anyio.create_task_group() as tg:
            tg.start_soon(run)
            await anyio.wait_all_tasks_blocked()
            scope.cancel()
    assert scope.cancelled_caught


class BlockingLedger:
    """A ledger that keeps its rows and holds the first row's write until blocker is released."""

    def __init__(self) -> None:
        self.rows: list[LedgerRow] = []
        self.blocker = Blocker()

    async def __call__(self, row: LedgerRow) -> None:
        self.rows.append(row)
        if len(self.rows) == 1:
            await self.blocker.hold()


class FailingHold(MemoryBudgetStore):
    """A budget store that raises error for every hold."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error

    @override
    async def hold(self, key_digest: bytes, estimate_usd: float, cap_usd: float | None) -> BudgetHold | OverCap:
        raise self._error


class FailingSettle(MemoryBudgetStore):
    """A budget store that holds, and raises error for every settle."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error

    @override
    async def settle(self, hold: BudgetHold, spent_usd: float) -> None:
        raise self._error


class StalledSettle(MemoryBudgetStore):
    """A budget store whose settle waits until it is cancelled, as one does that ran out of its bound under a cancel."""

    @override
    async def settle(self, hold: BudgetHold, spent_usd: float) -> None:
        await anyio.sleep_forever()


class DigestKeeping(MemoryBudgetStore):
    """A budget store that keeps the key digests it was asked to hold for."""

    def __init__(self) -> None:
        super().__init__()
        self.digests: list[bytes] = []

    @override
    async def hold(self, key_digest: bytes, estimate_usd: float, cap_usd: float | None) -> BudgetHold | OverCap:
        self.digests.append(key_digest)
        return await super().hold(key_digest, estimate_usd, cap_usd)


@dataclass(frozen=True)
class Rig:
    """A PaidCalls on a transport double, and what a test reads after its calls."""

    calls: PaidCalls
    budget: MemoryBudgetStore  # what the cap has counted
    rows: list[LedgerRow]
    sleeps: list[float]


def rig(  # noqa: PLR0913 - each is a collaborator a test may set
    transport: Transport,
    *,
    now: datetime,
    cap: float | None = None,
    per_org: int = 4,
    per_key: int = 8,
    clock: Callable[[], datetime] | None = None,
    sleep: Sleep | None = None,
    ledger: LedgerSink | None = None,
    budget: MemoryBudgetStore | None = None,
) -> Rig:
    """A PaidCalls on transport whose clock reads now (or clock), whose sleeps return at once and are recorded (or
    run sleep), whose ledger keeps its rows in Rig.rows (or is ledger), and whose budget is in memory (or is budget)."""
    rows: list[LedgerRow] = []
    sleeps: list[float] = []

    async def keep(row: LedgerRow) -> None:
        rows.append(row)

    async def record_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    store = MemoryBudgetStore() if budget is None else budget
    calls = PaidCalls(
        api_key=API_KEY,
        budget=BudgetGuard(cap, api_key=API_KEY, store=store),
        slots=CallSlots(per_org=per_org, per_key=per_key),
        ledger=keep if ledger is None else ledger,
        transport=transport,
        clock=(lambda: now) if clock is None else clock,
        sleep=record_sleep if sleep is None else sleep,
    )
    return Rig(calls, store, rows, sleeps)
