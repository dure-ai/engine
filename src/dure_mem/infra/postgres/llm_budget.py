"""The LLM cost cap's counts on Postgres: a BudgetStore that every process on the database shares.

It is not a unit of work bound to a caller. The cap belongs to the deployment's API key, over all orgs, and a model
adapter asks it with no caller in hand; the tables hold amounts and the key's digest, and no org's data.

One clock decides for every process: the day and the expiry of a hold are read from the database server.
"""

import logging
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from functools import partial
from uuid import uuid4

import anyio
from psycopg import sql

from dure_mem.config import PoolSettings
from dure_mem.errors import StoreError
from dure_mem.infra.postgres.pool import AsyncPool
from dure_mem.infra.postgres.session import Session, begin, finish_shielded, pooled, write_bound_s
from dure_mem.ports.budget import BudgetHold, OverCap, checked_usd

logger = logging.getLogger(__name__)

# How long a hold counts when nobody settles it. A process that died leaves the holds of its calls in flight, at most
# its per-key limit, so they lower the cap by little and for this long. It is above the time a call takes, which the
# request's time limit bounds (120 s by default): a call that outlives its hold is not counted between the two, and its
# cost still is once it ends.
_HOLD_LIFETIME = sql.SQL("interval '15 minutes'")

_TODAY = sql.SQL("(now() AT TIME ZONE 'UTC')::date")

# Held to the end of the transaction, so the holds of one key are checked and written one at a time. A settle does not
# take it: it moves an amount from the holds to the spent row in one statement, which _HOLD sees whole or not at all.
_LOCK_KEY = sql.SQL("SELECT pg_advisory_xact_lock(hashtextextended('llm_budget:' || encode(%(key)s, 'hex'), 0))")

# Run after _LOCK_KEY, as a statement of its own: a statement's snapshot is taken when it starts, so one that took the
# lock itself would not see the hold that the lock's previous owner committed while it waited.
_HOLD = sql.SQL(
    """
    WITH expired AS (
      DELETE FROM llm_budget_holds WHERE key_digest = %(key)s AND expires_at <= now()
    ), committed AS (
      SELECT coalesce((SELECT spent_usd FROM llm_budget_spent WHERE key_digest = %(key)s AND utc_day = {today}), 0)
           + coalesce((SELECT sum(estimate_usd) FROM llm_budget_holds
                        WHERE key_digest = %(key)s AND utc_day = {today} AND expires_at > now()), 0) AS usd
    ), held AS (
      INSERT INTO llm_budget_holds (hold_id, key_digest, utc_day, estimate_usd, expires_at)
      SELECT %(hold_id)s, %(key)s, {today}, %(estimate)s::numeric, now() + {lifetime}
        FROM committed
       WHERE %(cap)s::numeric IS NULL OR usd + %(estimate)s::numeric <= %(cap)s::numeric
      RETURNING utc_day
    )
    SELECT committed.usd::float8 AS committed_usd, held.utc_day FROM committed LEFT JOIN held ON true
    """
).format(today=_TODAY, lifetime=_HOLD_LIFETIME)

_SETTLE = sql.SQL(
    """
    WITH settled AS (
      DELETE FROM llm_budget_holds WHERE hold_id = %(hold_id)s
    )
    INSERT INTO llm_budget_spent AS day (key_digest, utc_day, spent_usd)
    VALUES (%(key)s, %(utc_day)s, %(spent)s::numeric)
    ON CONFLICT (key_digest, utc_day) DO UPDATE SET spent_usd = day.spent_usd + excluded.spent_usd
    """
)


@dataclass(frozen=True)
class _Counted:
    """What _HOLD found: the count before the hold, and the day it was held on, None when it was refused."""

    committed_usd: float
    utc_day: date | None


class PgBudgetStore:
    """A BudgetStore on a connection pool. Each method is one short transaction, so no connection is held while the
    model call runs."""

    def __init__(self, pool: AsyncPool, settings: PoolSettings) -> None:
        """settings are the pool's own; the bound on a settle is derived from them."""
        self._pool = pool
        self._transaction_timeout_s = settings.transaction_timeout_s
        self._settle_bound_s = write_bound_s(settings, statements=1)

    async def hold(self, key_digest: bytes, estimate_usd: float, cap_usd: float | None) -> BudgetHold | OverCap:
        hold_id = uuid4()
        params = {
            "hold_id": hold_id,
            "key": key_digest,
            "estimate": checked_usd("estimate_usd", estimate_usd),
            "cap": cap_usd,
        }
        held: BudgetHold | None = None
        try:
            async with self._transaction() as session:
                _ = await session.run(_LOCK_KEY, {"key": key_digest})
                [counted] = await session.rows(_HOLD, params, _Counted)
                if counted.utc_day is not None:
                    held = BudgetHold(hold_id, key_digest, counted.utc_day)
        except anyio.get_cancelled_exc_class():
            # The hold was written and the cancel arrived during its COMMIT, so it may be there for a call that will
            # not be made. Where the COMMIT did not go through, there is nothing to release and this changes nothing.
            if held is not None:
                await self._release(held)
            raise
        return OverCap(counted.committed_usd) if held is None else held

    async def settle(self, hold: BudgetHold, spent_usd: float) -> None:
        """Shielded (session.finish_shielded), so a call cancelled after its request went out is still counted. Not
        retried: a connection lost during the COMMIT may have committed it, and a second one would count the cost
        twice."""
        write = partial(self._write_settled, hold, checked_usd("spent_usd", spent_usd))
        await finish_shielded(write, bound_s=self._settle_bound_s, what="the budget's count")

    async def _write_settled(self, hold: BudgetHold, spent_usd: float) -> None:
        async with self._transaction() as session:
            params = {"hold_id": hold.hold_id, "key": hold.key_digest, "utc_day": hold.utc_day, "spent": spent_usd}
            _ = await session.run(_SETTLE, params)

    async def _release(self, hold: BudgetHold) -> None:
        """Settle a hold whose call is not made. Never raises a store failure over the cancel; the hold expires."""
        try:
            await self.settle(hold, 0.0)
        except StoreError as e:
            logger.warning("a cancelled call's hold was not released (%s); it expires instead", type(e).__name__)

    @asynccontextmanager
    async def _transaction(self) -> AsyncGenerator[Session]:
        """One write transaction, in READ COMMITTED whatever the server's default. It commits when the block ends and
        rolls back when the block raises or is cancelled."""
        async with pooled(self._pool, "write") as conn:
            await begin(conn, "write")
            deadline = time.monotonic() + self._transaction_timeout_s
            session = Session(conn, mode="write", deadline=deadline, clock=time.monotonic)
            try:
                yield session
            except BaseException:
                session.abort()
                raise
            await session.commit(_nothing_to_report)


def _nothing_to_report() -> None:
    """Neither a hold nor its settle is a write that a caller could send twice."""
