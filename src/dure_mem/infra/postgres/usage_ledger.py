"""The ledger sink on Postgres: each paid model call's row is inserted into llm_usage_ledger in a short transaction of
its own.

It is not a unit of work bound to a caller. The model adapters write the row after the call, with no transaction
open and no caller in hand; the row names its own org and scope, which the adapter took from the scope the call was
made for. It inserts and reads nothing back, so there is no scope filter to apply.
"""

import logging
import math
from collections.abc import Mapping
from functools import partial

import psycopg
from psycopg import sql

from dure_mem.config import PoolSettings
from dure_mem.errors import StoreError
from dure_mem.infra.postgres.pool import AsyncPool
from dure_mem.infra.postgres.session import finish_shielded, pooled, write_bound_s
from dure_mem.ports.ledger import LedgerRow, LedgerSink

logger = logging.getLogger(__name__)

# The columns the sink fills, written once: the INSERT is built from them, and _params must give each one.
COLUMNS = (
    "org_id",
    "scope_type",
    "owner_id",
    "record_id",
    "model",
    "purpose",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "estimated_usd",
    "usd_is_estimate",
    "price_table_id",
    "prompt_hmac",
)

_INSERT = sql.SQL("INSERT INTO llm_usage_ledger ({columns}) VALUES ({values})").format(
    columns=sql.SQL(", ").join(map(sql.Identifier, COLUMNS)),
    values=sql.SQL(", ").join(map(sql.Placeholder, COLUMNS)),
)


def ledger_params(row: LedgerRow) -> Mapping[str, object]:
    """The INSERT's parameters for row: one per column, read from the scope and the token counts it carries."""
    return {
        "org_id": row.scope.org_id,
        "scope_type": row.scope.scope_type,
        "owner_id": row.scope.owner_id,
        "record_id": row.record_id,
        "model": row.model,
        "purpose": row.purpose,
        "input_tokens": row.usage.input_tokens,
        "output_tokens": row.usage.output_tokens,
        "cached_tokens": row.usage.cached_tokens,
        "estimated_usd": row.estimated_usd,
        "usd_is_estimate": row.usage.is_estimate,
        "price_table_id": row.price_table_id,
        "prompt_hmac": row.prompt_hmac,
    }


def pg_ledger_sink(pool: AsyncPool, settings: PoolSettings) -> LedgerSink:
    """A LedgerSink that inserts each row on a connection from pool and commits it before returning.

    The call the row records has already been paid for, so the write runs shielded (session.finish_shielded): a
    request cancelled meanwhile still leaves the row. Its bound is derived from settings, the pool's settings, with
    room for two whole statements (the insert and the insert again without the record), so a slow but healthy insert
    is kept, a stalled database cannot hold the request without limit, and a pool, lock or statement timeout inside
    the write ends as itself.

    Raises ValueError, before taking a connection, for a cost that is not finite: Postgres would store NaN in the
    numeric column, and the CHECK that the cost is not negative passes it. A database failure leaves as a
    StoreError that does not repeat the row. A failed write is not retried: a connection lost during the commit may
    have committed it, and a second insert would count the call twice. The one exception is a row whose raw record
    is gone or being deleted: the INSERT itself refuses it on the record's foreign key, before anything can commit,
    and it is written once more without the record, as ON DELETE SET NULL would have left it, with a warning naming
    the record. A lock wait that times out is treated the same way, as the lock cannot be told apart, so a row can
    lose its record_id although the record stays; its cost is kept either way.
    """

    bound_s = write_bound_s(settings, statements=2)

    async def write(row: LedgerRow) -> None:
        # Checked here and not in LedgerRow: a row that refused itself would fail inside the adapter, before the
        # adapter's guard around the sink, and the answer the caller already paid for would be lost.
        if not math.isfinite(row.estimated_usd):
            raise ValueError(f"estimated_usd must be finite, got {row.estimated_usd!r}")
        try:
            await finish_shielded(partial(_insert, pool, row), bound_s=bound_s, what="the ledger row")
        except StoreError as e:
            # The driver's message can repeat the row, HMAC included, so no driver error stays in the chain for a
            # handler that walks it, such as an error reporter. The traceback's frames still hold the row as a local:
            # a reporter that records frame locals would see it.
            e.__cause__ = e.__context__ = None
            raise

    return write


# The foreign key from a ledger row to its raw record, the only refusal that the insert without the record answers.
_RECORD_FKEY = "llm_usage_ledger_record_id_fkey"


async def _insert(pool: AsyncPool, row: LedgerRow) -> None:
    # pooled turns a driver error into a StoreError whose message keeps only its class and sqlstate.
    params = ledger_params(row)
    async with pooled(pool, "write") as conn:
        try:
            async with conn.transaction():
                _ = await conn.execute(_INSERT, params)
        except (psycopg.errors.ForeignKeyViolation, psycopg.errors.LockNotAvailable) as e:
            if not _record_may_be_gone(e, row):
                raise
            _log_without_record(row, e)
            async with conn.transaction():
                _ = await conn.execute(_INSERT, {**params, "record_id": None})


def _record_may_be_gone(error: psycopg.Error, row: LedgerRow) -> bool:
    """Whether the insert refused row because its raw record is gone or being deleted, so it may go in without it.

    23503 on the record's foreign key: the record was deleted while the call ran. 55P03 after lock_timeout: a delete
    of it may still hold its row lock. 55P03 does not name the lock, so it may also be another table's lock, such as
    a migration's on raw_records; a lock on llm_usage_ledger itself refuses the second insert too. Neither error can
    come from the commit, so nothing was written. A row with no record has nothing to drop."""
    if row.record_id is None:
        return False
    if isinstance(error, psycopg.errors.ForeignKeyViolation):
        return error.diag.constraint_name == _RECORD_FKEY
    return True


def _log_without_record(row: LedgerRow, error: psycopg.Error) -> None:
    # The cost is kept; the link to the record is not, so say which call lost it. Never the HMAC.
    logger.warning(
        # %r for the model: it is the provider's string, so a newline in it must not start a second log line.
        "ledger row written without its record: record_id=%s model=%r purpose=%s (%s, sqlstate %s)",
        row.record_id,
        row.model,
        row.purpose,
        type(error).__name__,
        error.sqlstate,
    )
