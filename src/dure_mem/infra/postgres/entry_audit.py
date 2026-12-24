"""The AuditPort on the Postgres store: each refused tool call is one short write transaction of its own, opened
as the refused caller, so the row stays although the call itself changes nothing."""

import logging
from functools import partial

import anyio

from dure_mem.config import PoolSettings
from dure_mem.domain.models import CallerPrincipal
from dure_mem.errors import StoreError
from dure_mem.infra.postgres.session import finish_shielded, write_bound_s
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.audit import AuditPort, EntryRefusal

logger = logging.getLogger(__name__)


def pg_entry_audit(store: PgStore, settings: PoolSettings) -> AuditPort:
    """An AuditPort that writes each row through store, shielded with a bound derived from the pool's settings
    (session.write_bound_s, one statement): the refusal has happened, so a request cancelled while its row is written
    still leaves the row. A row that cannot be written is logged with the refusal it records, and its StoreError
    leaves to the entry, which keeps the call refused. A cancel that leaves the write (for example the write ran out
    of its bound in a request already cancelled, session.finish_shielded) is logged as lost the same way, and the
    cancel goes on. That line says the row may be there: a COMMIT under way when the bound ran out may have gone
    through."""
    bound_s = write_bound_s(settings, statements=1)

    async def record(caller: CallerPrincipal, tool: str, refusal: EntryRefusal) -> None:
        try:
            await finish_shielded(partial(_add_row, store, caller, tool, refusal), bound_s=bound_s, what="the entry audit row")
        except StoreError as e:
            _log_lost(caller, tool, refusal, f"{type(e).__name__}, sqlstate {e.sqlstate}")
            raise
        except anyio.get_cancelled_exc_class():
            _log_lost(caller, tool, refusal, "cancelled before the write was confirmed; the row may be there")
            raise

    return record


def _log_lost(caller: CallerPrincipal, tool: str, refusal: EntryRefusal, why: str) -> None:
    """Log the refusal whose audit row was not written: who was refused what, and why the row is lost."""
    logger.error(
        "entry audit row lost: tool=%s org=%s principal=%s result=%s (%s)",
        tool,
        caller.org_id,
        caller.principal_id,
        refusal.result,
        why,
    )


async def _add_row(store: PgStore, caller: CallerPrincipal, tool: str, refusal: EntryRefusal) -> None:
    async with store.write_tx(caller) as uow:
        await uow.audit.add_entry_rejection(tool, refusal)
