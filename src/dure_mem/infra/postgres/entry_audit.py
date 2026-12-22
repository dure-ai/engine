"""The AuditPort on the Postgres store: each refused tool call is one short write transaction of its own, opened
as the refused caller, so the row stays although the call itself changes nothing."""

from dure_mem.domain.models import CallerPrincipal
from dure_mem.infra.postgres.session import finish_shielded
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.audit import AuditPort, EntryRefusal


def pg_entry_audit(store: PgStore) -> AuditPort:
    """An AuditPort that writes each row through store, shielded with its own bound (session.finish_shielded): the
    refusal has happened, so a request cancelled while its row is written still leaves the row."""

    async def record(caller: CallerPrincipal, tool: str, refusal: EntryRefusal) -> None:
        async def write() -> None:
            async with store.write_tx(caller) as uow:
                await uow.audit.add_entry_rejection(tool, refusal)

        await finish_shielded(write, what="the entry audit row")

    return record
