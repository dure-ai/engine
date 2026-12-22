"""Usage ledger port: one row per paid model call, written by whoever implements the sink. The rows are an internal
measurement of what the calls cost, not billing."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

from dure_mem.domain.models import ScopeRef

# The same values as the purpose CHECK on llm_usage_ledger.
LedgerPurpose = Literal["extract", "judge", "embed"]


@dataclass(frozen=True)
class TokenUsage:
    """Token counts of one call. A count read from the response or estimated; never negative."""

    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    is_estimate: bool = False

    def __post_init__(self) -> None:
        if min(self.input_tokens, self.output_tokens, self.cached_tokens) < 0:
            raise ValueError(f"negative token count: {self}")


@dataclass(frozen=True)
class LedgerRow:
    """One llm_usage_ledger row: the scope the call was made for, its token counts and its cost. call_id and
    created_at are filled by Postgres.

    The prompt itself is never stored, only its keyed hash, so the row can outlive the deleted source. The hash stays
    out of the row's repr, and so out of a log line that prints the row.
    """

    scope: ScopeRef
    record_id: int | None
    model: str
    purpose: LedgerPurpose
    usage: TokenUsage
    estimated_usd: float
    price_table_id: str
    prompt_hmac: bytes = field(repr=False)


# Stores one row. A model adapter is to await it once per paid call, after the call (the sync Upstage clients take
# SyncLedgerSink until #119). The implementation finishes the row even when the request is cancelled meanwhile,
# within a bound of its own, so the adapter does not shield it again.
LedgerSink = Callable[[LedgerRow], Awaitable[None]]

# Temporary: the sink of the sync Upstage clients, which call it in a worker thread. Removed by #119, which makes
# the clients async and has them take a LedgerSink.
SyncLedgerSink = Callable[[LedgerRow], None]
