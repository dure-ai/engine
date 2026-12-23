"""Usage ledger port: one row per paid model call, written by whoever implements the sink. The rows are an internal
measurement of what the calls cost, not billing."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

from dure_mem.domain.models import ScopeRef

# What a chat call is made for. A prompt names one of these. It is declared here and not in ports/llm.py, which
# imports this module for TokenUsage: the ledger purposes below are built from it, and the other way would be a cycle.
ChatPurpose = Literal["extract", "judge"]
# What any paid call is made for: the same values as the purpose CHECK on llm_usage_ledger. A Literal that holds
# another flattens, so get_args gives the three values; a union of the two Literals would give the two Literals.
LedgerPurpose = Literal[ChatPurpose, "embed"]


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


# Stores one row. A model adapter awaits it once per paid call, after the call. The implementation finishes the row
# even when the request is cancelled meanwhile, within a bound of its own, so the adapter does not shield it again.
LedgerSink = Callable[[LedgerRow], Awaitable[None]]
