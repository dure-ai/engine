"""What an Upstage call costs: the price bands, and the token counts of a call as the provider reports them or as
they are estimated. The budget that these costs are held against is in budget.py."""

from dataclasses import dataclass
from datetime import UTC, datetime

from dure_mem.ports.ledger import TokenUsage


@dataclass(frozen=True)
class PriceBand:
    """USD per 1M tokens over [start, end). None means open-ended."""

    id: str
    start: datetime | None
    end: datetime | None
    input_per_m: float
    output_per_m: float
    cached_input_per_m: float


PROMO_END = datetime(2026, 12, 16, tzinfo=UTC)  # the promotional price applies to calls before this instant
PRICES: tuple[PriceBand, ...] = (
    PriceBand("solar-mini-4-5/promo-2026-12", None, PROMO_END, 0.01, 0.04, 0.001),
    # The provider's price page may show a different list price once the promotion ends; check it then.
    PriceBand("solar-mini-4-5/list", PROMO_END, None, 0.10, 0.40, 0.01),
)


# A reported chat count above this is treated as unusable (see reported_count). It is far past what one chat call
# can use, and low enough that one bad answer charges well under a dollar against the cap.
CHAT_MAX_REPORTED_TOKENS = 1_000_000

# The embedding models bill input tokens only, and query and passage at the same price.
EMBED_PRICES: tuple[PriceBand, ...] = (PriceBand("solar-embedding-2/list", None, None, 0.02, 0.0, 0.0),)


def price_at(at: datetime, prices: tuple[PriceBand, ...] | None = None) -> PriceBand:
    """The band that covers at, from prices, or from the chat model's PRICES when prices is None. PRICES is read at
    call time, not bound as a default, so a test that replaces it is seen."""
    for band in PRICES if prices is None else prices:
        if (band.start is None or band.start <= at) and (band.end is None or at < band.end):
            return band
    raise LookupError(f"no price band covers {at.isoformat()}")


def estimated_usage(prompt: str, output_tokens: int) -> TokenUsage:
    """One input token per prompt character. A guess, not a bound: it runs high for English and near even for Korean,
    but emoji and chat-template tokens can go past it, so the actual cost can exceed a reservation made from it."""
    return TokenUsage(len(prompt), output_tokens, is_estimate=True)


def reported_chat_usage(usage: object) -> TokenUsage | None:
    """A chat response's `usage` block, or None when it is missing or any count is not reported_count's.

    A cached count that is missing or null is 0: the prompt and completion counts are still the bill. Only a cached
    count that is present and not a token count makes the block unusable.
    """
    raw: tuple[object, object, object]
    match usage:
        case {
            "prompt_tokens": object() as p,
            "completion_tokens": object() as c,
            "prompt_tokens_details": {"cached_tokens": object() as k},
        }:
            raw = (p, c, 0 if k is None else k)
        case {"prompt_tokens": object() as p, "completion_tokens": object() as c}:
            raw = (p, c, 0)
        case _:
            return None
    prompt, completion, cached = (reported_count(n, CHAT_MAX_REPORTED_TOKENS) for n in raw)
    if prompt is None or completion is None or cached is None:
        return None
    return TokenUsage(prompt, completion, cached)


def reported_count(value: object, max_tokens: int) -> int | None:
    """value as a token count the provider reported, or None when it is not an int within 0..max_tokens.

    A count past what one request can hold is a bad answer, not a bill: charged as it stands, it would hold the shared
    budget past its cap and stop every later call until restart, and past 2**31 - 1 it no longer fits the ledger's
    int4 column. The call is then charged its estimate. The bound also keeps the count within a float.
    """
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= max_tokens:
        return None
    return value


def cost_usd(band: PriceBand, usage: TokenUsage) -> float:
    uncached = max(usage.input_tokens - usage.cached_tokens, 0)
    return (
        uncached * band.input_per_m
        + usage.cached_tokens * band.cached_input_per_m
        + usage.output_tokens * band.output_per_m
    ) / 1_000_000
