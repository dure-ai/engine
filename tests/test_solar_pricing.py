"""Solar price bands and token counts."""

from datetime import UTC, datetime

import pytest

from dure_mem.infra.upstage.pricing import PRICES, cost_usd, estimated_usage, price_at
from dure_mem.ports.ledger import TokenUsage


def test_price_band_switches_at_the_end_of_the_promotion():
    assert price_at(datetime(2026, 12, 15, 23, 59, tzinfo=UTC), PRICES).id == "solar-mini-4-5/promo-2026-12"
    assert price_at(datetime(2026, 12, 16, 0, 0, tzinfo=UTC), PRICES).id == "solar-mini-4-5/list"


def test_list_price_cost():
    assert cost_usd(PRICES[1], TokenUsage(1_000_000, 1_000_000)) == pytest.approx(0.50)


def test_usage_cannot_hold_a_negative_count():
    with pytest.raises(ValueError):
        TokenUsage(-1, 0)


def test_an_estimate_counts_one_token_per_prompt_character_and_takes_the_output_tokens_as_given():
    assert estimated_usage("한글 ab", 7) == TokenUsage(5, 7, is_estimate=True)
