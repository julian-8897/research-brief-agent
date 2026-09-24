from datetime import UTC, datetime

import pytest

from src.llm.pricing import estimate_token_cost, resolve_token_pricing
from src.settings import Settings


def _deepseek_settings(**overrides):
    return Settings(
        llm_provider="openai",
        openai_base_url="https://api.deepseek.com",
        openai_model="deepseek-flash",
        **overrides,
    )


def test_deepseek_flash_uses_official_offpeak_tariff():
    pricing = resolve_token_pricing(
        _deepseek_settings(), "deepseek-flash", at=datetime(2026, 9, 27, 12, tzinfo=UTC)
    )

    assert pricing.input_per_1k == pytest.approx(0.00015)
    assert pricing.cached_input_per_1k == pytest.approx(0.000003)
    assert pricing.output_per_1k == pytest.approx(0.0006)
    assert pricing.source == "deepseek_official_2026-09-24_offpeak"
    assert estimate_token_cost(
        pricing,
        input_tokens=1_000_000,
        output_tokens=100_000,
        cache_hit_input_tokens=900_000,
        cache_miss_input_tokens=100_000,
    ) == pytest.approx(0.0777)


def test_deepseek_legacy_alias_uses_flash_peak_tariff():
    pricing = resolve_token_pricing(
        _deepseek_settings(),
        "deepseek-v4-flash",
        at=datetime(2026, 9, 24, 7, tzinfo=UTC),
    )
    assert pricing.input_per_1k == pytest.approx(0.0003)
    assert pricing.cached_input_per_1k == pytest.approx(0.000006)
    assert pricing.output_per_1k == pytest.approx(0.0012)
    assert pricing.source == "deepseek_official_2026-09-24_peak"


def test_manual_input_override_also_applies_to_cached_input_by_default():
    pricing = resolve_token_pricing(
        _deepseek_settings(estimated_input_token_cost_per_1k=0.5),
        "deepseek-flash",
        at=datetime(2026, 9, 27, 12, tzinfo=UTC),
    )

    assert pricing.input_per_1k == 0.5
    assert pricing.cached_input_per_1k == 0.5
    assert pricing.output_per_1k == pytest.approx(0.0006)
    assert pricing.source == "environment_override"


def test_unknown_endpoint_uses_generic_fallback():
    settings = Settings(
        llm_provider="openai",
        openai_base_url="https://gateway.example/v1",
        openai_model="custom",
    )

    pricing = resolve_token_pricing(settings, "custom")

    assert pricing.source == "generic_fallback"
    assert estimate_token_cost(
        pricing,
        input_tokens=1_000,
        output_tokens=1_000,
    ) == pytest.approx(0.018)
