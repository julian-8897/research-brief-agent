from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, time
from urllib.parse import urlparse

from src.settings import Settings


@dataclass(frozen=True)
class TokenPricing:
    input_per_1k: float
    cached_input_per_1k: float
    output_per_1k: float
    source: str


_GENERIC_PRICING = TokenPricing(
    input_per_1k=0.003,
    cached_input_per_1k=0.003,
    output_per_1k=0.015,
    source="generic_fallback",
)

_DEEPSEEK_RATES_PER_MILLION = {
    "deepseek-flash": ((0.15, 0.003, 0.6), (0.3, 0.006, 1.2)),
    "deepseek-v4-pro": ((0.66, 0.022, 1.98), (1.32, 0.044, 3.96)),
}


def resolve_token_pricing(
    settings: Settings, model: str | None, *, at: datetime | None = None
) -> TokenPricing:
    pricing = _provider_pricing(settings, model, at=at) or _GENERIC_PRICING
    input_rate = settings.estimated_input_token_cost_per_1k
    cached_rate = settings.estimated_cached_input_token_cost_per_1k
    output_rate = settings.estimated_output_token_cost_per_1k
    if input_rate is None and cached_rate is None and output_rate is None:
        return pricing
    return TokenPricing(
        input_per_1k=pricing.input_per_1k if input_rate is None else input_rate,
        cached_input_per_1k=(
            pricing.cached_input_per_1k
            if cached_rate is None and input_rate is None
            else input_rate
            if cached_rate is None
            else cached_rate
        ),
        output_per_1k=pricing.output_per_1k if output_rate is None else output_rate,
        source="environment_override",
    )


def estimate_token_cost(
    pricing: TokenPricing,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_hit_input_tokens: int = 0,
    cache_miss_input_tokens: int = 0,
) -> float:
    cache_hit = max(0, min(cache_hit_input_tokens, input_tokens))
    cache_miss = max(0, cache_miss_input_tokens)
    accounted = cache_hit + cache_miss
    if accounted < input_tokens:
        cache_miss += input_tokens - accounted
    elif accounted > input_tokens:
        cache_miss = max(0, input_tokens - cache_hit)
    return (
        cache_hit / 1000 * pricing.cached_input_per_1k
        + cache_miss / 1000 * pricing.input_per_1k
        + max(0, output_tokens) / 1000 * pricing.output_per_1k
    )


def _provider_pricing(
    settings: Settings, model: str | None, *, at: datetime | None = None
) -> TokenPricing | None:
    if settings.llm_provider.casefold() != "openai" or not settings.openai_base_url:
        return None
    hostname = urlparse(settings.openai_base_url).hostname or ""
    if hostname != "deepseek.com" and not hostname.endswith(".deepseek.com"):
        return None
    name = (model or settings.openai_model).casefold()
    if name == "deepseek-v4-flash":
        name = "deepseek-flash"
    rates = _DEEPSEEK_RATES_PER_MILLION.get(name)
    if rates is None:
        return None
    instant = at or datetime.now(UTC)
    if instant.tzinfo is None:
        raise ValueError("pricing timestamp must include a timezone")
    instant = instant.astimezone(UTC)
    peak = instant.weekday() < 5 and (
        time(1) <= instant.time() < time(4) or time(6) <= instant.time() < time(10)
    )
    input_rate, cached_rate, output_rate = rates[1 if peak else 0]
    return TokenPricing(
        input_per_1k=input_rate / 1000,
        cached_input_per_1k=cached_rate / 1000,
        output_per_1k=output_rate / 1000,
        source=f"deepseek_official_2026-09-24_{'peak' if peak else 'offpeak'}",
    )
