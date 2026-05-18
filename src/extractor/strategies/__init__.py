"""Strategy registry."""

from __future__ import annotations

from .base import ExtractionResult, Strategy
from .reasoned import ReasonedStrategy
from .single_shot import SingleShotStrategy

_STRATEGIES: dict[str, Strategy] = {
    SingleShotStrategy.name: SingleShotStrategy(),
    ReasonedStrategy.name: ReasonedStrategy(),
}


def get_strategy(name: str) -> Strategy:
    if name not in _STRATEGIES:
        raise KeyError(f"unknown strategy '{name}'. available: {sorted(_STRATEGIES)}")
    return _STRATEGIES[name]


def all_strategies() -> list[Strategy]:
    return list(_STRATEGIES.values())


__all__ = ["ExtractionResult", "Strategy", "get_strategy", "all_strategies"]
