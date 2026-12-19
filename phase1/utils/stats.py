"""Robust statistics used by the verifier and analyzers."""

from __future__ import annotations

import statistics
from typing import Iterable


def median(values: Iterable[float]) -> float:
    numbers = list(values)
    if not numbers:
        raise ValueError("cannot compute median of empty sequence")
    return float(statistics.median(numbers))


def trimmed_mean(values: Iterable[float], proportion_to_cut: float = 0.1) -> float:
    numbers = sorted(values)
    if not numbers:
        raise ValueError("cannot compute trimmed mean of empty sequence")
    if len(numbers) < 3 or proportion_to_cut <= 0:
        return float(statistics.mean(numbers))
    trim = min(int(len(numbers) * proportion_to_cut), max(0, (len(numbers) - 1) // 2))
    trimmed = numbers[trim : len(numbers) - trim]
    return float(statistics.mean(trimmed or numbers))


def relative_spread_pct(values: Iterable[float]) -> float:
    numbers = sorted(values)
    if len(numbers) <= 1:
        return 0.0
    p50 = median(numbers)
    if p50 == 0:
        return 0.0
    p25 = numbers[max(0, int((len(numbers) - 1) * 0.25))]
    p75 = numbers[min(len(numbers) - 1, int((len(numbers) - 1) * 0.75))]
    return float(abs(p75 - p25) / abs(p50) * 100.0)


def top_k_median(values: Iterable[float], k: int = 3) -> float:
    numbers = sorted(values, reverse=True)
    if not numbers:
        raise ValueError("cannot compute top-k median of empty sequence")
    return median(numbers[: min(k, len(numbers))])
