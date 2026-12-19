"""VerifierAgent for repeated measurement aggregation and reliability flags."""

from __future__ import annotations

from phase1.models.analysis import ReliabilityInfo
from phase1.utils.stats import median, relative_spread_pct, top_k_median


class VerifierAgent:
    """Compute robust aggregate values and warn about instability."""

    def verify(
        self,
        target: str,
        strategy: str,
        samples: list[float],
    ) -> tuple[float, ReliabilityInfo]:
        if not samples:
            raise ValueError("cannot verify empty sample list")

        statistic = "median"
        if "bandwidth" in strategy:
            value = top_k_median(samples)
            statistic = "top_k_median"
        else:
            value = median(samples)

        spread_pct = relative_spread_pct(samples)
        warnings: list[str] = []
        notes: list[str] = []
        if spread_pct > 15:
            confidence = "low"
            warnings.append("measurement jitter is high; rerun on a quieter GPU for a more stable estimate")
        elif spread_pct > 5:
            confidence = "medium"
        else:
            confidence = "high"

        if target == "actual_boost_clock_mhz" and spread_pct < 1.0 and len(samples) >= 3:
            notes.append("clock measurements were tightly clustered; the device may be frequency locked during probing")

        return value, ReliabilityInfo(
            statistic=statistic,
            sample_count=len(samples),
            spread_pct=spread_pct,
            confidence=confidence,
            warnings=warnings,
            notes=notes,
        )
