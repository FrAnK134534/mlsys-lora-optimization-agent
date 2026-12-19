"""Best-so-far selection for generated LoRA candidates."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class BestRecord:
    candidate_id: str
    source_path: Path
    median_ms: float | None
    speedup: float | None
    strategy: str


@dataclass(frozen=True)
class PromotionDecision:
    promoted: bool
    reject_reason: str | None
    aggregate_score: float | None


class BestManager:
    """Promote only verified candidates that improve measured runtime."""

    def __init__(self, optimized_path: Path, *, min_improvement_fraction: float = 0.005) -> None:
        self.optimized_path = optimized_path
        self.best: BestRecord | None = None
        self.min_improvement_fraction = min_improvement_fraction

    def initialize(self, source_path: Path, *, median_ms: float | None, speedup: float | None) -> None:
        self.best = BestRecord(
            candidate_id="optimized_lora_initial",
            source_path=source_path,
            median_ms=median_ms,
            speedup=speedup,
            strategy="aten_baseline",
        )

    def maybe_promote(
        self,
        *,
        candidate_id: str,
        strategy: str,
        source_path: Path,
        result: dict[str, Any],
        harness_status: str,
    ) -> PromotionDecision:
        if harness_status != "ok":
            return PromotionDecision(False, f"compile_or_harness_status_{harness_status}", None)
        per_d = result.get("per_d") or []
        if not per_d:
            return PromotionDecision(False, "missing_per_d_correctness_results", None)
        failed_d = [
            row.get("d")
            for row in per_d
            if isinstance(row, dict) and not bool(row.get("correct", False))
        ]
        if failed_d or not result.get("correct", False):
            return PromotionDecision(False, f"correctness_failed_for_d={failed_d}", None)
        median_ms = result.get("median_ms")
        if median_ms is None:
            return PromotionDecision(False, "missing_candidate_median_runtime", None)
        aggregate_score = result.get("speedup_vs_reference")
        if self.best is not None and self.best.median_ms is not None:
            required_ms = self.best.median_ms * (1.0 - self.min_improvement_fraction)
            if median_ms > required_ms:
                return PromotionDecision(
                    False,
                    (
                        f"not_faster_than_current_best_with_margin:"
                        f"{median_ms:.6f}>{required_ms:.6f}"
                    ),
                    aggregate_score,
                )

        shutil.copyfile(source_path, self.optimized_path)
        self.best = BestRecord(
            candidate_id=candidate_id,
            source_path=source_path,
            median_ms=float(median_ms),
            speedup=result.get("speedup_vs_reference"),
            strategy=strategy,
        )
        return PromotionDecision(True, None, aggregate_score)
