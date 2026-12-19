"""Benchmark result extraction for LoRA candidate evaluations."""

from __future__ import annotations

import statistics
from typing import Any


class BenchmarkRunner:
    """Summarize median latency and reference speedup reported by the harness."""

    def summarize(self, payload: dict[str, Any]) -> dict[str, Any]:
        per_d = payload.get("per_d") or []
        runtime_per_d = [
            {
                "d": row.get("d"),
                "candidate_ms": row.get("candidate_ms"),
                "baseline_ms": row.get("reference_ms"),
                "speedup_vs_reference": row.get("speedup_vs_reference"),
            }
            for row in per_d
            if isinstance(row, dict)
        ]
        speedups = [
            row["speedup_vs_reference"]
            for row in runtime_per_d
            if row.get("speedup_vs_reference") is not None
        ]
        return {
            "median_ms": payload.get("median_ms"),
            "speedup_vs_reference": payload.get("speedup_vs_reference"),
            "aggregate_score": float(statistics.median(speedups)) if speedups else payload.get("speedup_vs_reference"),
            "d_values": payload.get("d_values"),
            "runtime_per_d": runtime_per_d,
        }
