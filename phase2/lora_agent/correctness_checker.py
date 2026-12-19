"""Correctness result extraction for LoRA candidate evaluations."""

from __future__ import annotations

from typing import Any


class CorrectnessChecker:
    """Summarize allclose and error metrics reported by the local harness."""

    def summarize(self, payload: dict[str, Any]) -> dict[str, Any]:
        per_d = payload.get("per_d") or []
        correctness_per_d = [
            {
                "d": row.get("d"),
                "correct": bool(row.get("correct", False)),
                "max_abs_err": row.get("max_abs_err"),
                "rel_l2_err": row.get("rel_l2_err"),
            }
            for row in per_d
            if isinstance(row, dict)
        ]
        max_abs = [
            row.get("max_abs_err")
            for row in per_d
            if isinstance(row, dict) and row.get("max_abs_err") is not None
        ]
        rel_l2 = [
            row.get("rel_l2_err")
            for row in per_d
            if isinstance(row, dict) and row.get("rel_l2_err") is not None
        ]
        return {
            "correct": bool(payload.get("correct", False)),
            "all_required_d_correct": bool(payload.get("correct", False)) and bool(correctness_per_d),
            "correctness_per_d": correctness_per_d,
            "max_abs_err": max(max_abs) if max_abs else None,
            "rel_l2_err": max(rel_l2) if rel_l2 else None,
        }
