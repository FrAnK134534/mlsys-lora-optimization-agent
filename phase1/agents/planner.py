"""PlannerAgent for routing targets to profiling or benchmark strategies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from phase1.models.task_spec import PlannedTarget, TaskSpec


class PlannerAgent:
    """Resolve each requested target into an execution route and strategy."""

    def __init__(self, config_path: Path, logger=None) -> None:
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.logger = logger

    def plan(self, task_spec: TaskSpec) -> list[PlannedTarget]:
        has_run_field = bool(task_spec.run)
        planned = [self._plan_target(target, has_run_field=has_run_field) for target in task_spec.targets]
        if self.logger:
            self.logger.log("planning_complete", plans=planned)
        return planned

    def _plan_target(self, target: str, *, has_run_field: bool) -> PlannedTarget:
        normalized_target = self._normalize_target(target)
        semantic_target = self._semantic_target(normalized_target)
        routing_base = {
            "raw_target": target,
            "normalized_target": normalized_target,
            "semantic_target": semantic_target,
            "has_run_field": has_run_field,
            "profiling_allowed": has_run_field,
        }
        exact_targets = self.config.get("exact_targets", {})
        if target in exact_targets:
            config = dict(exact_targets[target])
            route = config.pop("route")
            strategy = config.pop("strategy")
            if route == "profiling" and not has_run_field:
                return self._benchmark_fallback(
                    target,
                    normalized_target,
                    semantic_target,
                    has_run_field=has_run_field,
                    routing_path="exact_profiling_blocked_no_run",
                    why_not_profiling="target matched a profiling route but target_spec.json has no run field",
                )
            config.update(
                self._routing_metadata(
                    routing_base,
                    routing_path="exact_target",
                    selected_strategy=strategy,
                    fallback_used=False,
                )
            )
            return PlannedTarget(
                target=target,
                route=route,
                strategy=strategy,
                config=config,
            )

        prefix_targets = self.config.get("prefix_targets", {})
        for prefix, spec in prefix_targets.items():
            if target.startswith(prefix):
                config = dict(spec)
                route = config.pop("route")
                strategy = config.pop("strategy")
                if route == "profiling" and not has_run_field:
                    return self._benchmark_fallback(
                        target,
                        normalized_target,
                        semantic_target,
                        has_run_field=has_run_field,
                        routing_path="prefix_profiling_blocked_no_run",
                        why_not_profiling="prefix matched a profiling route but target_spec.json has no run field",
                    )
                config.update(
                    self._routing_metadata(
                        routing_base,
                        routing_path=f"prefix:{prefix}",
                        selected_strategy=strategy,
                        fallback_used=False,
                    )
                )
                return PlannedTarget(
                    target=target,
                    route=route,
                    strategy=strategy,
                    config=config,
                )

        if "profile" in target or "bottleneck" in target:
            if not has_run_field:
                return self._benchmark_fallback(
                    target,
                    normalized_target,
                    semantic_target,
                    has_run_field=has_run_field,
                    routing_path="profile_keyword_blocked_no_run",
                    why_not_profiling="profile-like target cannot use profiling without a run executable",
                )
            strategy = "operator_profile"
            config = {
                "metric_set": "roofline_core",
                "mock_output": "phase1/mocks/sample_ncu/sample_profile.csv",
            }
            config.update(
                self._routing_metadata(
                    routing_base,
                    routing_path="profile_keyword",
                    selected_strategy=strategy,
                    fallback_used=False,
                )
            )
            return PlannedTarget(
                target=target,
                route="profiling",
                strategy=strategy,
                config=config,
            )

        if "__" in target:
            if not has_run_field:
                return self._benchmark_fallback(
                    target,
                    normalized_target,
                    semantic_target,
                    has_run_field=has_run_field,
                    routing_path="metric_like_benchmark_fallback_no_run",
                    why_not_profiling="metric-like target cannot use ncu profiling because target_spec.json has no run field",
                )
            strategy = "raw_metric_profile"
            config = {
                "metric_set": target,
                "metric_name": target,
                "mock_output": "phase1/mocks/sample_ncu/sample_profile.csv",
            }
            config.update(
                self._routing_metadata(
                    routing_base,
                    routing_path="metric_like_raw_profile",
                    selected_strategy=strategy,
                    fallback_used=False,
                )
            )
            return PlannedTarget(
                target=target,
                route="profiling",
                strategy=strategy,
                config=config,
            )

        return self._benchmark_fallback(
            target,
            normalized_target,
            semantic_target,
            has_run_field=has_run_field,
            routing_path="generic_unknown_benchmark_fallback",
            why_not_profiling="target has no exact profiling route; generic hardware probing is safer",
        )

    def _normalize_target(self, target: str) -> str:
        normalized = target.strip()
        aliases = {
            "launch__sm_count": "sm_count_estimate",
            "dram__bytes_read.sum.per_second": "dram_read_bandwidth",
            "dram__bytes_write.sum.per_second": "dram_write_bandwidth",
            "dram__bytes.sum.per_second": "dram_total_bandwidth",
        }
        return aliases.get(normalized, normalized)

    def _semantic_target(self, normalized_target: str) -> str:
        lowered = normalized_target.lower()
        if "sm_count" in lowered or "launch" in lowered:
            return "sm_count_estimate"
        if "bytes_read" in lowered or "read_bandwidth" in lowered:
            return "dram_read_bandwidth"
        if "bytes_write" in lowered or "write_bandwidth" in lowered:
            return "dram_write_bandwidth"
        if "dram" in lowered or "throughput" in lowered or "bandwidth" in lowered:
            return "bandwidth"
        if "latency" in lowered:
            return "latency"
        if "clock" in lowered or "mhz" in lowered or "freq" in lowered:
            return "clock"
        if "bank" in lowered and "conflict" in lowered:
            return "bank_conflict"
        if "l2" in lowered or "cache" in lowered:
            return "cache_capacity"
        return "generic_hardware_metric"

    def _strategy_for_semantic_target(self, semantic_target: str) -> str:
        return {
            "sm_count_estimate": "launch_sm_count_probe",
            "dram_read_bandwidth": "dram_bytes_read_per_second_probe",
            "dram_write_bandwidth": "dram_bytes_write_per_second_probe",
            "dram_total_bandwidth": "dram_bytes_total_per_second_probe",
            "bandwidth": "global_bandwidth_probe",
            "latency": "pointer_chasing_latency",
            "clock": "sustained_clock_probe",
            "bank_conflict": "shared_bank_conflict_probe",
            "cache_capacity": "l2_cache_size_sweep",
        }.get(semantic_target, "generic_hardware_metric_probe")

    def _benchmark_fallback(
        self,
        target: str,
        normalized_target: str,
        semantic_target: str,
        *,
        has_run_field: bool,
        routing_path: str,
        why_not_profiling: str,
    ) -> PlannedTarget:
        strategy = self._strategy_for_semantic_target(semantic_target)
        config = self._routing_metadata(
            {
                "raw_target": target,
                "normalized_target": normalized_target,
                "semantic_target": semantic_target,
                "has_run_field": has_run_field,
                "profiling_allowed": has_run_field,
            },
            routing_path=routing_path,
            selected_strategy=strategy,
            fallback_used=True,
            why_not_profiling=why_not_profiling,
        )
        return PlannedTarget(
            target=target,
            route="benchmark",
            strategy=strategy,
            config=config,
        )

    def _routing_metadata(
        self,
        base: dict[str, Any],
        *,
        routing_path: str,
        selected_strategy: str,
        fallback_used: bool,
        why_not_profiling: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            **base,
            "routing_path": routing_path,
            "selected_strategy": selected_strategy,
            "fallback_used": fallback_used,
        }
        if why_not_profiling:
            payload["why_not_profiling"] = why_not_profiling
        return {
            "routing": payload,
            **payload,
        }
