"""ProfilingAgent for ncu-driven operator diagnosis."""

from __future__ import annotations

from pathlib import Path

from phase1.agents.metric_analyzer import MetricAnalyzer
from phase1.models.analysis import ExecutionContext, TargetResult
from phase1.models.task_spec import PlannedTarget, TaskSpec
from phase1.runners.ncu_runner import NcuRunner


class ProfilingAgent:
    """Execute the profiling path and convert traces into structured analysis."""

    def __init__(self, ncu_runner: NcuRunner, analyzer: MetricAnalyzer, logger=None) -> None:
        self.ncu_runner = ncu_runner
        self.analyzer = analyzer
        self.logger = logger
        self._cache: dict[tuple[str, str], tuple[dict[str, float], str, bool]] = {}

    def run(self, task_spec: TaskSpec, plan: PlannedTarget, context: ExecutionContext) -> TargetResult:
        cache_key = (task_spec.run or "", plan.config["metric_set"])
        if cache_key in self._cache:
            metrics, trace_file, used_mock = self._cache[cache_key]
        else:
            trace_file = context.output_paths.traces_dir / f"{self._safe_name(plan.target)}_ncu.csv"
            stderr_file = context.output_paths.logs_dir / f"{self._safe_name(plan.target)}_ncu.stderr.log"
            mock_trace = context.repo_root / str(plan.config["mock_output"])
            report, used_mock = self.ncu_runner.run(
                run_command=task_spec.run or "",
                metric_set=str(plan.config["metric_set"]),
                trace_path=trace_file,
                stderr_path=stderr_file,
                context=context,
                mock_trace=mock_trace,
            )
            metrics = report.metrics
            self._cache[cache_key] = (metrics, str(trace_file), used_mock)

        if plan.strategy == "raw_metric_profile":
            metric_name = str(plan.config["metric_name"])
            if metric_name not in metrics:
                raise ValueError(f"requested profiler metric `{metric_name}` was not present in the ncu trace")
            notes = ["raw profiler metric was returned directly from the parsed ncu report"]
            if used_mock:
                notes.append("mock ncu trace was used instead of a live profiler run")
            result = TargetResult(
                target=plan.target,
                route=plan.route,
                strategy=plan.strategy,
                value=metrics[metric_name],
                status="success",
                mode="live_profile" if not used_mock else "mock_profile",
                confidence="medium" if not used_mock else "low",
                warnings=[],
                notes=notes,
                evidence={
                    **self._routing_evidence(plan),
                    "metric_name": metric_name,
                    "trace_file": str(trace_file),
                    "used_mock": used_mock,
                    "available_metrics": list(metrics.keys()),
                },
            )
            if self.logger:
                self.logger.log("profiling_complete", result=result)
            return result

        analysis = self.analyzer.analyze(metrics)
        value = {
            "classification": analysis.classification,
            "primary_bottleneck": analysis.primary_bottleneck,
        }
        notes = list(analysis.notes)
        if used_mock:
            notes.append("mock ncu trace was used instead of a live profiler run")
        result = TargetResult(
            target=plan.target,
            route=plan.route,
            strategy=plan.strategy,
            value=value,
            status="success",
            mode="live_profile" if not used_mock else "mock_profile",
            confidence="medium" if not used_mock else "low",
            warnings=analysis.warnings,
            notes=notes,
            evidence={
                **self._routing_evidence(plan),
                "supporting_metrics": analysis.supporting_metrics,
                "rule_hits": analysis.rule_hits,
                "trace_file": str(trace_file),
                "used_mock": used_mock,
            },
        )
        if self.logger:
            self.logger.log("profiling_complete", result=result)
        return result

    def _safe_name(self, target: str) -> str:
        return target.replace("/", "_").replace(":", "_")

    def _routing_evidence(self, plan: PlannedTarget) -> dict[str, object]:
        routing = dict(plan.config.get("routing", {}))
        return {
            "raw_target": routing.get("raw_target", plan.target),
            "normalized_target": routing.get("normalized_target", plan.target),
            "semantic_target": routing.get("semantic_target"),
            "routing_path": routing.get("routing_path"),
            "profiling_allowed": routing.get("profiling_allowed"),
            "has_run_field": routing.get("has_run_field"),
            "selected_strategy": routing.get("selected_strategy", plan.strategy),
            "fallback_used": routing.get("fallback_used", False),
            "why_not_profiling": routing.get("why_not_profiling"),
        }
