"""ReportAgent for results.json and summary.json generation."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from numbers import Number

from phase1.models.analysis import EnvironmentReport, ExecutionContext, TargetResult


class ReportAgent:
    """Materialize concise and rich outputs for evaluation and inspection."""

    def __init__(self, logger=None) -> None:
        self.logger = logger

    def write(self, results: list[TargetResult], context: ExecutionContext) -> None:
        results = self._normalize_results(results)
        result_payload = {result.target: result.value for result in results}
        warnings = self._collect_warnings(results, context)
        summary_payload = {
            "metadata": self._metadata_block(
                context,
                status="ok",
                target_modes=[result.mode for result in results],
            ),
            "environment_summary": self._serialize_environment(context.environment_report),
            "warnings": warnings,
            "targets": [self._serialize_result(result) for result in results],
        }
        for result in results:
            intermediate_path = (
                context.output_paths.intermediate_dir / f"{self._safe_name(result.target)}.json"
            )
            intermediate_path.write_text(
                json.dumps(self._serialize_result(result), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        context.output_paths.results_json.write_text(
            json.dumps(result_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        context.output_paths.summary_json.write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if self.logger:
            self.logger.log(
                "reports_written",
                results_json=context.output_paths.results_json,
                summary_json=context.output_paths.summary_json,
            )
        if context.output_paths.final_report_path is not None:
            context.output_paths.final_report_path.parent.mkdir(parents=True, exist_ok=True)
            context.output_paths.final_report_path.write_text(
                json.dumps(self._build_final_report(results, context), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if self.logger:
                self.logger.log(
                    "final_report_written",
                    final_report=context.output_paths.final_report_path,
                )

    def write_failure(
        self,
        *,
        error_message: str,
        context: ExecutionContext | None,
        input_spec_path: str | None,
    ) -> None:
        if context is None or context.output_paths.final_report_path is None:
            return
        payload = {
            "status": "error",
            "message": error_message,
            "metadata": self._metadata_block(context, status="error", target_modes=None),
            "environment_summary": self._serialize_environment(context.environment_report),
            "input_spec_path": input_spec_path,
            "results": {},
            "targets": [],
            "warnings": list(context.environment_report.warnings) if context.environment_report else [],
            "artifacts": self._artifact_block(context),
        }
        context.output_paths.results_json.write_text(
            json.dumps({}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        context.output_paths.summary_json.write_text(
            json.dumps(
                {
                    "metadata": payload["metadata"],
                    "environment_summary": payload["environment_summary"],
                    "warnings": payload["warnings"],
                    "targets": [],
                    "status": "error",
                    "message": error_message,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        context.output_paths.final_report_path.parent.mkdir(parents=True, exist_ok=True)
        context.output_paths.final_report_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _serialize_result(self, result: TargetResult) -> dict[str, object]:
        payload = asdict(result)
        if payload.get("reliability") is None:
            payload.pop("reliability", None)
        return payload

    def _normalize_results(self, results: list[TargetResult]) -> list[TargetResult]:
        normalized = [self._clone_result(result) for result in results]
        self._normalize_frequency_units(normalized)
        self._annotate_proxy_targets(normalized)
        self._apply_bandwidth_consistency_guard(normalized)
        return normalized

    def _clone_result(self, result: TargetResult) -> TargetResult:
        return replace(
            result,
            warnings=list(result.warnings),
            notes=list(result.notes),
            evidence=dict(result.evidence),
        )

    def _normalize_frequency_units(self, results: list[TargetResult]) -> None:
        for result in results:
            if result.target not in {
                "device__attribute_max_gpu_frequency_khz",
                "device__attribute_max_mem_frequency_khz",
            }:
                continue
            if isinstance(result.value, Number) and (result.unit or "").lower() == "mhz":
                result.value = round(float(result.value) * 1000.0, 3)
            result.unit = "khz"
            result.evidence["unit_normalized_for_target"] = True

    def _annotate_proxy_targets(self, results: list[TargetResult]) -> None:
        for result in results:
            if result.target == "device__attribute_max_mem_frequency_khz":
                result.status = "degraded"
                result.confidence = "low"
                self._append_unique(
                    result.notes,
                    "This target is reported as a proxy derived from an SM-side sustained-clock benchmark rather than a direct memory-clock measurement.",
                )
                self._append_unique(
                    result.warnings,
                    "reported value is a proxy for memory-side frequency behavior, not a direct measurement of max memory clock",
                )
                result.evidence["semantic_alignment"] = "proxy_memory_frequency_from_sm_clock_probe"
                continue

            if result.target in {
                "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
                "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            }:
                result.status = "degraded"
                if result.confidence == "high":
                    result.confidence = "medium"
                self._append_unique(
                    result.notes,
                    "This benchmark reports a bandwidth proxy rather than the direct ncu pct-of-peak metric named by the target.",
                )
                self._append_unique(
                    result.warnings,
                    "reported value is a benchmark bandwidth proxy, not a direct percentage-of-peak profiler metric",
                )
                result.evidence["semantic_alignment"] = "bandwidth_proxy_for_pct_metric"
                continue

            if result.target == "device__attribute_fb_bus_width":
                result.status = "degraded"
                result.confidence = "low"
                self._append_unique(
                    result.notes,
                    "This value is an inferred estimate derived from prior bandwidth and frequency targets, not a direct hardware attribute read.",
                )
                result.evidence["semantic_alignment"] = "inferred_bus_width_estimate"

    def _apply_bandwidth_consistency_guard(self, results: list[TargetResult]) -> None:
        by_target = {result.target: result for result in results}
        read_result = by_target.get("dram__bytes_read.sum.per_second")
        write_result = by_target.get("dram__bytes_write.sum.per_second")
        if read_result is None or write_result is None:
            return
        if not isinstance(read_result.value, Number) or not isinstance(write_result.value, Number):
            return

        read_value = float(read_result.value)
        write_value = float(write_result.value)
        if read_value <= 0 or write_value <= 0:
            return

        ratio = max(read_value, write_value) / max(min(read_value, write_value), 1.0)
        if ratio <= 8.0:
            return

        warning = (
            f"directional DRAM bandwidth measurements disagreed strongly (read/write ratio {ratio:.2f}); "
            "treat the larger value as potentially inflated"
        )
        note = (
            "Cross-target consistency guard flagged a large gap between read and write bandwidth; "
            "downstream inference should trust the more conservative side."
        )
        for result in (read_result, write_result):
            result.confidence = "low"
            self._append_unique(result.warnings, warning)
            self._append_unique(result.notes, note)
            result.evidence["bandwidth_consistency_ratio"] = round(ratio, 6)
            result.evidence["bandwidth_consistency_guard"] = "triggered"

        fb_result = by_target.get("device__attribute_fb_bus_width")
        if fb_result is not None:
            self._append_unique(
                fb_result.notes,
                "This estimate reused dram__bytes_read.sum.per_second, dram__bytes_write.sum.per_second, and device__attribute_max_mem_frequency_khz.",
            )
            self._append_unique(
                fb_result.warnings,
                f"upstream read/write bandwidth ratio was {ratio:.2f}; bus-width estimate therefore favors a conservative lower-bandwidth interpretation",
            )
            fb_result.evidence["bandwidth_consistency_ratio"] = round(ratio, 6)
            fb_result.evidence["bandwidth_consistency_guard"] = "triggered"

    def _append_unique(self, items: list[str], message: str) -> None:
        if message not in items:
            items.append(message)

    def _build_final_report(self, results: list[TargetResult], context: ExecutionContext) -> dict[str, object]:
        warnings = self._collect_warnings(results, context)
        return {
            "status": "ok",
            "metadata": self._metadata_block(
                context,
                status="ok",
                target_modes=[result.mode for result in results],
            ),
            "environment_summary": self._serialize_environment(context.environment_report),
            "results": {result.target: result.value for result in results},
            "targets": [
                {
                    "target": result.target,
                    "raw_target": result.evidence.get("raw_target", result.target),
                    "normalized_target": result.evidence.get("normalized_target", result.target),
                    "semantic_target": result.evidence.get("semantic_target"),
                    "route": result.route,
                    "strategy": result.strategy,
                    "routing_path": result.evidence.get("routing_path"),
                    "profiling_allowed": result.evidence.get("profiling_allowed"),
                    "has_run_field": result.evidence.get("has_run_field"),
                    "selected_strategy": result.evidence.get("selected_strategy", result.strategy),
                    "fallback_used": result.evidence.get("fallback_used", False),
                    "why_not_profiling": result.evidence.get("why_not_profiling"),
                    "failure_stage": result.evidence.get("failure_stage"),
                    "status": result.status,
                    "mode": result.mode,
                    "value": result.value,
                    "unit": result.unit,
                    "confidence": result.confidence,
                    "reliability": asdict(result.reliability) if result.reliability is not None else None,
                    "warnings": result.warnings,
                    "notes": result.notes,
                    "selection": {
                        "selected_attempt_index": result.evidence.get("selected_attempt_index"),
                        "used_mock": result.evidence.get("used_mock", False),
                    },
                    "artifacts": {
                        "trace_file": result.evidence.get("trace_file"),
                        "generated_sources": result.evidence.get("generated_sources", []),
                        "compile_logs": result.evidence.get("compile_logs", []),
                        "ncu_trace_files": result.evidence.get("ncu_trace_files", []),
                        "attempts": result.evidence.get("attempts", []),
                    },
                }
                for result in results
            ],
            "warnings": warnings,
            "artifacts": self._artifact_block(context),
        }

    def _metadata_block(
        self,
        context: ExecutionContext,
        *,
        status: str,
        target_modes: list[str] | None,
    ) -> dict[str, object]:
        mode_list = sorted(set(target_modes or self._target_modes_from_summary(context)))
        return {
            "status": status,
            "run_mode": context.resolved_mode,
            "submission_mode": context.submission_mode,
            "allow_mock": context.allow_mock,
            "strict": context.strict,
            "input_spec_path": str(context.input_spec_path) if context.input_spec_path else None,
            "target_modes": mode_list,
            "environment": self._serialize_environment(context.environment_report),
        }

    def _artifact_block(self, context: ExecutionContext) -> dict[str, object]:
        return {
            "artifact_root": str(context.output_paths.root),
            "generated_dir": str(context.output_paths.generated_dir),
            "logs_dir": str(context.output_paths.logs_dir),
            "traces_dir": str(context.output_paths.traces_dir),
            "intermediate_dir": str(context.output_paths.intermediate_dir),
            "results_json": str(context.output_paths.results_json),
            "summary_json": str(context.output_paths.summary_json),
            "execution_log_jsonl": str(context.output_paths.execution_log_jsonl),
            "final_report": str(context.output_paths.final_report_path)
            if context.output_paths.final_report_path
            else None,
        }

    def _serialize_environment(self, environment: EnvironmentReport | None) -> dict[str, object] | None:
        if environment is None:
            return None
        return asdict(environment)

    def _collect_warnings(self, results: list[TargetResult], context: ExecutionContext) -> list[str]:
        warnings = list(context.environment_report.warnings) if context.environment_report else []
        for result in results:
            warnings.extend([f"{result.target}: {warning}" for warning in result.warnings])
        return warnings

    def _target_modes_from_summary(self, context: ExecutionContext) -> list[str]:
        if not context.output_paths.summary_json.exists():
            return []
        try:
            summary = json.loads(context.output_paths.summary_json.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
        return [target.get("mode", "unknown") for target in summary.get("targets", [])]

    def _safe_name(self, target: str) -> str:
        return target.replace("/", "_").replace(":", "_")
