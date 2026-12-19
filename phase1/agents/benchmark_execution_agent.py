"""BenchmarkExecutionAgent for generated CUDA probes."""

from __future__ import annotations

import json
import re
import shlex
import shutil
from pathlib import Path
from typing import Any

from phase1.agents.benchmark_codegen_agent import BenchmarkCodegenAgent
from phase1.agents.probe_analyzer import ProbeAnalyzer
from phase1.agents.verifier import VerifierAgent
from phase1.models.analysis import ExecutionContext, ParsedBenchmarkOutput, TargetResult
from phase1.models.plan import ExecutionAttemptRecord, StrategySpec
from phase1.models.task_spec import PlannedTarget
from phase1.parsers.benchmark_parser import BenchmarkParser
from phase1.runners.compile_runner import CompileRunner
from phase1.runners.exec_runner import ExecRunner
from phase1.runners.ncu_runner import NcuRunner


class BenchmarkExecutionFailure(RuntimeError):
    """Structured benchmark failure that preserves per-attempt diagnostics."""

    def __init__(
        self,
        message: str,
        *,
        attempt_records: list[ExecutionAttemptRecord],
        failure_stage: str | None = None,
    ) -> None:
        super().__init__(message)
        self.attempt_records = attempt_records
        self.failure_stage = failure_stage


class BenchmarkExecutionAgent:
    """Run the generation -> compile -> execute -> analyze -> iterate loop."""

    def __init__(
        self,
        codegen_agent: BenchmarkCodegenAgent,
        parser: BenchmarkParser,
        analyzer: ProbeAnalyzer,
        verifier: VerifierAgent,
        compile_runner: CompileRunner | None = None,
        exec_runner: ExecRunner | None = None,
        ncu_runner: NcuRunner | None = None,
        logger=None,
    ) -> None:
        self.codegen_agent = codegen_agent
        self.parser = parser
        self.analyzer = analyzer
        self.verifier = verifier
        self.compile_runner = compile_runner or CompileRunner()
        self.exec_runner = exec_runner or ExecRunner()
        self.ncu_runner = ncu_runner
        self.logger = logger

    def run(self, plan: PlannedTarget, context: ExecutionContext) -> TargetResult:
        strategy = self.codegen_agent.get_strategy(plan.strategy)
        if strategy.probe_family == "inferred_bus_width_probe":
            return self._infer_bus_width(plan, strategy, context)
        prior_failures: list[str] = []
        prior_measurements: list[dict[str, Any]] = []
        attempt_records: list[ExecutionAttemptRecord] = []

        for attempt_index in range(1, strategy.max_codegen_attempts + 1):
            if context.remaining_seconds() is not None and context.remaining_seconds() <= 5:
                prior_failures.append("global timeout budget was nearly exhausted before another benchmark attempt")
                break
            candidate = self.codegen_agent.generate(
                plan.target,
                plan.strategy,
                attempt_index=attempt_index,
                prior_failures=prior_failures,
                prior_measurements=prior_measurements,
                compile_constraints=[
                    "Compile with nvcc and CUDA C++17.",
                    "Emit JSON to stdout when invoked with --json.",
                ],
            )
            attempt_record = self._execute_candidate(plan, strategy, candidate, context)
            attempt_records.append(attempt_record)

            if attempt_record.compile_ok and attempt_record.measurements:
                try:
                    parsed_output = self.parser.parse_file(attempt_record.run_log_path)
                    attempt_record.parse_ok = True
                    if self.logger:
                        self.logger.log(
                            "benchmark_parse_succeeded",
                            target=plan.target,
                            attempt_index=attempt_index,
                            trace_path=attempt_record.run_log_path,
                        )
                except ValueError as error:
                    attempt_record.failure_stage = "parse"
                    attempt_record.notes.append(f"failed to parse benchmark JSON: {error}")
                    if self.logger:
                        self.logger.log(
                            "benchmark_parse_failed",
                            target=plan.target,
                            attempt_index=attempt_index,
                            error=str(error),
                            trace_path=attempt_record.run_log_path,
                        )
                else:
                    parser_normalization = parsed_output.metadata.get("parser_normalization")
                    if parser_normalization and parser_normalization != "explicit_measurements":
                        attempt_record.notes.append(
                            f"parser fallback normalized benchmark output via `{parser_normalization}`"
                        )
                    inference = self.analyzer.analyze(
                        plan.target,
                        plan.strategy,
                        parsed_output,
                        {
                            "probe_family": strategy.probe_family,
                            "value_key": strategy.value_key,
                        },
                    )
                    value, reliability = self.verifier.verify(plan.target, plan.strategy, inference.samples)
                    if self._should_retry(reliability.confidence, inference.warnings, attempt_index, strategy):
                        retry_reason = (
                            "measurement quality was insufficient: "
                            + "; ".join(inference.warnings + reliability.warnings or ["low confidence"])
                        )
                        prior_failures.append(retry_reason)
                        prior_measurements = parsed_output.measurements
                        if self.logger:
                            self.logger.log(
                                "benchmark_retry_requested",
                                target=plan.target,
                                attempt_index=attempt_index,
                                reason=retry_reason,
                            )
                        continue
                    result = self._build_result(
                        plan=plan,
                        strategy=strategy,
                        parsed_output=parsed_output,
                        inference_payload=inference,
                        aggregated_value=value,
                        reliability=reliability,
                        attempt_records=attempt_records,
                        used_mock=False,
                        notes=[candidate.rationale],
                        context=context,
                    )
                    if self.logger:
                        self.logger.log(
                            "benchmark_final_selection",
                            target=plan.target,
                            attempt_index=attempt_index,
                            mode=result.mode,
                            value=result.value,
                        )
                    return result

            failure_message = attempt_record.notes[-1] if attempt_record.notes else "benchmark attempt failed"
            prior_failures.append(failure_message)

        return self._fallback_to_mock(plan, strategy, context, attempt_records, prior_failures)

    def _execute_candidate(
        self,
        plan: PlannedTarget,
        strategy: StrategySpec,
        candidate,
        context: ExecutionContext,
    ) -> ExecutionAttemptRecord:
        source_path = context.output_paths.generated_dir / candidate.file_name
        binary_path = context.output_paths.intermediate_dir / "bin" / source_path.stem
        compile_log_path = context.output_paths.logs_dir / f"{source_path.stem}.compile.log"
        run_log_path = context.output_paths.traces_dir / f"{source_path.stem}.json"
        ncu_trace_path = context.output_paths.traces_dir / f"{source_path.stem}.ncu.csv"
        ncu_stderr_path = context.output_paths.logs_dir / f"{source_path.stem}.ncu.stderr.log"
        source_path.write_text(candidate.source_code, encoding="utf-8")
        notes: list[str] = list(candidate.metadata.get("repair_notes", []))
        notes.extend(candidate.metadata.get("validator_warnings", []))

        compile_result = self.compile_runner.compile(
            source_path,
            binary_path,
            extra_flags=strategy.compiler_flags,
            timeout=context.bounded_timeout(),
        )
        compile_result, compile_repairs = self._auto_repair_compile_failure(
            source_path=source_path,
            binary_path=binary_path,
            strategy=strategy,
            context=context,
            compile_result=compile_result,
        )
        notes.extend(compile_repairs)
        compile_log_path.write_text(
            "\n".join(
                [
                    *(compile_repairs or []),
                    compile_result.message or "compile succeeded",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        measurements: list[dict[str, Any]] = []
        run_commands: list[list[str]] = []
        failure_stage: str | None = None
        if self.logger:
            self.logger.log(
                "generated_benchmark_written",
                target=plan.target,
                attempt_index=candidate.attempt_index,
                source_path=source_path,
                compile_ok=compile_result.ok,
                compile_command=compile_result.command,
                compile_returncode=compile_result.returncode,
            )
        if self.logger and not compile_result.ok:
            self.logger.log(
                "benchmark_compile_failed",
                target=plan.target,
                attempt_index=candidate.attempt_index,
                command=compile_result.command,
                returncode=compile_result.returncode,
                message=compile_result.message,
            )

        if compile_result.ok:
            try:
                self._run_ncu_assist(strategy, binary_path, ncu_trace_path, ncu_stderr_path, context)
            except RuntimeError as error:
                notes.append(f"ncu assist was skipped or failed: {error}")

            try:
                aggregated_payload, run_commands = self._run_binary(binary_path, strategy, run_log_path, context)
                measurements = aggregated_payload["measurements"]
                if not measurements:
                    failure_stage = "empty_measurements"
                    notes.append("benchmark produced no measurements")
            except RuntimeError as error:
                failure_stage = "run"
                notes.append(str(error))
            except ValueError as error:
                failure_stage = "invalid_json"
                notes.append(f"benchmark stdout was not valid JSON: {error}")
        else:
            failure_stage = "compile"
            notes.append(compile_result.message or "nvcc compilation failed")

        return ExecutionAttemptRecord(
            target=plan.target,
            attempt_index=candidate.attempt_index,
            source_path=source_path,
            binary_path=binary_path,
            compile_ok=compile_result.ok,
            compile_log_path=compile_log_path,
            run_log_path=run_log_path,
            ncu_trace_path=ncu_trace_path if ncu_trace_path.exists() else None,
            used_mock=False,
            compile_command=compile_result.command,
            run_commands=run_commands,
            notes=notes,
            failure_stage=failure_stage,
            measurements=measurements,
        )

    def _auto_repair_compile_failure(
        self,
        *,
        source_path: Path,
        binary_path: Path,
        strategy: StrategySpec,
        context: ExecutionContext,
        compile_result,
    ) -> tuple[Any, list[str]]:
        repair_notes: list[str] = []
        repair_round = 0
        while not compile_result.ok and repair_round < 2:
            source = source_path.read_text(encoding="utf-8")
            source, applied = self._repair_source_for_compile_error(source, compile_result.message)
            if not applied:
                break
            source_path.write_text(source, encoding="utf-8")
            repair_notes.extend(applied)
            repair_round += 1
            compile_result = self.compile_runner.compile(
                source_path,
                binary_path,
                extra_flags=strategy.compiler_flags,
                timeout=context.bounded_timeout(),
            )
        return compile_result, repair_notes

    def _repair_source_for_compile_error(self, source: str, message: str) -> tuple[str, list[str]]:
        patched = source
        notes: list[str] = []

        if (
            'no member "vector"' in message
            or "std::vector" in message
            or "identifier \"vector\" is undefined" in message
        ) and "#include <vector>" not in patched:
            patched = self._prepend_include(patched, "vector")
            notes.append("deterministic compile repair applied: added #include <vector> after std::vector compile error")

        if (
            'no member "strcmp"' in message
            or "std::strcmp" in message
            or "identifier \"strcmp\" is undefined" in message
        ) and "#include <cstring>" not in patched:
            patched = self._prepend_include(patched, "cstring")
            notes.append("deterministic compile repair applied: added #include <cstring> after strcmp compile error")

        if "__smid" in message and "undefined" in message:
            replaced = re.sub(r"__smid\s*\(\s*\)", "_codex_read_smid()", patched)
            replaced = re.sub(r"(?<![\\w])__smid(?![\\w])", "_codex_read_smid()", replaced)
            if "_codex_read_smid" not in patched:
                helper = (
                    "__device__ __forceinline__ unsigned int _codex_read_smid() {\n"
                    "    unsigned int sm_id = 0;\n"
                    "    asm volatile(\"mov.u32 %0, %%smid;\" : \"=r\"(sm_id));\n"
                    "    return sm_id;\n"
                    "}\n\n"
                )
                insert_at = replaced.find("int main(")
                replaced = helper + replaced if insert_at == -1 else replaced[:insert_at] + helper + replaced[insert_at:]
            if replaced != patched:
                patched = replaced
                notes.append(
                    "deterministic compile repair applied: replaced unsupported __smid usage with inline PTX helper"
                )

        return patched, notes

    def _prepend_include(self, source: str, header: str) -> str:
        return f"#include <{header}>\n" + source

    def _run_binary(
        self,
        binary_path: Path,
        strategy: StrategySpec,
        run_log_path: Path,
        context: ExecutionContext,
    ) -> tuple[dict[str, Any], list[list[str]]]:
        run_commands: list[list[str]] = []
        for _ in range(strategy.warmup_runs):
            command = [str(binary_path), *strategy.runtime_args]
            run_commands.append(command)
            if self.logger:
                self.logger.log("benchmark_warmup_started", command=command, binary_path=binary_path)
            warmup_result = self.exec_runner.run(
                command,
                cwd=context.repo_root,
                timeout=context.bounded_timeout(),
            )
            if warmup_result.returncode != 0:
                raise RuntimeError(warmup_result.stderr or warmup_result.stdout or "warmup run failed")

        measurements: list[dict[str, Any]] = []
        metadata: dict[str, Any] = {"live_execution": True}
        benchmark_name = strategy.name
        unit = strategy.output_unit
        for _ in range(strategy.repeat_runs):
            command = [str(binary_path), *strategy.runtime_args]
            run_commands.append(command)
            if self.logger:
                self.logger.log("benchmark_run_started", command=command, binary_path=binary_path)
            result = self.exec_runner.run(
                command,
                cwd=context.repo_root,
                timeout=context.bounded_timeout(),
            )
            if result.returncode != 0:
                raise RuntimeError(result.stderr or result.stdout or "benchmark execution failed")
            parsed = self.parser.parse_text(result.stdout)
            if self.logger:
                self.logger.log(
                    "benchmark_run_succeeded",
                    command=command,
                    measurement_count=len(parsed.measurements),
                )
            benchmark_name = parsed.benchmark
            unit = parsed.unit
            metadata.update(parsed.metadata)
            measurements.extend(parsed.measurements)

        payload = {
            "benchmark": benchmark_name,
            "unit": unit,
            "measurements": measurements,
            "metadata": metadata,
        }
        run_log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload, run_commands

    def _run_ncu_assist(
        self,
        strategy: StrategySpec,
        binary_path: Path,
        ncu_trace_path: Path,
        ncu_stderr_path: Path,
        context: ExecutionContext,
    ) -> None:
        if not strategy.ncu_assist.get("enabled"):
            return
        if self.ncu_runner is None:
            return
        if shutil.which("ncu") is None:
            raise RuntimeError("ncu not found")
        metric_set = strategy.ncu_assist.get("metric_set")
        if not metric_set:
            return
        run_command = " ".join([shlex.quote(str(binary_path)), *map(shlex.quote, strategy.runtime_args)])
        self.ncu_runner.run(
            run_command=run_command,
            metric_set=str(metric_set),
            trace_path=ncu_trace_path,
            stderr_path=ncu_stderr_path,
            context=context,
            mock_trace=None,
        )

    def _should_retry(
        self,
        confidence: str,
        warnings: list[str],
        attempt_index: int,
        strategy: StrategySpec,
    ) -> bool:
        if attempt_index >= strategy.max_codegen_attempts:
            return False
        return confidence == "low" or bool(warnings)

    def _fallback_to_mock(
        self,
        plan: PlannedTarget,
        strategy: StrategySpec,
        context: ExecutionContext,
        attempt_records: list[ExecutionAttemptRecord],
        prior_failures: list[str],
    ) -> TargetResult:
        if not context.allow_mock or not strategy.mock_output:
            raise BenchmarkExecutionFailure(
                f"all generated benchmark attempts failed for {plan.target}: {'; '.join(prior_failures)}",
                attempt_records=attempt_records,
                failure_stage=attempt_records[-1].failure_stage if attempt_records else None,
            )
        if self.logger:
            self.logger.log(
                "benchmark_mock_fallback",
                target=plan.target,
                strategy=plan.strategy,
                reasons=prior_failures,
            )
        mock_path = context.repo_root / strategy.mock_output
        parsed_output = self.parser.parse_file(mock_path)
        inference = self.analyzer.analyze(
            plan.target,
            plan.strategy,
            parsed_output,
            {"probe_family": strategy.probe_family, "value_key": strategy.value_key},
        )
        value, reliability = self.verifier.verify(plan.target, plan.strategy, inference.samples)
        return self._build_result(
            plan=plan,
            strategy=strategy,
            parsed_output=parsed_output,
            inference_payload=inference,
            aggregated_value=value,
            reliability=reliability,
            attempt_records=attempt_records,
            used_mock=True,
            notes=[
                "mock benchmark output was used after generated benchmark attempts failed or the toolchain was unavailable",
                *prior_failures,
            ],
            context=context,
        )

    def _build_result(
        self,
        *,
        plan: PlannedTarget,
        strategy: StrategySpec,
        parsed_output: ParsedBenchmarkOutput,
        inference_payload,
        aggregated_value: float,
        reliability,
        attempt_records: list[ExecutionAttemptRecord],
        used_mock: bool,
        notes: list[str],
        context: ExecutionContext,
    ) -> TargetResult:
        attempt_summaries = [
            {
                "attempt_index": record.attempt_index,
                "source_path": str(record.source_path),
                "compile_ok": record.compile_ok,
                "compile_command": record.compile_command,
                "run_commands": record.run_commands,
                "parse_ok": record.parse_ok,
                "failure_stage": record.failure_stage,
                "notes": record.notes,
                "measurement_count": len(record.measurements),
            }
            for record in attempt_records
        ]
        evidence = {
            **inference_payload.evidence,
            **self._routing_evidence(plan),
            "generated_sources": [str(record.source_path) for record in attempt_records],
            "compile_logs": [str(record.compile_log_path) for record in attempt_records],
            "trace_file": str(attempt_records[-1].run_log_path) if attempt_records else None,
            "ncu_trace_files": [
                str(record.ncu_trace_path) for record in attempt_records if record.ncu_trace_path is not None
            ],
            "attempts": attempt_summaries,
            "selected_attempt_index": attempt_records[-1].attempt_index if attempt_records else None,
            "used_mock": used_mock,
        }
        combined_notes = list(inference_payload.notes) + list(reliability.notes) + notes
        combined_warnings = list(inference_payload.warnings) + list(reliability.warnings)
        mode = self._resolve_mode(context, used_mock=used_mock)
        status = "degraded" if plan.config.get("fallback_used") or combined_warnings else "success"
        confidence = reliability.confidence if not used_mock else "low"
        if plan.config.get("fallback_used") and strategy.probe_family == "generic_hardware_metric_probe":
            confidence = "low"
        unit = parsed_output.unit or strategy.output_unit
        if plan.target in {
            "device__attribute_max_gpu_frequency_khz",
            "device__attribute_max_mem_frequency_khz",
        }:
            unit = "khz"
        return TargetResult(
            target=plan.target,
            route=plan.route,
            strategy=plan.strategy,
            value=self._coerce_numeric(aggregated_value),
            status=status,
            mode=mode,
            unit=unit,
            confidence=confidence,
            warnings=combined_warnings,
            notes=combined_notes,
            reliability=reliability,
            evidence=evidence,
        )

    def _routing_evidence(self, plan: PlannedTarget) -> dict[str, Any]:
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

    def _coerce_numeric(self, value: float) -> int | float:
        rounded = round(value)
        if abs(value - rounded) < 1e-6:
            return int(rounded)
        return round(value, 3)

    def _resolve_mode(self, context: ExecutionContext, *, used_mock: bool) -> str:
        llm_live = bool(context.environment_report and not context.environment_report.llm_mock_mode)
        if llm_live and not used_mock:
            return "live_llm_live_exec"
        if llm_live and used_mock:
            return "live_llm_mock_exec"
        if not llm_live and not used_mock:
            return "mock_llm_live_exec"
        return "mock_llm_mock_exec"

    def _infer_bus_width(
        self,
        plan: PlannedTarget,
        strategy: StrategySpec,
        context: ExecutionContext,
    ) -> TargetResult:
        prior = context.completed_results
        read_result = prior.get("dram__bytes_read.sum.per_second")
        write_result = prior.get("dram__bytes_write.sum.per_second")
        mem_freq_result = prior.get("device__attribute_max_mem_frequency_khz")

        def _positive_numeric(result: TargetResult | None) -> float | None:
            if result is None or result.value is None:
                return None
            try:
                numeric = float(result.value)
            except (TypeError, ValueError):
                return None
            if numeric <= 0:
                return None
            return numeric

        read_bandwidth = _positive_numeric(read_result)
        write_bandwidth = _positive_numeric(write_result)
        memory_clock_khz = _positive_numeric(mem_freq_result)

        common_bus_widths = [64, 96, 128, 160, 192, 224, 256, 320, 384, 512, 768, 1024]
        serialization_factors = [2, 4, 8, 16]
        conservative_placeholder_width = common_bus_widths[0]

        missing_prerequisites: list[str] = []
        unusable_prerequisites: list[str] = []
        for name, result, numeric in (
            ("dram__bytes_read.sum.per_second", read_result, read_bandwidth),
            ("dram__bytes_write.sum.per_second", write_result, write_bandwidth),
            ("device__attribute_max_mem_frequency_khz", mem_freq_result, memory_clock_khz),
        ):
            if result is None:
                missing_prerequisites.append(name)
            elif numeric is None:
                unusable_prerequisites.append(name)

        available_bandwidths = [value for value in (read_bandwidth, write_bandwidth) if value is not None]
        effective_bandwidth: float | None = None
        bandwidth_ratio: float | None = None
        bandwidth_source = "placeholder_without_prerequisites"
        best_width = conservative_placeholder_width
        best_factor = 0
        best_error = 1.0
        best_predicted_bandwidth = 0.0

        if memory_clock_khz is not None and available_bandwidths:
            if read_bandwidth is not None and write_bandwidth is not None:
                bandwidth_ratio = max(read_bandwidth, write_bandwidth) / max(min(read_bandwidth, write_bandwidth), 1.0)
                if bandwidth_ratio > 8.0:
                    effective_bandwidth = min(read_bandwidth, write_bandwidth)
                    bandwidth_source = "lower_one_direction_bandwidth"
                else:
                    effective_bandwidth = (read_bandwidth + write_bandwidth) / 2.0
                    bandwidth_source = "mean_one_direction_bandwidth"
            else:
                effective_bandwidth = min(available_bandwidths)
                bandwidth_source = "single_available_direction_bandwidth"

            memory_clock_hz = memory_clock_khz * 1.0e3
            best_error = float("inf")
            for width_bits in common_bus_widths:
                for factor in serialization_factors:
                    predicted = memory_clock_hz * factor * (width_bits / 8.0)
                    error = abs(predicted - effective_bandwidth) / max(effective_bandwidth, 1.0)
                    if error < best_error:
                        best_error = error
                        best_width = width_bits
                        best_factor = factor
                        best_predicted_bandwidth = predicted
        elif available_bandwidths or memory_clock_khz is not None:
            bandwidth_source = "partial_prerequisite_placeholder"
        else:
            bandwidth_source = "minimal_placeholder"

        warnings = [
            "fb bus width is an inferred estimate derived from measured bandwidth and memory frequency, not a direct hardware attribute read"
        ]
        notes = [
            "Dedicated fb-bus-width fallback avoided cudaDevAttrMemoryBusWidth and reused prior measured targets.",
        ]
        if best_factor > 0:
            notes.append(
                f"Selected nearest common bus width {best_width} bits using serialization factor {best_factor}."
            )
        else:
            notes.append(
                f"Prerequisites were incomplete, so a conservative placeholder bus width of {best_width} bits was used."
            )

        if missing_prerequisites:
            warnings.append(
                "fb bus width inference prerequisites were missing, so a more conservative estimate was used"
            )
            notes.append(
                "Missing prerequisites: " + ", ".join(missing_prerequisites) + "."
            )
        if unusable_prerequisites:
            warnings.append(
                "fb bus width inference received non-positive or unusable prerequisite values, so the estimate is weaker than usual"
            )
            notes.append(
                "Unusable prerequisites: " + ", ".join(unusable_prerequisites) + "."
            )
        if bandwidth_source == "single_available_direction_bandwidth":
            warnings.append(
                "fb bus width inference only had one directional bandwidth measurement, so the estimate used that single available bandwidth conservatively"
            )
        if bandwidth_source == "partial_prerequisite_placeholder":
            warnings.append(
                "fb bus width inference lacked either memory frequency or a directional bandwidth measurement, so it fell back to a placeholder estimate"
            )
            notes.append("This is an extremely weak estimate and should be treated with caution.")
        if bandwidth_source == "minimal_placeholder":
            warnings.append(
                "fb bus width inference had almost no usable prerequisites, so it returned a minimal placeholder estimate"
            )
            notes.append("This is an extremely weak estimate and should be treated with caution.")
        if bandwidth_ratio is not None and bandwidth_ratio > 8.0:
            warnings.append(
                "dram read/write bandwidth disagreed strongly, so bus-width inference trusted the lower one-direction bandwidth to avoid outlier inflation"
            )
            notes.append(
                f"Observed read/write bandwidth ratio {bandwidth_ratio:.2f}; using the lower directional bandwidth as a conservative estimator."
            )
        evidence = {
            **self._routing_evidence(plan),
            "inference_method": "nearest_common_bus_width_from_bandwidth_and_mem_clock",
            "estimated_from_targets": [
                "dram__bytes_read.sum.per_second",
                "dram__bytes_write.sum.per_second",
                "device__attribute_max_mem_frequency_khz",
            ],
            "read_bandwidth_bytes_per_second": read_bandwidth,
            "write_bandwidth_bytes_per_second": write_bandwidth,
            "bandwidth_ratio": round(bandwidth_ratio, 6) if bandwidth_ratio is not None else None,
            "effective_bandwidth_bytes_per_second": effective_bandwidth,
            "effective_bandwidth_source": bandwidth_source,
            "memory_clock_khz": memory_clock_khz,
            "selected_serialization_factor": best_factor,
            "predicted_bandwidth_bytes_per_second": best_predicted_bandwidth,
            "relative_fit_error": round(best_error, 6),
            "missing_prerequisites": missing_prerequisites,
            "unusable_prerequisites": unusable_prerequisites,
            "forbidden_direct_attribute": "cudaDevAttrMemoryBusWidth",
            "selected_strategy": "fb_bus_width_infer_probe",
            "fallback_used": True,
            "used_mock": False,
            "generated_sources": [],
            "compile_logs": [],
            "ncu_trace_files": [],
            "attempts": [],
            "trace_file": None,
            "selected_attempt_index": None,
        }
        return TargetResult(
            target=plan.target,
            route=plan.route,
            strategy=plan.strategy,
            value=int(best_width),
            status="degraded",
            mode=self._resolve_mode(context, used_mock=False),
            unit="bits",
            confidence="low",
            warnings=warnings,
            notes=notes,
            reliability=None,
            evidence=evidence,
        )
