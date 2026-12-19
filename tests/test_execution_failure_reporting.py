import json
from pathlib import Path

from phase1.agents.benchmark_execution_agent import BenchmarkExecutionAgent, BenchmarkExecutionFailure
from main import _failed_target_result
from phase1.models.analysis import ExecutionContext, OutputPaths, TargetResult
from phase1.models.plan import ExecutionAttemptRecord, StrategySpec, GeneratedBenchmarkCandidate
from phase1.models.task_spec import PlannedTarget


class _StubCodegenAgent:
    def __init__(self, strategy: StrategySpec) -> None:
        self._strategy = strategy

    def get_strategy(self, name: str) -> StrategySpec:
        assert name == self._strategy.name
        return self._strategy

    def generate(self, *args, **kwargs) -> GeneratedBenchmarkCandidate:  # noqa: ANN002, ANN003
        attempt_index = kwargs["attempt_index"]
        return GeneratedBenchmarkCandidate(
            target="launch__sm_count",
            attempt_index=attempt_index,
            strategy_name=self._strategy.name,
            file_name=f"launch__sm_count_attempt{attempt_index}.cu",
            source_code="int main(){return 0;}",
            rationale="stub",
        )


class _UnusedParser:
    def parse_file(self, path: Path):  # pragma: no cover - should never be reached
        raise AssertionError("parse_file should not be called in empty-measurement failure test")


def _output_paths(root: Path) -> OutputPaths:
    generated_dir = root / "generated"
    logs_dir = root / "logs"
    traces_dir = root / "traces"
    intermediate_dir = root / "intermediate"
    for path in (generated_dir, logs_dir, traces_dir, intermediate_dir):
        path.mkdir(parents=True, exist_ok=True)
    return OutputPaths(
        root=root,
        final_report_path=root / "output.json",
        generated_dir=generated_dir,
        logs_dir=logs_dir,
        traces_dir=traces_dir,
        intermediate_dir=intermediate_dir,
        results_json=root / "results.json",
        summary_json=root / "summary.json",
        execution_log_jsonl=root / "execution_log.jsonl",
    )


def test_benchmark_failure_preserves_attempts_and_stage(tmp_path: Path) -> None:
    strategy = StrategySpec(
        name="launch_sm_count_probe",
        probe_family="sm_count_probe",
        design_brief="probe active sms",
        constraints=[],
        expected_measurements=["sm_count"],
        max_codegen_attempts=1,
    )
    agent = BenchmarkExecutionAgent(
        codegen_agent=_StubCodegenAgent(strategy),
        parser=_UnusedParser(),
        analyzer=object(),
        verifier=object(),
    )
    plan = PlannedTarget(
        target="launch__sm_count",
        route="benchmark",
        strategy="launch_sm_count_probe",
        config={
            "routing": {
                "raw_target": "launch__sm_count",
                "normalized_target": "sm_count_estimate",
                "semantic_target": "sm_count_estimate",
                "routing_path": "exact_target",
                "profiling_allowed": False,
                "has_run_field": False,
                "selected_strategy": "launch_sm_count_probe",
                "fallback_used": False,
                "why_not_profiling": "submission-mode-no-run",
            }
        },
    )
    context = ExecutionContext(
        repo_root=tmp_path,
        output_paths=_output_paths(tmp_path / "artifacts"),
        allow_mock=False,
        strict=True,
        submission_mode=True,
    )

    attempt_record = ExecutionAttemptRecord(
        target=plan.target,
        attempt_index=1,
        source_path=context.output_paths.generated_dir / "launch__sm_count_attempt1.cu",
        binary_path=context.output_paths.intermediate_dir / "launch__sm_count_attempt1",
        compile_ok=True,
        compile_log_path=context.output_paths.logs_dir / "launch__sm_count_attempt1.compile.log",
        run_log_path=context.output_paths.traces_dir / "launch__sm_count_attempt1.json",
        parse_ok=False,
        failure_stage="empty_measurements",
        notes=["benchmark produced no measurements"],
        measurements=[],
    )

    def _fake_execute_candidate(*args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        return attempt_record

    agent._execute_candidate = _fake_execute_candidate  # type: ignore[method-assign]

    try:
        agent.run(plan, context)
    except BenchmarkExecutionFailure as error:
        assert error.failure_stage == "empty_measurements"
        assert len(error.attempt_records) == 1
        result = _failed_target_result(plan, error)
    else:  # pragma: no cover - should fail
        raise AssertionError("expected BenchmarkExecutionFailure")

    assert result.status == "failed"
    assert result.evidence["failure_stage"] == "empty_measurements"
    assert result.evidence["generated_sources"] == [str(attempt_record.source_path)]
    assert len(result.evidence["attempts"]) == 1
    assert result.evidence["attempts"][0]["failure_stage"] == "empty_measurements"
    assert result.evidence["attempts"][0]["notes"] == ["benchmark produced no measurements"]


def test_compile_error_repair_rules_cover_vector_cstring_and_smid(tmp_path: Path) -> None:
    strategy = StrategySpec(
        name="launch_sm_count_probe",
        probe_family="sm_count_probe",
        design_brief="probe active sms",
        constraints=[],
        expected_measurements=["sm_count"],
    )
    agent = BenchmarkExecutionAgent(
        codegen_agent=_StubCodegenAgent(strategy),
        parser=_UnusedParser(),
        analyzer=object(),
        verifier=object(),
    )

    source = "int main(){ unsigned int sm_id = __smid(); std::vector<int> v; if (std::strcmp(\"a\",\"b\")) return 1; return 0; }"
    message = 'identifier "__smid" is undefined\nnamespace "std" has no member "vector"\nnamespace "std" has no member "strcmp"'
    patched, notes = agent._repair_source_for_compile_error(source, message)

    assert "#include <vector>" in patched
    assert "#include <cstring>" in patched
    assert "_codex_read_smid" in patched
    assert "__smid()" not in patched
    assert len(notes) == 3


def test_fb_bus_width_uses_dedicated_inference_fallback(tmp_path: Path) -> None:
    strategy = StrategySpec(
        name="fb_bus_width_infer_probe",
        probe_family="inferred_bus_width_probe",
        design_brief="infer bus width",
        constraints=[],
        expected_measurements=["bus_width_bits"],
        output_unit="bits",
        value_key="bus_width_bits",
    )
    agent = BenchmarkExecutionAgent(
        codegen_agent=_StubCodegenAgent(strategy),
        parser=_UnusedParser(),
        analyzer=object(),
        verifier=object(),
    )
    plan = PlannedTarget(
        target="device__attribute_fb_bus_width",
        route="benchmark",
        strategy="fb_bus_width_infer_probe",
        config={
            "routing": {
                "raw_target": "device__attribute_fb_bus_width",
                "normalized_target": "device__attribute_fb_bus_width",
                "semantic_target": "generic_hardware_metric",
                "routing_path": "exact_target",
                "profiling_allowed": False,
                "has_run_field": False,
                "selected_strategy": "fb_bus_width_infer_probe",
                "fallback_used": True,
                "why_not_profiling": "metric-like target cannot use ncu profiling because target_spec.json has no run field",
            }
        },
    )
    context = ExecutionContext(
        repo_root=tmp_path,
        output_paths=_output_paths(tmp_path / "artifacts"),
        allow_mock=False,
        strict=True,
        submission_mode=True,
        completed_results={
            "dram__bytes_read.sum.per_second": TargetResult(
                target="dram__bytes_read.sum.per_second",
                route="benchmark",
                strategy="dram_bytes_read_per_second_probe",
                value=414_522_000_000,
            ),
            "dram__bytes_write.sum.per_second": TargetResult(
                target="dram__bytes_write.sum.per_second",
                route="benchmark",
                strategy="dram_bytes_write_per_second_probe",
                value=414_785_000_000,
            ),
            "device__attribute_max_mem_frequency_khz": TargetResult(
                target="device__attribute_max_mem_frequency_khz",
                route="benchmark",
                strategy="sustained_clock_probe",
                value=1_394_890,
            ),
        },
    )

    result = agent.run(plan, context)

    assert result.status == "degraded"
    assert result.unit == "bits"
    assert isinstance(result.value, int)
    assert result.value > 0
    assert result.evidence["forbidden_direct_attribute"] == "cudaDevAttrMemoryBusWidth"
    assert result.evidence["selected_strategy"] == "fb_bus_width_infer_probe"
    assert result.evidence["generated_sources"] == []


def test_fb_bus_width_exact_target_uses_dedicated_strategy() -> None:
    config = json.loads(Path("phase1/configs/target_strategy_map.json").read_text(encoding="utf-8"))
    mapping = config["exact_targets"]["device__attribute_fb_bus_width"]

    assert mapping["route"] == "benchmark"
    assert mapping["strategy"] == "fb_bus_width_infer_probe"


def test_fb_bus_width_disagreement_prefers_conservative_bandwidth(tmp_path: Path) -> None:
    strategy = StrategySpec(
        name="fb_bus_width_infer_probe",
        probe_family="inferred_bus_width_probe",
        design_brief="infer bus width",
        constraints=[],
        expected_measurements=["bus_width_bits"],
        output_unit="bits",
        value_key="bus_width_bits",
    )
    agent = BenchmarkExecutionAgent(
        codegen_agent=_StubCodegenAgent(strategy),
        parser=_UnusedParser(),
        analyzer=object(),
        verifier=object(),
    )
    plan = PlannedTarget(
        target="device__attribute_fb_bus_width",
        route="benchmark",
        strategy="fb_bus_width_infer_probe",
        config={"routing": {"selected_strategy": "fb_bus_width_infer_probe", "fallback_used": True}},
    )
    context = ExecutionContext(
        repo_root=tmp_path,
        output_paths=_output_paths(tmp_path / "artifacts"),
        allow_mock=False,
        strict=True,
        submission_mode=True,
        completed_results={
            "dram__bytes_read.sum.per_second": TargetResult(
                target="dram__bytes_read.sum.per_second",
                route="benchmark",
                strategy="dram_bytes_read_per_second_probe",
                value=31_922_100_000,
            ),
            "dram__bytes_write.sum.per_second": TargetResult(
                target="dram__bytes_write.sum.per_second",
                route="benchmark",
                strategy="dram_bytes_write_per_second_probe",
                value=5_060_700_000_000,
            ),
            "device__attribute_max_mem_frequency_khz": TargetResult(
                target="device__attribute_max_mem_frequency_khz",
                route="benchmark",
                strategy="sustained_clock_probe",
                value=837_298,
            ),
        },
    )

    result = agent.run(plan, context)

    assert result.status == "degraded"
    assert result.value == 160
    assert result.evidence["effective_bandwidth_source"] == "lower_one_direction_bandwidth"
    assert result.evidence["bandwidth_ratio"] > 8.0
    assert any("lower one-direction bandwidth" in warning for warning in result.warnings)


def test_fb_bus_width_missing_prerequisites_returns_placeholder_estimate(tmp_path: Path) -> None:
    strategy = StrategySpec(
        name="fb_bus_width_infer_probe",
        probe_family="inferred_bus_width_probe",
        design_brief="infer bus width",
        constraints=[],
        expected_measurements=["bus_width_bits"],
        output_unit="bits",
        value_key="bus_width_bits",
    )
    agent = BenchmarkExecutionAgent(
        codegen_agent=_StubCodegenAgent(strategy),
        parser=_UnusedParser(),
        analyzer=object(),
        verifier=object(),
    )
    plan = PlannedTarget(
        target="device__attribute_fb_bus_width",
        route="benchmark",
        strategy="fb_bus_width_infer_probe",
        config={"routing": {"selected_strategy": "fb_bus_width_infer_probe", "fallback_used": True}},
    )
    context = ExecutionContext(
        repo_root=tmp_path,
        output_paths=_output_paths(tmp_path / "artifacts"),
        allow_mock=False,
        strict=True,
        submission_mode=True,
        completed_results={},
    )

    result = agent.run(plan, context)

    assert result.status == "degraded"
    assert result.value == 64
    assert result.unit == "bits"
    assert result.confidence == "low"
    assert "dram__bytes_read.sum.per_second" in result.evidence["missing_prerequisites"]
    assert any("placeholder" in warning.lower() for warning in result.warnings)
    assert any("extremely weak estimate" in note.lower() for note in result.notes)


def test_fb_bus_width_partial_prerequisites_use_conservative_numeric_estimate(tmp_path: Path) -> None:
    strategy = StrategySpec(
        name="fb_bus_width_infer_probe",
        probe_family="inferred_bus_width_probe",
        design_brief="infer bus width",
        constraints=[],
        expected_measurements=["bus_width_bits"],
        output_unit="bits",
        value_key="bus_width_bits",
    )
    agent = BenchmarkExecutionAgent(
        codegen_agent=_StubCodegenAgent(strategy),
        parser=_UnusedParser(),
        analyzer=object(),
        verifier=object(),
    )
    plan = PlannedTarget(
        target="device__attribute_fb_bus_width",
        route="benchmark",
        strategy="fb_bus_width_infer_probe",
        config={"routing": {"selected_strategy": "fb_bus_width_infer_probe", "fallback_used": True}},
    )
    context = ExecutionContext(
        repo_root=tmp_path,
        output_paths=_output_paths(tmp_path / "artifacts"),
        allow_mock=False,
        strict=True,
        submission_mode=True,
        completed_results={
            "dram__bytes_read.sum.per_second": TargetResult(
                target="dram__bytes_read.sum.per_second",
                route="benchmark",
                strategy="dram_bytes_read_per_second_probe",
                value=83_347_322_530.715,
            ),
            "device__attribute_max_mem_frequency_khz": TargetResult(
                target="device__attribute_max_mem_frequency_khz",
                route="benchmark",
                strategy="sustained_clock_probe",
                value=733_010.0,
                unit="khz",
            ),
        },
    )

    result = agent.run(plan, context)

    assert result.status == "degraded"
    assert isinstance(result.value, int)
    assert result.value > 0
    assert result.evidence["effective_bandwidth_source"] == "single_available_direction_bandwidth"
    assert "dram__bytes_write.sum.per_second" in result.evidence["missing_prerequisites"]
    assert any("single available bandwidth" in warning.lower() for warning in result.warnings)
