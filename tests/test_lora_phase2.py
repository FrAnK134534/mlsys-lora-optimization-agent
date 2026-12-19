from __future__ import annotations

import json
from pathlib import Path

from phase2.lora_agent.baseline import BASELINE_SOURCE, ensure_baseline
from phase2.lora_agent.benchmark_runner import BenchmarkRunner
from phase2.lora_agent.candidate_generator import CandidateGenerator
from phase2.lora_agent.correctness_checker import CorrectnessChecker
from phase2.lora_agent.llm_strategy_advisor import (
    LLMStrategyAdvisor,
    AdvisorConfig,
    parse_strategy_json,
    validate_payload,
)
from phase2.lora_agent.reporter import write_report
from phase2.lora_agent.selector import BestManager
from phase2.lora_agent.utils import JsonlLogger, parse_int_list
from main import build_parser


def test_baseline_source_exports_forward_and_pybind() -> None:
    assert "torch::Tensor forward" in BASELINE_SOURCE
    assert "PYBIND11_MODULE" in BASELINE_SOURCE
    assert "torch::matmul" in BASELINE_SOURCE


def test_root_optimized_lora_exists_and_exports_interface() -> None:
    root = Path(__file__).resolve().parents[1]
    target = root / "optimized_lora.cu"
    assert target.exists()
    text = target.read_text(encoding="utf-8")
    assert "torch::Tensor forward" in text
    assert "PYBIND11_MODULE" in text


def test_ensure_baseline_writes_single_file(tmp_path: Path) -> None:
    target = tmp_path / "optimized_lora.cu"
    changed = ensure_baseline(target)
    assert changed is True
    text = target.read_text(encoding="utf-8")
    assert "torch::Tensor forward" in text
    assert "PYBIND11_MODULE" in text


def test_candidate_generator_emits_agentic_strategies(tmp_path: Path) -> None:
    generator = CandidateGenerator(tmp_path)
    specs = generator.generate(max_candidates=32)
    strategies = {spec.strategy_name for spec in specs}
    assert "aten_baseline" in strategies
    assert "cublas_sgemm_three_stage" in strategies
    assert "cublas_sgemm_strided_b_no_transpose" in strategies
    assert "measured_shape_aware_best_of_candidates" in strategies
    assert "aten_addmm_inplace_contiguous_bt" in strategies
    assert "aten_addmm_inplace_strided_bt" in strategies
    assert "aten_addmm_out_contiguous_bt" in strategies
    assert "aten_addmm_out_strided_bt" in strategies
    assert "custom_lora_add_kernel_16x16" in strategies
    assert "custom_lora_add_kernel_32x8" in strategies
    assert "shape_aware_addmm" in strategies
    assert "aten_decomposed_explicit_intermediate" in strategies
    assert "aten_addmm_fused_contiguous" in strategies
    assert "aten_mm_addmm_fused_contiguous" in strategies
    assert "aten_addmm_fused_strided_bt" in strategies
    assert "aten_gemm_plus_custom_rank16_add" in strategies
    addmm = [spec for spec in specs if "addmm" in spec.strategy_name]
    assert addmm
    assert all(("torch::addmm" in spec.source or "addmm_" in spec.source) for spec in addmm)
    cublas = [spec for spec in specs if spec.strategy_name.startswith("cublas_sgemm")]
    assert cublas
    assert all("cublasSgemm" in spec.source for spec in cublas)
    assert all("library_fragment:cublas_sgemm_helpers" in spec.generated_components for spec in cublas)
    inplace = [spec for spec in specs if "inplace" in spec.strategy_name]
    assert inplace
    assert all("addmm_" in spec.source for spec in inplace)
    custom = [spec for spec in specs if spec.strategy_name.startswith("custom_lora_add_kernel")]
    assert custom
    assert all("add_rank16_kernel" in spec.source for spec in custom)
    shape_aware = [spec for spec in specs if spec.strategy_name == "shape_aware_addmm"]
    assert shape_aware
    assert "if (d <= 3840)" in shape_aware[0].source
    measured_v2 = generator.generate_measured_shape_aware_v2(
        {
            "small": "cublas_sgemm_three_stage",
            "mid": "aten_addmm_out_strided_bt",
            "large": "cublas_sgemm_strided_b_no_transpose",
        }
    )
    assert measured_v2.strategy_name == "measured_shape_aware_v2"
    assert "if (d <= 3840)" in measured_v2.source
    assert "if (d <= 4352)" in measured_v2.source
    assert "library_fragment:cublas_sgemm_helpers" in measured_v2.generated_components
    assert all(spec.generated_components for spec in specs)
    assert all(spec.decomposition for spec in specs)
    assert all(spec.validation_metadata["source_assembly"] == "strategy_plan_plus_generated_components" for spec in specs)


def test_candidate_write_uses_candidates_directory(tmp_path: Path) -> None:
    generator = CandidateGenerator(tmp_path)
    spec = generator.generate(max_candidates=1)[0]
    path = generator.write_candidate(spec)
    assert path.parent == tmp_path
    assert path.name.endswith(".cu")
    assert path.read_text(encoding="utf-8") == spec.source


def test_default_d_values_cover_public_range(monkeypatch) -> None:
    monkeypatch.delenv("LORA_D_VALUES", raising=False)
    parser = build_parser()
    args = parser.parse_args([])
    assert parse_int_list(args.d_values, []) == [3584, 4096, 4608]


def test_invalid_candidate_does_not_overwrite_best(tmp_path: Path) -> None:
    optimized = tmp_path / "optimized_lora.cu"
    optimized.write_text("best", encoding="utf-8")
    bad_source = tmp_path / "bad.cu"
    bad_source.write_text("bad", encoding="utf-8")
    manager = BestManager(optimized)
    manager.initialize(optimized, median_ms=10.0, speedup=1.0)
    decision = manager.maybe_promote(
        candidate_id="bad",
        strategy="broken",
        source_path=bad_source,
        harness_status="ok",
        result={
            "status": "ok",
            "correct": False,
            "median_ms": 1.0,
            "per_d": [{"d": 3584, "correct": False}],
        },
    )
    assert decision.promoted is False
    assert "correctness_failed" in (decision.reject_reason or "")
    assert optimized.read_text(encoding="utf-8") == "best"


def test_near_tie_candidate_does_not_overwrite_best(tmp_path: Path) -> None:
    optimized = tmp_path / "optimized_lora.cu"
    optimized.write_text("best", encoding="utf-8")
    candidate = tmp_path / "candidate.cu"
    candidate.write_text("candidate", encoding="utf-8")
    manager = BestManager(optimized, min_improvement_fraction=0.002)
    manager.initialize(optimized, median_ms=10.0, speedup=1.0)
    decision = manager.maybe_promote(
        candidate_id="near_tie",
        strategy="aten_addmm_inplace_strided_bt",
        source_path=candidate,
        harness_status="ok",
        result={
            "status": "ok",
            "correct": True,
            "median_ms": 9.99,
            "speedup_vs_reference": 1.001,
            "per_d": [{"d": 3584, "correct": True}],
        },
    )
    assert decision.promoted is False
    assert "not_faster_than_current_best_with_margin" in (decision.reject_reason or "")
    assert optimized.read_text(encoding="utf-8") == "best"


def test_candidate_metadata_can_be_written_to_optimization_log(tmp_path: Path) -> None:
    spec = CandidateGenerator(tmp_path).generate(max_candidates=1)[0]
    logger = JsonlLogger(tmp_path / "optimization_log.jsonl")
    logger.log("candidate_generated", **spec.metadata())
    record = json.loads((tmp_path / "optimization_log.jsonl").read_text(encoding="utf-8"))
    assert record["event"] == "candidate_generated"
    assert record["candidate_id"] == spec.candidate_id
    assert record["generated_components"] == spec.generated_components
    assert record["decomposition"] == spec.decomposition


def test_summary_schema_records_best_and_tables(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.json"
    payload = {
        "final_best": {"candidate_id": "optimized_lora_initial", "strategy_name": "aten_baseline"},
        "baseline_only": True,
        "custom_candidate_promoted": False,
        "tested_d_values": [3584, 4096, 4608],
        "best_runtime_table": [],
        "correctness_table": [],
        "optimization_attempts_count": 0,
        "optimized_lora_cu": "optimized_lora.cu",
    }
    write_report(summary_path, payload)
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["final_best"]["candidate_id"] == "optimized_lora_initial"
    assert loaded["baseline_only"] is True
    assert loaded["custom_candidate_promoted"] is False
    assert loaded["tested_d_values"] == [3584, 4096, 4608]


def test_result_summarizers_extract_methodology_fields() -> None:
    payload = {
        "correct": True,
        "median_ms": 12.5,
        "speedup_vs_reference": 1.2,
        "d_values": [3584],
        "per_d": [{"max_abs_err": 1e-6, "rel_l2_err": 2e-7}],
    }
    correctness = CorrectnessChecker().summarize(payload)
    benchmark = BenchmarkRunner().summarize(payload)
    assert correctness["correct"] is True
    assert correctness["max_abs_err"] == 1e-6
    assert correctness["rel_l2_err"] == 2e-7
    assert correctness["correctness_per_d"][0]["d"] is None
    assert benchmark["median_ms"] == 12.5
    assert benchmark["speedup_vs_reference"] == 1.2
    assert benchmark["d_values"] == [3584]
    assert benchmark["runtime_per_d"][0]["baseline_ms"] is None


def test_api_advisor_disabled_without_env(monkeypatch) -> None:
    monkeypatch.delenv("LORA_USE_API", raising=False)
    result = LLMStrategyAdvisor().propose(summary={}, recent_log_lines=[], top_candidates=[])
    assert result.enabled is False
    assert result.success is False
    assert "api_advisor_disabled" in result.warnings


def test_api_advisor_enabled_without_key_falls_back(monkeypatch) -> None:
    monkeypatch.setenv("LORA_USE_API", "1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://example.invalid")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    result = LLMStrategyAdvisor().propose(summary={}, recent_log_lines=[], top_candidates=[])
    assert result.enabled is True
    assert result.success is False
    assert "api_advisor_missing_config" in result.warnings


def test_api_markdown_fenced_json_parses_and_validates() -> None:
    payload = parse_strategy_json(
        """```json
        {"strategies":[{"strategy_name":"stream_overlap_addmm","hypothesis":"overlap independent GEMMs","body_template_id":"aten_stream_overlap","parameters":{"contiguous_bt":true,"inplace_addmm":true,"use_stream_overlap":true},"expected_benefit":"may hide low-rank latency","risk":"overlap may not help","expected_shapes":[3584,4096,4608]}]}
        ```"""
    )
    result = validate_payload(payload)
    assert result.success is True
    assert result.accepted_strategy_count == 1
    assert result.plans[0].body_template_id == "aten_stream_overlap"


def test_api_non_json_is_rejected() -> None:
    try:
        parse_strategy_json("not json at all")
    except json.JSONDecodeError:
        pass
    else:  # pragma: no cover
        raise AssertionError("non-json advisor output should fail parsing")


def test_api_full_cuda_source_is_rejected() -> None:
    result = validate_payload(
        {
            "strategies": [
                {
                    "strategy_name": "bad_source",
                    "hypothesis": "#include <torch/extension.h>\ntorch::Tensor forward(...)",
                    "body_template_id": "aten_addmm",
                    "parameters": {},
                    "expected_benefit": "bad",
                    "risk": "bad",
                    "expected_shapes": [3584, 4096, 4608],
                }
            ]
        }
    )
    assert result.success is False
    assert result.rejected[0].reason == "source_like_payload_rejected"


def test_api_strategy_schema_validation_and_candidate_synthesis(tmp_path: Path) -> None:
    result = validate_payload(
        {
            "strategies": [
                {
                    "strategy_name": "addmm_out_mm",
                    "hypothesis": "try mm dispatch and strided Bt",
                    "body_template_id": "aten_addmm_out",
                    "parameters": {"use_mm": True, "contiguous_bt": False, "unknown": True},
                    "expected_benefit": "lower dispatch overhead",
                    "risk": "may match matmul exactly",
                    "expected_shapes": [3584, 4096, 4608],
                },
                {
                    "strategy_name": "unsupported",
                    "hypothesis": "bad",
                    "body_template_id": "rewrite_full_gemm",
                    "parameters": {},
                    "expected_benefit": "bad",
                    "risk": "bad",
                    "expected_shapes": [4096],
                },
            ]
        }
    )
    assert result.accepted_strategy_count == 1
    assert result.rejected_strategy_count == 1
    assert "ignored_unknown_parameter:unknown" in result.warnings
    spec = CandidateGenerator(tmp_path).synthesize_external_plans(result.plans)[0]
    assert spec.validation_metadata["origin"] == "api_strategy_advisor"
    assert spec.validation_metadata["body_template_id"] == "aten_addmm_out"
    assert "torch::mm" in spec.source
    assert "PYBIND11_MODULE" in spec.source


def test_api_candidate_cannot_bypass_selector(tmp_path: Path) -> None:
    optimized = tmp_path / "optimized_lora.cu"
    optimized.write_text("best", encoding="utf-8")
    candidate = tmp_path / "api_candidate.cu"
    candidate.write_text("api", encoding="utf-8")
    manager = BestManager(optimized)
    manager.initialize(optimized, median_ms=10.0, speedup=1.0)
    decision = manager.maybe_promote(
        candidate_id="candidate_api_000_stream",
        strategy="api_stream_overlap_addmm",
        source_path=candidate,
        harness_status="ok",
        result={
            "status": "ok",
            "correct": False,
            "median_ms": 1.0,
            "per_d": [{"d": 3584, "correct": False}],
        },
    )
    assert decision.promoted is False
    assert optimized.read_text(encoding="utf-8") == "best"


def test_api_log_payload_does_not_include_key() -> None:
    cfg = AdvisorConfig(
        enabled=False,
        api_key="SECRET_KEY_SHOULD_NOT_APPEAR",
        base_url="http://localhost:8080",
        model="gpt-test",
        wire_api="responses",
        reasoning_effort="xhigh",
        disable_response_storage=True,
    )
    result = LLMStrategyAdvisor(cfg).propose(summary={}, recent_log_lines=[], top_candidates=[])
    encoded = json.dumps(result.log_payload())
    assert "SECRET_KEY_SHOULD_NOT_APPEAR" not in encoded
