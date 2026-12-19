import json
from pathlib import Path

from phase1.agents.reporter import ReportAgent
from phase1.models.analysis import EnvironmentReport, ExecutionContext, OutputPaths, ReliabilityInfo, TargetResult


def _make_context(tmp_path: Path) -> tuple[ExecutionContext, OutputPaths]:
    output_paths = OutputPaths(
        root=tmp_path,
        final_report_path=tmp_path / "output.json",
        generated_dir=tmp_path / "generated",
        logs_dir=tmp_path / "logs",
        traces_dir=tmp_path / "traces",
        intermediate_dir=tmp_path / "intermediate",
        results_json=tmp_path / "results.json",
        summary_json=tmp_path / "summary.json",
        execution_log_jsonl=tmp_path / "execution_log.jsonl",
    )
    for directory in (
        output_paths.generated_dir,
        output_paths.logs_dir,
        output_paths.traces_dir,
        output_paths.intermediate_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    context = ExecutionContext(
        repo_root=Path("."),
        output_paths=output_paths,
        environment_report=EnvironmentReport(
            api_key_configured=False,
            api_key_source=None,
            base_url_configured=False,
            base_model_configured=False,
            llm_base_url="https://api.openai.com/v1",
            llm_base_url_source="default",
            llm_model="gpt-5.4",
            llm_model_source="default",
            llm_api_style="responses",
            llm_mock_mode=True,
            llm_healthcheck_status="not_requested",
            nvcc_available=False,
            ncu_available=False,
            nvidia_smi_available=False,
            gpu_visible=False,
        ),
    )
    return context, output_paths


def test_reporter_writes_results_and_summary(tmp_path: Path) -> None:
    context, output_paths = _make_context(tmp_path)

    result = TargetResult(
        target="dram_latency_cycles",
        route="benchmark",
        strategy="pointer_chasing_latency",
        value=442,
        mode="mock_llm_mock_exec",
        unit="cycles",
        confidence="high",
        reliability=ReliabilityInfo(
            statistic="median",
            sample_count=5,
            spread_pct=1.2,
            confidence="high",
        ),
        evidence={
            "generated_sources": ["generated/dram_latency_cycles_attempt1.cu"],
            "compile_logs": ["logs/dram_latency_cycles_attempt1.compile.log"],
            "attempts": [
                {
                    "attempt_index": 1,
                    "compile_ok": False,
                    "run_commands": [],
                }
            ],
            "selected_attempt_index": 1,
            "used_mock": True,
        },
    )

    ReportAgent().write([result], context)

    assert json.loads(output_paths.results_json.read_text(encoding="utf-8")) == {
        "dram_latency_cycles": 442
    }
    summary = json.loads(output_paths.summary_json.read_text(encoding="utf-8"))
    assert summary["targets"][0]["target"] == "dram_latency_cycles"
    assert summary["environment_summary"]["api_key_configured"] is False
    final_report = json.loads(output_paths.final_report_path.read_text(encoding="utf-8"))
    assert final_report["status"] == "ok"
    assert final_report["results"]["dram_latency_cycles"] == 442
    assert final_report["metadata"]["target_modes"] == ["mock_llm_mock_exec"]
    assert final_report["environment_summary"]["base_model_configured"] is False
    assert final_report["targets"][0]["selection"]["used_mock"] is True


def test_reporter_normalizes_khz_targets_and_proxy_semantics(tmp_path: Path) -> None:
    context, output_paths = _make_context(tmp_path)
    gpu_result = TargetResult(
        target="device__attribute_max_gpu_frequency_khz",
        route="benchmark",
        strategy="sustained_clock_probe",
        value=254.47,
        mode="live_llm_live_exec",
        unit="mhz",
        confidence="high",
        evidence={"selected_strategy": "sustained_clock_probe"},
    )
    mem_result = TargetResult(
        target="device__attribute_max_mem_frequency_khz",
        route="benchmark",
        strategy="sustained_clock_probe",
        value=1123.042,
        mode="live_llm_live_exec",
        unit="mhz",
        confidence="high",
        status="success",
        evidence={"selected_strategy": "sustained_clock_probe"},
    )

    ReportAgent().write([gpu_result, mem_result], context)

    final_report = json.loads(output_paths.final_report_path.read_text(encoding="utf-8"))
    targets = {item["target"]: item for item in final_report["targets"]}

    assert targets["device__attribute_max_gpu_frequency_khz"]["value"] == 254470.0
    assert targets["device__attribute_max_gpu_frequency_khz"]["unit"] == "khz"
    assert targets["device__attribute_max_mem_frequency_khz"]["value"] == 1123042.0
    assert targets["device__attribute_max_mem_frequency_khz"]["unit"] == "khz"
    assert targets["device__attribute_max_mem_frequency_khz"]["status"] == "degraded"
    assert any("proxy" in note.lower() for note in targets["device__attribute_max_mem_frequency_khz"]["notes"])


def test_reporter_marks_pct_targets_as_proxy_results(tmp_path: Path) -> None:
    context, output_paths = _make_context(tmp_path)
    result = TargetResult(
        target="gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
        route="benchmark",
        strategy="global_bandwidth_probe",
        value=829.57,
        mode="live_llm_live_exec",
        unit="gbps",
        confidence="high",
        status="success",
        evidence={"selected_strategy": "global_bandwidth_probe", "fallback_used": True},
    )

    ReportAgent().write([result], context)

    final_report = json.loads(output_paths.final_report_path.read_text(encoding="utf-8"))
    target = final_report["targets"][0]
    assert target["status"] == "degraded"
    assert target["confidence"] == "medium"
    assert any("proxy" in note.lower() for note in target["notes"])
    assert any("proxy" in warning.lower() for warning in target["warnings"])


def test_reporter_applies_bandwidth_consistency_guard_and_fb_annotation(tmp_path: Path) -> None:
    context, output_paths = _make_context(tmp_path)
    read_result = TargetResult(
        target="dram__bytes_read.sum.per_second",
        route="benchmark",
        strategy="dram_bytes_read_per_second_probe",
        value=22_659_200_000,
        mode="live_llm_live_exec",
        unit="bytes_per_second",
        confidence="high",
    )
    write_result = TargetResult(
        target="dram__bytes_write.sum.per_second",
        route="benchmark",
        strategy="dram_bytes_write_per_second_probe",
        value=16_591_400_000_000,
        mode="live_llm_live_exec",
        unit="bytes_per_second",
        confidence="high",
    )
    fb_result = TargetResult(
        target="device__attribute_fb_bus_width",
        route="benchmark",
        strategy="fb_bus_width_infer_probe",
        value=96,
        mode="live_llm_live_exec",
        unit="bits",
        confidence="low",
        status="degraded",
        evidence={"selected_strategy": "fb_bus_width_infer_probe", "fallback_used": True},
    )

    ReportAgent().write([read_result, write_result, fb_result], context)

    final_report = json.loads(output_paths.final_report_path.read_text(encoding="utf-8"))
    targets = {item["target"]: item for item in final_report["targets"]}

    assert targets["dram__bytes_read.sum.per_second"]["confidence"] == "low"
    assert targets["dram__bytes_write.sum.per_second"]["confidence"] == "low"
    assert any(
        "ratio" in warning.lower()
        for warning in targets["dram__bytes_write.sum.per_second"]["warnings"]
    )
    assert any(
        "dram__bytes_read.sum.per_second" in note
        for note in targets["device__attribute_fb_bus_width"]["notes"]
    )
    assert targets["device__attribute_fb_bus_width"]["status"] == "degraded"
