import json
from pathlib import Path

from phase1.agents.metric_analyzer import MetricAnalyzer
from phase1.agents.profiling_agent import ProfilingAgent
from phase1.models.analysis import EnvironmentReport, ExecutionContext, OutputPaths
from phase1.models.task_spec import PlannedTarget, TaskSpec
from phase1.runners.ncu_runner import NcuRunner


def test_profiling_agent_returns_raw_metric_value(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("phase1.runners.ncu_runner.shutil.which", lambda _: None)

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
        allow_mock=True,
        strict=False,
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

    metric_sets = json.loads(Path("phase1/configs/metric_sets.json").read_text(encoding="utf-8"))
    agent = ProfilingAgent(NcuRunner(metric_sets=metric_sets), MetricAnalyzer())
    result = agent.run(
        TaskSpec(targets=["dram__bytes_read.sum.per_second"], run="./sample_workload"),
        PlannedTarget(
            target="dram__bytes_read.sum.per_second",
            route="profiling",
            strategy="raw_metric_profile",
            config={
                "metric_set": "dram__bytes_read.sum.per_second",
                "metric_name": "dram__bytes_read.sum.per_second",
                "mock_output": "phase1/mocks/sample_ncu/sample_profile.csv",
            },
        ),
        context,
    )

    assert result.mode == "mock_profile"
    assert result.value == 987000000000.0
    assert result.evidence["metric_name"] == "dram__bytes_read.sum.per_second"
