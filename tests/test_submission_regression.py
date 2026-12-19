import json
import subprocess
from pathlib import Path


def test_submission_like_metric_targets_do_not_fail_in_planner(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    target = tmp_path / "target"
    workspace.mkdir()
    target.mkdir()
    spec_path = target / "target_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "targets": [
                    "launch__sm_count",
                    "dram__bytes_read.sum.per_second",
                    "mystery__hardware_counter",
                ]
            }
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            "python3",
            "main.py",
            "--submission-mode",
            "--allow-mock",
            "--spec",
            str(spec_path),
            "--output-dir",
            str(workspace / "artifacts"),
            "--final-report",
            str(workspace / "output.json"),
            "--timeout-seconds",
            "120",
            "--command-timeout-seconds",
            "30",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    output_files = list(workspace.glob("output.*"))
    assert output_files == [workspace / "output.json"]

    output = json.loads((workspace / "output.json").read_text(encoding="utf-8"))
    summary = json.loads((workspace / "artifacts" / "summary.json").read_text(encoding="utf-8"))
    assert output["status"] == "ok"

    targets = {item["target"]: item for item in output["targets"]}
    assert targets["launch__sm_count"]["route"] == "benchmark"
    assert targets["launch__sm_count"]["normalized_target"] == "sm_count_estimate"
    assert targets["launch__sm_count"]["profiling_allowed"] is False

    dram_target = targets["dram__bytes_read.sum.per_second"]
    assert dram_target["route"] == "benchmark"
    assert dram_target["normalized_target"] == "dram_read_bandwidth"
    assert dram_target["selected_strategy"] == "dram_bytes_read_per_second_probe"

    generic_target = targets["mystery__hardware_counter"]
    assert generic_target["route"] == "benchmark"
    assert generic_target["selected_strategy"] == "generic_hardware_metric_probe"
    assert generic_target["fallback_used"] is True
    assert generic_target["status"] in {"degraded", "success"}

    summary_targets = {item["target"]: item for item in summary["targets"]}
    assert summary_targets["mystery__hardware_counter"]["evidence"]["fallback_used"] is True
    assert summary_targets["mystery__hardware_counter"]["evidence"]["has_run_field"] is False
