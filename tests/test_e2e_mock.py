import json
import subprocess
from pathlib import Path


def test_mock_end_to_end_generates_results(tmp_path: Path) -> None:
    spec_path = tmp_path / "target_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "targets": ["dram_latency_cycles", "actual_boost_clock_mhz", "bottleneck_analysis"],
                "run": "./sample_workload",
            }
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            "python3",
            "main.py",
            "--spec",
            str(spec_path),
            "--output-dir",
            str(tmp_path / "outputs"),
            "--allow-mock",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    result_payload = json.loads((tmp_path / "outputs" / "results.json").read_text(encoding="utf-8"))
    assert result_payload["dram_latency_cycles"] == 441
    assert result_payload["actual_boost_clock_mhz"] == 826
    assert result_payload["bottleneck_analysis"]["classification"] == "memory-bound"
    generated_files = list((tmp_path / "outputs" / "generated").glob("*.cu"))
    assert generated_files
