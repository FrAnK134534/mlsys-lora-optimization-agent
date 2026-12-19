"""Output-path helpers."""

from __future__ import annotations

from pathlib import Path

from phase1.models.analysis import OutputPaths


def ensure_output_paths(root: Path, final_report_path: Path | None = None) -> OutputPaths:
    """Create the expected output directory layout."""

    root.mkdir(parents=True, exist_ok=True)
    generated_dir = root / "generated"
    logs_dir = root / "logs"
    traces_dir = root / "traces"
    intermediate_dir = root / "intermediate"
    for directory in (generated_dir, logs_dir, traces_dir, intermediate_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return OutputPaths(
        root=root,
        final_report_path=final_report_path,
        generated_dir=generated_dir,
        logs_dir=logs_dir,
        traces_dir=traces_dir,
        intermediate_dir=intermediate_dir,
        results_json=root / "results.json",
        summary_json=root / "summary.json",
        execution_log_jsonl=root / "execution_log.jsonl",
    )
