from pathlib import Path

from phase1.agents.task_parser import TaskParserAgent


def test_task_parser_reads_targets_and_run(tmp_path: Path) -> None:
    spec_path = tmp_path / "target_spec.json"
    spec_path.write_text(
        '{"targets": ["dram_latency_cycles", "bottleneck_analysis"], "run": "./demo"}',
        encoding="utf-8",
    )

    parsed = TaskParserAgent().parse(spec_path)

    assert parsed.targets == ["dram_latency_cycles", "bottleneck_analysis"]
    assert parsed.run == "./demo"
    assert parsed.source_path == spec_path
