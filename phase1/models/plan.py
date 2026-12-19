"""Planning and code-generation models for benchmark execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class StrategySpec:
    """Design-level benchmark strategy description, not runtime source code."""

    name: str
    probe_family: str
    design_brief: str
    constraints: list[str]
    expected_measurements: list[str]
    compiler_flags: list[str] = field(default_factory=list)
    runtime_args: list[str] = field(default_factory=lambda: ["--json"])
    warmup_runs: int = 1
    repeat_runs: int = 3
    max_codegen_attempts: int = 2
    output_unit: str | None = None
    value_key: str | None = None
    mock_output: str | None = None
    generator_hints: dict[str, Any] = field(default_factory=dict)
    ncu_assist: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CodegenRequest:
    """Input to the benchmark code-generation agent."""

    target: str
    attempt_index: int
    strategy: StrategySpec
    prior_failures: list[str] = field(default_factory=list)
    prior_measurements: list[dict[str, Any]] = field(default_factory=list)
    compile_constraints: list[str] = field(default_factory=list)


@dataclass(slots=True)
class GeneratedBenchmarkCandidate:
    """A generated CUDA benchmark candidate ready to be compiled."""

    target: str
    attempt_index: int
    strategy_name: str
    file_name: str
    source_code: str
    rationale: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExecutionAttemptRecord:
    """Artifacts and outcomes from one benchmark execution attempt."""

    target: str
    attempt_index: int
    source_path: Path
    binary_path: Path
    compile_ok: bool
    compile_log_path: Path
    run_log_path: Path
    ncu_trace_path: Path | None = None
    used_mock: bool = False
    compile_command: list[str] = field(default_factory=list)
    run_commands: list[list[str]] = field(default_factory=list)
    parse_ok: bool = False
    failure_stage: str | None = None
    notes: list[str] = field(default_factory=list)
    measurements: list[dict[str, Any]] = field(default_factory=list)
