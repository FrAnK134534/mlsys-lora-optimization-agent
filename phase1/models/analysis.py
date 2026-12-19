"""Execution and result models shared by the framework."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class OutputPaths:
    """Filesystem layout for generated artifacts."""

    root: Path
    final_report_path: Path | None
    generated_dir: Path
    logs_dir: Path
    traces_dir: Path
    intermediate_dir: Path
    results_json: Path
    summary_json: Path
    execution_log_jsonl: Path


@dataclass(slots=True)
class EnvironmentReport:
    """Detected runtime capabilities and compatibility signals."""

    api_key_configured: bool
    api_key_source: str | None
    base_url_configured: bool
    base_model_configured: bool
    llm_base_url: str
    llm_base_url_source: str
    llm_model: str
    llm_model_source: str
    llm_api_style: str
    llm_mock_mode: bool
    llm_healthcheck_status: str
    nvcc_available: bool
    ncu_available: bool
    nvidia_smi_available: bool
    gpu_visible: bool
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ExecutionContext:
    """Runtime context shared across agents."""

    repo_root: Path
    output_paths: OutputPaths
    allow_mock: bool = True
    strict: bool = False
    submission_mode: bool = False
    resolved_mode: str = "unknown"
    input_spec_path: Path | None = None
    environment_report: EnvironmentReport | None = None
    deadline_monotonic: float | None = None
    command_timeout_seconds: int = 120
    logger: Any | None = None
    completed_results: dict[str, Any] = field(default_factory=dict)

    def remaining_seconds(self) -> int | None:
        """Return remaining global budget in seconds when a deadline is configured."""

        if self.deadline_monotonic is None:
            return None
        remaining = self.deadline_monotonic - time.monotonic()
        return max(1, int(math.floor(remaining)))

    def bounded_timeout(self, preferred_seconds: int | None = None) -> int | None:
        """Clamp a subprocess timeout to the remaining global deadline."""

        timeout = preferred_seconds or self.command_timeout_seconds
        remaining = self.remaining_seconds()
        if remaining is None:
            return timeout
        return max(1, min(timeout, remaining))


@dataclass(slots=True)
class ParsedNcuReport:
    """A reduced view over an ncu CSV trace."""

    metrics: dict[str, float]
    kernels: list[str]
    rows: list[dict[str, Any]]


@dataclass(slots=True)
class ParsedBenchmarkOutput:
    """Normalized benchmark output after parsing."""

    benchmark: str
    unit: str | None
    measurements: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ProbeInference:
    """Reduced numerical view derived from benchmark measurements."""

    samples: list[float]
    unit: str | None
    evidence: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ReliabilityInfo:
    """Robust-statistics summary for repeated measurements."""

    statistic: str
    sample_count: int
    spread_pct: float
    confidence: str
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ProfilingAnalysis:
    """Structured diagnosis from parsed profiler metrics."""

    classification: str
    primary_bottleneck: str
    supporting_metrics: dict[str, float]
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rule_hits: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TargetResult:
    """Final per-target result produced by an agent."""

    target: str
    route: str
    strategy: str
    value: Any
    status: str = "success"
    mode: str = "unknown"
    unit: str | None = None
    confidence: str = "unknown"
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    reliability: ReliabilityInfo | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
