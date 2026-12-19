"""Nsight Compute runner with mock fallback support."""

from __future__ import annotations

import shlex
import shutil
from pathlib import Path

from phase1.models.analysis import ExecutionContext, ParsedNcuReport
from phase1.parsers.ncu_parser import NcuParser
from phase1.runners.exec_runner import ExecRunner


class NcuRunner:
    """Execute Nsight Compute and parse the resulting CSV."""

    def __init__(
        self,
        metric_sets: dict[str, list[str]],
        parser: NcuParser | None = None,
        exec_runner: ExecRunner | None = None,
    ) -> None:
        self.metric_sets = metric_sets
        self.parser = parser or NcuParser()
        self.exec_runner = exec_runner or ExecRunner()

    def run(
        self,
        run_command: str,
        metric_set: str,
        trace_path: Path,
        stderr_path: Path,
        context: ExecutionContext,
        mock_trace: Path | None = None,
    ) -> tuple[ParsedNcuReport, bool]:
        metrics = self.metric_sets.get(metric_set)
        if metrics is None:
            metrics = [metric_set]
        if shutil.which("ncu") and run_command:
            command = [
                "ncu",
                "--target-processes",
                "all",
                "--csv",
                "--page",
                "raw",
                "--metrics",
                ",".join(metrics),
                *shlex.split(run_command),
            ]
            if context.logger:
                context.logger.log("ncu_invocation_started", command=command, metric_set=metric_set)
            result = self.exec_runner.run(
                command,
                cwd=context.repo_root,
                timeout=context.bounded_timeout(),
            )
            trace_path.write_text(result.stdout, encoding="utf-8")
            stderr_path.write_text(result.stderr, encoding="utf-8")
            if result.returncode == 0:
                try:
                    parsed = self.parser.parse_text(result.stdout)
                except ValueError as error:
                    if context.logger:
                        context.logger.log(
                            "ncu_parse_failed",
                            command=command,
                            trace_path=trace_path,
                            error=str(error),
                        )
                else:
                    if context.logger:
                        context.logger.log("ncu_invocation_succeeded", command=command, trace_path=trace_path)
                    return parsed, False
            if context.logger:
                context.logger.log(
                    "ncu_failed",
                    command=command,
                    returncode=result.returncode,
                    stderr=result.stderr,
                    timed_out=result.timed_out,
                )
        if not context.allow_mock or mock_trace is None:
            raise RuntimeError("ncu execution failed and mock fallback is disabled")
        trace_path.write_text(mock_trace.read_text(encoding="utf-8"), encoding="utf-8")
        stderr_path.write_text(
            "mock fallback used because ncu was unavailable or failed\n",
            encoding="utf-8",
        )
        return self.parser.parse_file(mock_trace), True
