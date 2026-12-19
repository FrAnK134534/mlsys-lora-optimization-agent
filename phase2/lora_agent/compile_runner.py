"""Subprocess runner for the local PyTorch extension harness."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class HarnessResult:
    ok: bool
    status: str
    payload: dict[str, Any]
    stdout: str
    stderr: str
    returncode: int


class HarnessRunner:
    """Run compile, correctness, and benchmark in an isolated Python process."""

    def __init__(self, repo_root: Path, *, compile_root: Path, results_root: Path) -> None:
        self.repo_root = repo_root
        self.compile_root = compile_root
        self.results_root = results_root
        self.compile_root.mkdir(parents=True, exist_ok=True)
        self.results_root.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self,
        source: Path,
        *,
        tag: str,
        d_values: list[int],
        warmup: int,
        iters: int,
        timeout_seconds: int,
    ) -> HarnessResult:
        output_json = self.results_root / f"{tag}.json"
        cmd = [
            sys.executable,
            str(self.repo_root / "tests" / "local_harness.py"),
            "--source",
            str(source),
            "--tag",
            tag,
            "--d-values",
            ",".join(str(v) for v in d_values),
            "--warmup",
            str(warmup),
            "--iters",
            str(iters),
            "--build-root",
            str(self.compile_root),
            "--output-json",
            str(output_json),
        ]
        try:
            completed = subprocess.run(
                cmd,
                cwd=self.repo_root,
                text=True,
                capture_output=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            return HarnessResult(
                ok=False,
                status="timeout",
                payload={"status": "timeout", "error": str(error)},
                stdout=error.stdout or "",
                stderr=error.stderr or "",
                returncode=124,
            )

        payload: dict[str, Any]
        if output_json.exists():
            try:
                payload = json.loads(output_json.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = {"status": "invalid_json", "raw_output_path": str(output_json)}
        else:
            payload = self._parse_stdout_json(completed.stdout)
        status = str(payload.get("status", "unknown"))
        return HarnessResult(
            ok=completed.returncode == 0 and status == "ok",
            status=status,
            payload=payload,
            stdout=completed.stdout,
            stderr=completed.stderr,
            returncode=completed.returncode,
        )

    @staticmethod
    def _parse_stdout_json(stdout: str) -> dict[str, Any]:
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
        return {"status": "missing_json"}
