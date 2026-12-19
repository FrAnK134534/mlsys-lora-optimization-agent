"""Compile CUDA micro-benchmarks on demand."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from phase1.runners.exec_runner import ExecRunner


@dataclass(slots=True)
class CompileResult:
    """Structured compilation result for generated CUDA sources."""

    command: list[str]
    ok: bool
    returncode: int
    stdout: str
    stderr: str

    @property
    def message(self) -> str:
        return self.stderr.strip() or self.stdout.strip()


class CompileRunner:
    """Compiles .cu sources into standalone benchmark binaries."""

    def __init__(self, exec_runner: ExecRunner | None = None) -> None:
        self.exec_runner = exec_runner or ExecRunner()

    def nvcc_available(self) -> bool:
        return shutil.which("nvcc") is not None

    def compile(
        self,
        source: Path,
        binary: Path,
        extra_flags: list[str] | None = None,
        timeout: int | None = None,
    ) -> CompileResult:
        if not self.nvcc_available():
            command = self.build_command(source, binary, extra_flags=extra_flags)
            return CompileResult(command=command, ok=False, returncode=127, stdout="", stderr="nvcc not found")
        binary.parent.mkdir(parents=True, exist_ok=True)
        command = self.build_command(source, binary, extra_flags=extra_flags)
        result = self.exec_runner.run(command, cwd=source.parent, timeout=timeout)
        return CompileResult(
            command=result.command,
            ok=result.returncode == 0,
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )

    def build_command(
        self,
        source: Path,
        binary: Path,
        extra_flags: list[str] | None = None,
    ) -> list[str]:
        compile_flags: list[str] = []
        for flag in ["-O3", "-std=c++17", *(extra_flags or [])]:
            if flag not in compile_flags:
                compile_flags.append(flag)
        return [
            "nvcc",
            *compile_flags,
            str(source),
            "-o",
            str(binary),
        ]
