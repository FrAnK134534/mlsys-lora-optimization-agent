"""Subprocess execution helpers."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(slots=True)
class CommandResult:
    """Captured result of a subprocess invocation."""

    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


class ExecRunner:
    """Thin wrapper around subprocess for consistent capture."""

    def run(
        self,
        command: str | Sequence[str],
        cwd: Path | None = None,
        timeout: int | None = None,
    ) -> CommandResult:
        argv = list(command) if not isinstance(command, str) else shlex.split(command)
        try:
            completed = subprocess.run(
                argv,
                cwd=str(cwd) if cwd else None,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            return CommandResult(
                command=argv,
                returncode=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
            )
        except subprocess.TimeoutExpired as error:
            stdout = error.stdout if isinstance(error.stdout, str) else (error.stdout or b"").decode("utf-8", errors="replace")
            stderr = error.stderr if isinstance(error.stderr, str) else (error.stderr or b"").decode("utf-8", errors="replace")
            return CommandResult(
                command=argv,
                returncode=124,
                stdout=stdout,
                stderr=stderr or f"command timed out after {timeout} seconds",
                timed_out=True,
            )
        except FileNotFoundError as error:
            return CommandResult(command=argv, returncode=127, stdout="", stderr=str(error))
