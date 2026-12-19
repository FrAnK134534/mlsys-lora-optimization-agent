"""Small utilities for the Phase 2 LoRA optimization workflow."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def ensure_dirs(root: Path) -> None:
    for name in ("candidates", "logs", "compile", "benchmark_results"):
        (root / "phase2" / "runtime" / name).mkdir(parents=True, exist_ok=True)


def json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


class JsonlLogger:
    """Append-only JSONL logger used for reproducible optimization traces."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **payload: Any) -> None:
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "event": event,
            **payload,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=json_default, sort_keys=True) + "\n")


def parse_int_list(value: str | None, default: list[int]) -> list[int]:
    if not value:
        return default
    parsed: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if part:
            parsed.append(int(part))
    return parsed or default


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def seconds_left(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())
