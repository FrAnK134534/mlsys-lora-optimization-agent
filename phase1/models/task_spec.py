"""Input task models for the GPU probing framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class TaskSpec:
    """Normalized representation of the evaluation input."""

    targets: list[str]
    run: str | None = None
    source_path: Path | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PlannedTarget:
    """A single target routed to a concrete execution strategy."""

    target: str
    route: str
    strategy: str
    config: dict[str, Any] = field(default_factory=dict)
