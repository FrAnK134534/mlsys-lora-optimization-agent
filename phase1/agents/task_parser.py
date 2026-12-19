"""TaskParserAgent for target_spec.json inputs."""

from __future__ import annotations

import json
from pathlib import Path

from phase1.models.task_spec import TaskSpec


class TaskParserAgent:
    """Load and validate the task specification consumed by the framework."""

    def __init__(self, logger=None) -> None:
        self.logger = logger

    def parse(self, path: Path) -> TaskSpec:
        payload = json.loads(path.read_text(encoding="utf-8"))
        targets = payload.get("targets")
        run = payload.get("run")
        if not isinstance(targets, list) or not targets or not all(
            isinstance(item, str) and item for item in targets
        ):
            raise ValueError("target_spec.json must define a non-empty string list in `targets`")
        if run is not None and not isinstance(run, str):
            raise ValueError("`run` must be a string when provided")
        spec = TaskSpec(targets=targets, run=run, source_path=path, raw=payload)
        if self.logger:
            self.logger.log("task_spec_parsed", task_spec=spec)
        return spec
