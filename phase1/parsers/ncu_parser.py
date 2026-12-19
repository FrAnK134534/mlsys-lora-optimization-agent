"""Parser for Nsight Compute CSV output."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

from phase1.models.analysis import ParsedNcuReport


class NcuParser:
    """Parse ncu CSV output into aggregated metric values."""

    REQUIRED_COLUMNS = {"Kernel Name", "Metric Name", "Metric Value"}

    def parse_file(self, path: Path) -> ParsedNcuReport:
        return self.parse_text(path.read_text(encoding="utf-8"))

    def parse_text(self, text: str) -> ParsedNcuReport:
        rows = self._load_rows(text)
        metrics_by_name: dict[str, list[float]] = defaultdict(list)
        kernels: list[str] = []
        for row in rows:
            metric_name = row.get("Metric Name", "").strip()
            raw_value = row.get("Metric Value", "")
            parsed_value = self._parse_number(raw_value)
            if metric_name and parsed_value is not None:
                metrics_by_name[metric_name].append(parsed_value)
            kernel_name = row.get("Kernel Name", "").strip()
            if kernel_name and kernel_name not in kernels:
                kernels.append(kernel_name)
        metrics = {
            metric_name: sum(values) / len(values)
            for metric_name, values in metrics_by_name.items()
            if values
        }
        return ParsedNcuReport(metrics=metrics, kernels=kernels, rows=rows)

    def _load_rows(self, text: str) -> list[dict[str, Any]]:
        filtered_lines = [
            line
            for line in text.splitlines()
            if line.strip() and not line.strip().startswith("==")
        ]
        for index, line in enumerate(filtered_lines):
            if "Metric Name" in line and "Metric Value" in line:
                csv_text = "\n".join(filtered_lines[index:])
                reader = csv.DictReader(csv_text.splitlines())
                if not reader.fieldnames or not self.REQUIRED_COLUMNS.issubset(reader.fieldnames):
                    break
                return [dict(row) for row in reader]
        raise ValueError("could not locate a valid ncu CSV table")

    def _parse_number(self, raw: str) -> float | None:
        cleaned = raw.strip().replace(",", "")
        if not cleaned or cleaned in {"N/A", "nan", "NaN"}:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None
