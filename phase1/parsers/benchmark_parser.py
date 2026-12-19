"""Parser for benchmark JSON outputs."""

from __future__ import annotations

import json
from numbers import Number
from pathlib import Path

from phase1.models.analysis import ParsedBenchmarkOutput


class BenchmarkParser:
    """Parse benchmark stdout or artifacts into a normalized structure."""

    def parse_file(self, path: Path) -> ParsedBenchmarkOutput:
        return self.parse_text(path.read_text(encoding="utf-8"))

    def parse_text(self, text: str) -> ParsedBenchmarkOutput:
        payload = json.loads(text)
        primary = payload.get("result", payload)
        if not isinstance(primary, dict):
            raise ValueError("benchmark output must be a JSON object")

        measurements, parser_metadata = self._extract_measurements(primary)
        metadata = dict(primary.get("metadata", payload.get("metadata", {})))
        metadata.update(parser_metadata)
        return ParsedBenchmarkOutput(
            benchmark=primary.get("benchmark", payload.get("benchmark", "unknown")),
            unit=primary.get("unit", payload.get("unit")),
            measurements=measurements,
            metadata=metadata,
        )

    def _extract_measurements(self, payload: dict[str, object]) -> tuple[list[dict[str, object]], dict[str, object]]:
        measurements = payload.get("measurements")
        if measurements is None and isinstance(payload.get("result"), dict):
            nested_result = payload["result"]
            measurements = nested_result.get("measurements") if isinstance(nested_result, dict) else None

        if measurements is not None:
            if not isinstance(measurements, list):
                raise ValueError("benchmark output must provide a list of measurements")
            normalized = [self._normalize_measurement(item, payload) for item in measurements if isinstance(item, dict)]
            if normalized:
                return normalized, {"parser_normalization": "explicit_measurements"}

        derived = self._derive_measurements_from_payload(payload)
        if derived:
            return derived, {"parser_normalization": "derived_measurements"}
        return [], {"parser_normalization": "empty_measurements"}

    def _normalize_measurement(self, measurement: dict[str, object], payload: dict[str, object]) -> dict[str, object]:
        normalized = dict(measurement)
        if "name" in normalized and "value" in normalized:
            name = str(normalized["name"])
            normalized.setdefault(name, normalized["value"])
            normalized.setdefault("unit", normalized.get("unit", payload.get("unit")))
        return normalized

    def _derive_measurements_from_payload(self, payload: dict[str, object]) -> list[dict[str, object]]:
        if isinstance(payload.get("value"), Number):
            name = str(payload.get("name", payload.get("target", "value")))
            value = float(payload["value"])
            unit = payload.get("unit")
            return [{"name": name, "value": value, "unit": unit, name: value}]

        reserved = {
            "benchmark",
            "unit",
            "metadata",
            "notes",
            "warnings",
            "target",
            "result",
            "measurements",
            "name",
            "value",
        }
        derived: list[dict[str, object]] = []
        unit = payload.get("unit")
        for key, value in payload.items():
            if key in reserved or not isinstance(value, Number):
                continue
            numeric_value = float(value)
            derived.append({"name": key, "value": numeric_value, "unit": unit, key: numeric_value})
        return derived
