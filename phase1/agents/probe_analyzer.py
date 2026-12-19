"""ProbeAnalyzer for benchmark result inference."""

from __future__ import annotations

from typing import Any

from phase1.models.analysis import ParsedBenchmarkOutput, ProbeInference
from phase1.utils.stats import top_k_median


class ProbeAnalyzer:
    """Reduce raw benchmark measurements into target-specific samples."""

    def analyze(
        self,
        target: str,
        strategy: str,
        parsed_output: ParsedBenchmarkOutput,
        strategy_config: dict[str, Any],
    ) -> ProbeInference:
        probe_family = str(strategy_config.get("probe_family", strategy))
        if probe_family == "cache_size_sweep":
            return self._infer_cache_size(parsed_output)

        value_key = str(strategy_config.get("value_key", "value"))
        if target in {
            "device__attribute_max_gpu_frequency_khz",
            "device__attribute_max_mem_frequency_khz",
        }:
            samples = self._collect_numeric(parsed_output.measurements, "clock_khz")
            if not samples:
                mhz_samples = self._collect_numeric(parsed_output.measurements, "clock_mhz")
                samples = [sample * 1000.0 for sample in mhz_samples]
                value_key = "clock_khz_from_clock_mhz"
            else:
                value_key = "clock_khz"
        else:
            samples = self._collect_numeric(parsed_output.measurements, value_key)
        if not samples:
            raise ValueError(f"benchmark output for {target} did not contain `{value_key}` values")

        notes: list[str] = []
        warnings: list[str] = []
        evidence = {
            "measurement_count": len(parsed_output.measurements),
            "metadata": parsed_output.metadata,
            "value_key": value_key,
        }

        if probe_family in {"global_bandwidth_probe", "shared_memory_bandwidth_probe"}:
            notes.append("Bandwidth estimates will use a stable-top median during verification.")
            evidence["stable_top_estimate"] = top_k_median(samples)
        elif probe_family == "bank_conflict_probe":
            notes.append("Bank-conflict probe is a baseline implementation and should be validated on real hardware.")
        elif probe_family == "generic_hardware_metric_probe":
            notes.append("Generic fallback probe executed because no precise strategy was available for this target.")
            warnings.append("generic fallback result is low confidence and should be interpreted as degraded evidence")

        return ProbeInference(
            samples=samples,
            unit=parsed_output.unit,
            evidence=evidence,
            notes=notes,
            warnings=warnings,
        )

    def _collect_numeric(self, measurements: list[dict[str, Any]], key: str) -> list[float]:
        values: list[float] = []
        for measurement in measurements:
            if key in measurement:
                values.append(float(measurement[key]))
        return values

    def _infer_cache_size(self, parsed_output: ParsedBenchmarkOutput) -> ProbeInference:
        rows = [
            {"size_kb": float(item["size_kb"]), "latency_cycles": float(item["latency_cycles"])}
            for item in parsed_output.measurements
            if "size_kb" in item and "latency_cycles" in item
        ]
        rows.sort(key=lambda item: item["size_kb"])
        if len(rows) < 3:
            raise ValueError("cache-size sweep requires at least 3 size/latency points")

        baseline = rows[0]["latency_cycles"]
        inferred_capacity = rows[-1]["size_kb"]
        for previous, current in zip(rows, rows[1:]):
            if baseline > 0 and current["latency_cycles"] >= baseline * 1.6:
                inferred_capacity = previous["size_kb"]
                break

        notes = [
            "L2 cache capacity is inferred from the first strong latency cliff in the size sweep."
        ]
        warnings: list[str] = []
        if inferred_capacity == rows[-1]["size_kb"]:
            warnings.append("no strong cache cliff was detected; reported capacity is a lower-confidence upper bound")

        return ProbeInference(
            samples=[float(inferred_capacity)],
            unit=parsed_output.unit,
            evidence={
                "measurement_count": len(parsed_output.measurements),
                "metadata": parsed_output.metadata,
                "sweep_points": rows,
            },
            notes=notes,
            warnings=warnings,
        )
