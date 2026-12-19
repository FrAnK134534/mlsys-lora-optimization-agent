"""MetricAnalyzer for roofline-style profiling diagnosis."""

from __future__ import annotations

from phase1.models.analysis import ProfilingAnalysis


class MetricAnalyzer:
    """Classify operator behavior using a small, explicit rule set."""

    DRAM_KEY = "dram__throughput.avg.pct_of_peak_sustained_elapsed"
    L2_KEY = "l2__throughput.avg.pct_of_peak_sustained_elapsed"
    SM_KEY = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
    OVERALL_KEY = "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"
    TENSOR_KEY = "sm__pipe_tensor_op_hmma_cycle_active.avg.pct_of_peak_sustained_active"
    FMA_KEY = "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"
    MAX_WARPS_KEY = "sm__maximum_warps_per_active_cycle_pct"
    ACTIVE_WARPS_KEY = "sm__warps_active.avg.pct_of_peak_sustained_active"

    def analyze(self, metrics: dict[str, float]) -> ProfilingAnalysis:
        classification, primary_bottleneck, rule_hits = self._classify(metrics)
        notes: list[str] = []
        warnings: list[str] = []

        dram_note = self._dram_rule(metrics)
        if dram_note:
            notes.append(dram_note)

        tensor_note = self._tensor_rule(metrics, classification)
        if tensor_note:
            notes.append(tensor_note)

        occupancy_note = self._occupancy_rule(metrics)
        if occupancy_note:
            notes.append(occupancy_note)

        if len(metrics) < 3:
            warnings.append("few profiler metrics were available; diagnosis confidence is limited")

        supporting_metrics = {
            key: metrics[key]
            for key in (
                self.DRAM_KEY,
                self.L2_KEY,
                self.SM_KEY,
                self.OVERALL_KEY,
                self.TENSOR_KEY,
                self.FMA_KEY,
                self.MAX_WARPS_KEY,
                self.ACTIVE_WARPS_KEY,
            )
            if key in metrics
        }
        return ProfilingAnalysis(
            classification=classification,
            primary_bottleneck=primary_bottleneck,
            supporting_metrics=supporting_metrics,
            notes=notes,
            warnings=warnings,
            rule_hits=rule_hits,
        )

    def _classify(self, metrics: dict[str, float]) -> tuple[str, str, list[str]]:
        dram = metrics.get(self.DRAM_KEY)
        l2 = metrics.get(self.L2_KEY)
        sm = metrics.get(self.SM_KEY)
        overall = metrics.get(self.OVERALL_KEY)
        memory_proxy = max([value for value in (dram, l2) if value is not None], default=None)
        compute_proxy = sm

        if overall is not None and overall < 35:
            return "underutilized", "low_device_utilization", ["overall throughput below 35%"]

        if memory_proxy is not None and compute_proxy is not None:
            if memory_proxy >= compute_proxy + 15:
                primary = "dram_bandwidth" if dram is not None and dram >= 70 else "memory_hierarchy"
                return "memory-bound", primary, ["memory throughput materially exceeds compute throughput"]
            if compute_proxy >= memory_proxy + 15:
                return "compute-bound", "compute_pipeline", ["compute throughput materially exceeds memory throughput"]
            if max(memory_proxy, compute_proxy) < 40:
                return "underutilized", "low_device_utilization", ["both compute and memory throughput are low"]
            return "inconclusive", "balanced", ["compute and memory throughput are relatively balanced"]

        return "inconclusive", "insufficient_metrics", ["missing compute or memory throughput metrics"]

    def _dram_rule(self, metrics: dict[str, float]) -> str | None:
        dram = metrics.get(self.DRAM_KEY)
        if dram is not None and dram >= 80:
            return "DRAM throughput is near the sustained peak, suggesting an external memory bandwidth bottleneck."
        l2 = metrics.get(self.L2_KEY)
        if l2 is not None and l2 >= 75 and (dram or 0) < 60:
            return "L2 traffic is high relative to DRAM traffic, which may indicate reuse pressure inside the cache hierarchy."
        return None

    def _tensor_rule(self, metrics: dict[str, float], classification: str) -> str | None:
        tensor = metrics.get(self.TENSOR_KEY)
        fma = metrics.get(self.FMA_KEY)
        sm = metrics.get(self.SM_KEY)
        if classification == "compute-bound" and sm is not None and sm >= 60 and tensor is not None and tensor < 20:
            if fma is not None and fma >= 20:
                return "Tensor Core utilization is low while scalar/FMA pipelines are active, so matrix-style work may not be using Tensor Cores effectively."
            return "Tensor Core utilization is low for a compute-heavy kernel."
        return None

    def _occupancy_rule(self, metrics: dict[str, float]) -> str | None:
        theoretical = metrics.get(self.MAX_WARPS_KEY)
        achieved = metrics.get(self.ACTIVE_WARPS_KEY)
        if theoretical is None or achieved is None:
            return None
        if theoretical >= 60 and theoretical - achieved >= 20:
            return "Maximum warp capacity is much higher than achieved active warps, suggesting occupancy or latency-hiding issues."
        return None
