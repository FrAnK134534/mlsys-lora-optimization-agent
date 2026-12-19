from pathlib import Path

from phase1.agents.planner import PlannerAgent
from phase1.models.task_spec import TaskSpec


def test_planner_routes_benchmark_and_profiling_targets() -> None:
    planner = PlannerAgent(Path("phase1/configs/target_strategy_map.json"))

    plans = planner.plan(
        TaskSpec(
            targets=["dram_latency_cycles", "bottleneck_analysis"],
            run="./sample_workload",
        )
    )

    assert plans[0].route == "benchmark"
    assert plans[0].strategy == "pointer_chasing_latency"
    assert "benchmark_source" not in plans[0].config
    assert plans[1].route == "profiling"
    assert plans[1].strategy == "bottleneck_analysis"


def test_planner_selects_l2_generation_strategy() -> None:
    planner = PlannerAgent(Path("phase1/configs/target_strategy_map.json"))

    plans = planner.plan(TaskSpec(targets=["l2_cache_capacity_kb"], run=None))

    assert plans[0].route == "benchmark"
    assert plans[0].strategy == "l2_cache_size_sweep"


def test_planner_routes_launch_sm_count_to_benchmark_codegen() -> None:
    planner = PlannerAgent(Path("phase1/configs/target_strategy_map.json"))

    plans = planner.plan(TaskSpec(targets=["launch__sm_count"], run=None))

    assert plans[0].route == "benchmark"
    assert plans[0].strategy == "launch_sm_count_probe"


def test_planner_routes_raw_ncu_metric_targets_to_profiling() -> None:
    planner = PlannerAgent(Path("phase1/configs/target_strategy_map.json"))

    plans = planner.plan(TaskSpec(targets=["sm__warps_active.avg.pct_of_peak_sustained_active"], run="./sample_workload"))

    assert plans[0].route == "profiling"
    assert plans[0].strategy == "raw_metric_profile"
    assert plans[0].config["metric_name"] == "sm__warps_active.avg.pct_of_peak_sustained_active"


def test_planner_prefers_exact_benchmark_alias_for_dram_byte_rate_targets() -> None:
    planner = PlannerAgent(Path("phase1/configs/target_strategy_map.json"))

    plans = planner.plan(TaskSpec(targets=["dram__bytes_read.sum.per_second"], run=None))

    assert plans[0].route == "benchmark"
    assert plans[0].strategy == "dram_bytes_read_per_second_probe"


def test_planner_never_routes_metric_like_targets_to_profiling_without_run() -> None:
    planner = PlannerAgent(Path("phase1/configs/target_strategy_map.json"))

    plans = planner.plan(TaskSpec(targets=["sm__warps_active.avg.pct_of_peak_sustained_active"], run=None))

    assert plans[0].route == "benchmark"
    assert plans[0].strategy == "generic_hardware_metric_probe"
    assert plans[0].config["profiling_allowed"] is False
    assert plans[0].config["fallback_used"] is True
    assert "no run field" in plans[0].config["why_not_profiling"]


def test_planner_routes_unknown_target_to_generic_benchmark_fallback() -> None:
    planner = PlannerAgent(Path("phase1/configs/target_strategy_map.json"))

    plans = planner.plan(TaskSpec(targets=["mystery__hardware_counter"], run=None))

    assert plans[0].route == "benchmark"
    assert plans[0].strategy == "generic_hardware_metric_probe"
    assert plans[0].config["normalized_target"] == "mystery__hardware_counter"
    assert plans[0].config["routing_path"] == "metric_like_benchmark_fallback_no_run"
