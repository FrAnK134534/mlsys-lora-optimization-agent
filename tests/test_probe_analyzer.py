from pathlib import Path

from phase1.agents.probe_analyzer import ProbeAnalyzer
from phase1.parsers.benchmark_parser import BenchmarkParser


def test_probe_analyzer_inferrs_cache_capacity_from_sweep() -> None:
    parsed = BenchmarkParser().parse_file(Path("phase1/mocks/sample_benchmarks/l2_size_probe.json"))

    inference = ProbeAnalyzer().analyze(
        "l2_cache_capacity_kb",
        "l2_cache_size_sweep",
        parsed,
        {"probe_family": "cache_size_sweep", "value_key": "estimated_l2_kb"},
    )

    assert inference.samples == [6144.0]


def test_probe_analyzer_collects_sm_count_measurement() -> None:
    parsed = BenchmarkParser().parse_file(Path("phase1/mocks/sample_benchmarks/launch_sm_count_probe.json"))

    inference = ProbeAnalyzer().analyze(
        "launch__sm_count",
        "launch_sm_count_probe",
        parsed,
        {"probe_family": "sm_count_probe", "value_key": "sm_count"},
    )

    assert inference.samples == [82.0]


def test_probe_analyzer_uses_clock_khz_for_gpu_frequency_target() -> None:
    parsed = BenchmarkParser().parse_text(
        '{"target":"device__attribute_max_gpu_frequency_khz","unit":"khz","measurements":[{"name":"clock_khz","value":253322.0,"unit":"khz","clock_mhz":253.322,"clock_khz":253322.0}]}'
    )

    inference = ProbeAnalyzer().analyze(
        "device__attribute_max_gpu_frequency_khz",
        "sustained_clock_probe",
        parsed,
        {"probe_family": "sustained_clock_probe", "value_key": "clock_mhz"},
    )

    assert inference.samples == [253322.0]


def test_probe_analyzer_converts_clock_mhz_to_khz_for_gpu_frequency_target() -> None:
    parsed = BenchmarkParser().parse_text(
        '{"target":"device__attribute_max_gpu_frequency_khz","unit":"mhz","measurements":[{"name":"clock_mhz","value":253.322,"unit":"mhz","clock_mhz":253.322}]}'
    )

    inference = ProbeAnalyzer().analyze(
        "device__attribute_max_gpu_frequency_khz",
        "sustained_clock_probe",
        parsed,
        {"probe_family": "sustained_clock_probe", "value_key": "clock_mhz"},
    )

    assert inference.samples == [253322.0]


def test_probe_analyzer_uses_clock_khz_for_mem_frequency_target() -> None:
    parsed = BenchmarkParser().parse_text(
        '{"target":"device__attribute_max_mem_frequency_khz","unit":"khz","measurements":[{"name":"clock_khz","value":733010.0,"unit":"khz","clock_mhz":733.01,"clock_khz":733010.0}]}'
    )

    inference = ProbeAnalyzer().analyze(
        "device__attribute_max_mem_frequency_khz",
        "sustained_clock_probe",
        parsed,
        {"probe_family": "sustained_clock_probe", "value_key": "clock_mhz"},
    )

    assert inference.samples == [733010.0]
