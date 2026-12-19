from pathlib import Path

from phase1.parsers.benchmark_parser import BenchmarkParser


def test_benchmark_parser_reads_measurements() -> None:
    parser = BenchmarkParser()
    parsed = parser.parse_file(Path("phase1/mocks/sample_benchmarks/clock_probe.json"))

    assert parsed.benchmark == "clock_probe"
    assert parsed.unit == "mhz"
    assert len(parsed.measurements) == 5


def test_benchmark_parser_derives_measurements_from_top_level_value() -> None:
    parser = BenchmarkParser()
    parsed = parser.parse_text(
        '{"target":"device__attribute_max_gpu_frequency_khz","value":825000.0,"unit":"khz","notes":[],"warnings":[]}'
    )

    assert len(parsed.measurements) == 1
    assert parsed.measurements[0]["value"] == 825000.0
    assert parsed.metadata["parser_normalization"] == "derived_measurements"


def test_benchmark_parser_reads_nested_result_measurements() -> None:
    parser = BenchmarkParser()
    parsed = parser.parse_text(
        '{"result":{"benchmark":"x","measurements":[{"name":"dram_read_bandwidth","value":123.0,"unit":"bytes_per_second"}]}}'
    )

    assert len(parsed.measurements) == 1
    assert parsed.measurements[0]["dram_read_bandwidth"] == 123.0
    assert parsed.metadata["parser_normalization"] == "explicit_measurements"
