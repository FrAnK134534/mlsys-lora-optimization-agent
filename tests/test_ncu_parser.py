from pathlib import Path

from phase1.parsers.ncu_parser import NcuParser


def test_ncu_parser_extracts_metric_values() -> None:
    parser = NcuParser()
    report = parser.parse_file(Path("phase1/mocks/sample_ncu/sample_profile.csv"))

    assert report.kernels == ["sgemm_like_kernel"]
    assert round(report.metrics["dram__throughput.avg.pct_of_peak_sustained_elapsed"], 1) == 84.2
    assert round(report.metrics["sm__warps_active.avg.pct_of_peak_sustained_active"], 1) == 42.3
    assert report.metrics["launch__sm_count"] == 82.0
    assert report.metrics["dram__bytes_read.sum.per_second"] == 987000000000.0
