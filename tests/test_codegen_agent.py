from pathlib import Path

from phase1.agents.benchmark_codegen_agent import BenchmarkCodegenAgent
from phase1.models.analysis import ExecutionContext, OutputPaths, TargetResult
from phase1.llm.openai_client import OpenAICompatibleClient
from phase1.models.plan import CodegenRequest, GeneratedBenchmarkCandidate
from phase1.models.task_spec import PlannedTarget
from phase1.utils.env import OpenAIEnvConfig


def test_codegen_agent_generates_cuda_source_in_mock_mode() -> None:
    client = OpenAICompatibleClient(
        OpenAIEnvConfig(
            api_key=None,
            api_key_source=None,
            base_url="https://api.openai.com/v1",
            base_url_source="default",
            base_url_configured=False,
            model="gpt-5.4",
            model_source="default",
            model_configured=False,
            api_style="responses",
            timeout_seconds=30,
            mock_mode=True,
        )
    )
    agent = BenchmarkCodegenAgent(Path("phase1/configs/codegen_strategies.json"), llm_client=client)

    candidate = agent.generate("dram_latency_cycles", "pointer_chasing_latency", attempt_index=1)

    assert candidate.file_name.endswith(".cu")
    assert "#include <cuda_runtime.h>" in candidate.source_code
    assert "latency_cycles" in candidate.source_code
    assert candidate.metadata["mock_mode"] is True


def test_codegen_agent_generates_sm_count_probe_in_mock_mode() -> None:
    client = OpenAICompatibleClient(
        OpenAIEnvConfig(
            api_key=None,
            api_key_source=None,
            base_url="https://api.openai.com/v1",
            base_url_source="default",
            base_url_configured=False,
            model="gpt-5.4",
            model_source="default",
            model_configured=False,
            api_style="responses",
            timeout_seconds=30,
            mock_mode=True,
        )
    )
    agent = BenchmarkCodegenAgent(Path("phase1/configs/codegen_strategies.json"), llm_client=client)

    candidate = agent.generate("launch__sm_count", "launch_sm_count_probe", attempt_index=1)

    assert candidate.file_name.endswith(".cu")
    assert "mov.u32 %0, %%smid;" in candidate.source_code
    assert "\\\"sm_count\\\"" in candidate.source_code


def test_codegen_agent_sanitizes_missing_includes_and_smid_usage() -> None:
    client = OpenAICompatibleClient(
        OpenAIEnvConfig(
            api_key=None,
            api_key_source=None,
            base_url="https://api.openai.com/v1",
            base_url_source="default",
            base_url_configured=False,
            model="gpt-5.4",
            model_source="default",
            model_configured=False,
            api_style="responses",
            timeout_seconds=30,
            mock_mode=True,
        )
    )
    agent = BenchmarkCodegenAgent(Path("phase1/configs/codegen_strategies.json"), llm_client=client)
    request = CodegenRequest(
        target="launch__sm_count",
        attempt_index=1,
        strategy=agent.get_strategy("launch_sm_count_probe"),
    )
    candidate = GeneratedBenchmarkCandidate(
        target="launch__sm_count",
        attempt_index=1,
        strategy_name="launch_sm_count_probe",
        file_name="launch__sm_count_attempt1.cu",
        source_code=(
            "#include <cuda_runtime.h>\n"
            "int main(int argc, char** argv) {\n"
            "  unsigned int sm_id = __smid();\n"
            "  return argc + argv[0][0] + sm_id;\n"
            "}\n"
        ),
        rationale="stub",
    )

    sanitized = agent._sanitize_candidate(request, candidate)

    assert "#include <vector>" in sanitized.source_code
    assert "#include <cstring>" in sanitized.source_code
    assert "_codex_read_smid" in sanitized.source_code
    assert "__smid()" not in sanitized.source_code
    assert sanitized.metadata["repair_notes"]


class _FailIfCalledClient:
    is_mock = False

    def generate_text(self, *args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("LLM should not be called for target-specific deterministic clock fallback")


def test_gpu_frequency_target_uses_deterministic_live_fallback() -> None:
    agent = BenchmarkCodegenAgent(Path("phase1/configs/codegen_strategies.json"), llm_client=_FailIfCalledClient())

    candidate = agent.generate(
        "device__attribute_max_gpu_frequency_khz",
        "sustained_clock_probe",
        attempt_index=1,
    )

    assert candidate.metadata["forced_deterministic_live"] is True
    assert "deterministic_live_fallback" in candidate.source_code
    assert '\\"target\\": \\"device__attribute_max_gpu_frequency_khz\\"' in candidate.source_code
    assert '\\"measurements\\": [' in candidate.source_code
    assert '\\"notes\\": []' in candidate.source_code
    assert '\\"warnings\\": []' in candidate.source_code
    assert '\\"unit\\": \\"khz\\"' in candidate.source_code
    assert '\\"clock_khz\\": %.4f' in candidate.source_code
    assert "std::cout" not in candidate.source_code


def test_read_bandwidth_target_uses_deterministic_live_fallback() -> None:
    agent = BenchmarkCodegenAgent(Path("phase1/configs/codegen_strategies.json"), llm_client=_FailIfCalledClient())

    candidate = agent.generate(
        "dram__bytes_read.sum.per_second",
        "dram_bytes_read_per_second_probe",
        attempt_index=1,
    )

    assert candidate.metadata["forced_deterministic_live"] is True
    assert "deterministic_live_fallback" in candidate.source_code
    assert '\\"target\\": \\"dram__bytes_read.sum.per_second\\"' in candidate.source_code
    assert '\\"unit\\": \\"bytes_per_second\\"' in candidate.source_code
    assert '\\"bytes_read_per_second\\": %.4f' in candidate.source_code


def test_write_bandwidth_target_uses_deterministic_live_fallback() -> None:
    agent = BenchmarkCodegenAgent(Path("phase1/configs/codegen_strategies.json"), llm_client=_FailIfCalledClient())

    candidate = agent.generate(
        "dram__bytes_write.sum.per_second",
        "dram_bytes_write_per_second_probe",
        attempt_index=1,
    )

    assert candidate.metadata["forced_deterministic_live"] is True
    assert "deterministic_live_fallback" in candidate.source_code
    assert '\\"target\\": \\"dram__bytes_write.sum.per_second\\"' in candidate.source_code
    assert '\\"unit\\": \\"bytes_per_second\\"' in candidate.source_code
    assert '\\"bytes_write_per_second\\": %.4f' in candidate.source_code


def test_mem_frequency_target_uses_deterministic_live_fallback() -> None:
    agent = BenchmarkCodegenAgent(Path("phase1/configs/codegen_strategies.json"), llm_client=_FailIfCalledClient())

    candidate = agent.generate(
        "device__attribute_max_mem_frequency_khz",
        "sustained_clock_probe",
        attempt_index=1,
    )

    assert candidate.metadata["forced_deterministic_live"] is True
    assert "deterministic_live_fallback" in candidate.source_code
    assert '\\"target\\": \\"device__attribute_max_mem_frequency_khz\\"' in candidate.source_code
    assert '\\"unit\\": \\"khz\\"' in candidate.source_code
    assert '\\"clock_khz\\": %.4f' in candidate.source_code


def test_gpu_memory_throughput_target_uses_deterministic_live_fallback() -> None:
    agent = BenchmarkCodegenAgent(Path("phase1/configs/codegen_strategies.json"), llm_client=_FailIfCalledClient())

    candidate = agent.generate(
        "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
        "global_bandwidth_probe",
        attempt_index=1,
    )

    assert candidate.metadata["forced_deterministic_live"] is True
    assert "deterministic_live_fallback" in candidate.source_code
    assert '\\"target\\": \\"gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed\\"' in candidate.source_code
    assert '\\"unit\\": \\"gbps\\"' in candidate.source_code
    assert '\\"bandwidth_gbps\\": %.4f' in candidate.source_code


def test_sm_throughput_target_uses_deterministic_live_fallback() -> None:
    agent = BenchmarkCodegenAgent(Path("phase1/configs/codegen_strategies.json"), llm_client=_FailIfCalledClient())

    candidate = agent.generate(
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "global_bandwidth_probe",
        attempt_index=1,
    )

    assert candidate.metadata["forced_deterministic_live"] is True
    assert "deterministic_live_fallback" in candidate.source_code
    assert '\\"target\\": \\"sm__throughput.avg.pct_of_peak_sustained_elapsed\\"' in candidate.source_code
    assert '\\"unit\\": \\"gbps\\"' in candidate.source_code
    assert '\\"bandwidth_gbps\\": %.4f' in candidate.source_code
