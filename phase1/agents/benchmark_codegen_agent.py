"""BenchmarkCodegenAgent for runtime CUDA benchmark synthesis."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from phase1.llm.openai_client import OpenAICompatibleClient
from phase1.llm.prompts import build_codegen_system_prompt, build_codegen_user_prompt
from phase1.models.plan import CodegenRequest, GeneratedBenchmarkCandidate, StrategySpec


class BenchmarkCodegenAgent:
    """Generate CUDA C++ micro-benchmarks from design strategies."""

    def __init__(
        self,
        strategy_config_path: Path,
        llm_client: OpenAICompatibleClient,
        logger=None,
    ) -> None:
        config = json.loads(strategy_config_path.read_text(encoding="utf-8"))
        self._strategies = {
            name: self._parse_strategy(name, payload)
            for name, payload in config.get("strategies", {}).items()
        }
        self.llm_client = llm_client
        self.logger = logger

    def get_strategy(self, name: str) -> StrategySpec:
        try:
            return self._strategies[name]
        except KeyError as error:
            raise KeyError(f"unknown code-generation strategy `{name}`") from error

    def generate(
        self,
        target: str,
        strategy_name: str,
        *,
        attempt_index: int,
        prior_failures: list[str] | None = None,
        prior_measurements: list[dict[str, Any]] | None = None,
        compile_constraints: list[str] | None = None,
    ) -> GeneratedBenchmarkCandidate:
        strategy = self.get_strategy(strategy_name)
        request = CodegenRequest(
            target=target,
            attempt_index=attempt_index,
            strategy=strategy,
            prior_failures=prior_failures or [],
            prior_measurements=prior_measurements or [],
            compile_constraints=compile_constraints or [],
        )

        if self._should_force_deterministic_target_generator(request):
            candidate = self._deterministic_generate(request)
            rationale, repair_note = self._deterministic_fallback_explanation(request)
            candidate = GeneratedBenchmarkCandidate(
                target=candidate.target,
                attempt_index=candidate.attempt_index,
                strategy_name=candidate.strategy_name,
                file_name=candidate.file_name,
                source_code=candidate.source_code.replace(
                    '\\"generator_mode\\": \\"mock\\"',
                    '\\"generator_mode\\": \\"deterministic_live_fallback\\"',
                ),
                rationale=rationale,
                metadata={
                    **candidate.metadata,
                    "forced_deterministic_live": True,
                    "repair_notes": [repair_note],
                },
            )
        elif self.llm_client.is_mock:
            candidate = self._deterministic_generate(request)
        else:
            response = self.llm_client.generate_text(
                build_codegen_system_prompt(),
                build_codegen_user_prompt(request),
                metadata={"target": target, "strategy": strategy_name, "attempt": attempt_index},
            )
            candidate = self._parse_llm_payload(target, strategy_name, attempt_index, response.text)

        candidate = self._sanitize_candidate(request, candidate)

        if self.logger:
            self.logger.log(
                "benchmark_codegen_complete",
                target=target,
                strategy=strategy_name,
                attempt_index=attempt_index,
                file_name=candidate.file_name,
                mock=self.llm_client.is_mock,
            )
        return candidate

    def _should_force_deterministic_target_generator(self, request: CodegenRequest) -> bool:
        hardened_live_targets = {
            ("device__attribute_max_gpu_frequency_khz", "sustained_clock_probe"),
            ("device__attribute_max_mem_frequency_khz", "sustained_clock_probe"),
            ("dram__bytes_read.sum.per_second", "dram_bytes_read_per_second_probe"),
            ("dram__bytes_write.sum.per_second", "dram_bytes_write_per_second_probe"),
            (
                "sm__throughput.avg.pct_of_peak_sustained_elapsed",
                "global_bandwidth_probe",
            ),
            (
                "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
                "global_bandwidth_probe",
            ),
        }
        return not self.llm_client.is_mock and (
            request.target,
            request.strategy.name,
        ) in hardened_live_targets

    def _deterministic_fallback_explanation(self, request: CodegenRequest) -> tuple[str, str]:
        if request.target == "device__attribute_max_gpu_frequency_khz":
            return (
                "Target-specific deterministic live fallback was used to guarantee compact, valid JSON output "
                "for this clock-frequency probe.",
                "target-specific codegen hardening applied: used deterministic clock probe source to guarantee valid JSON output",
            )
        if request.target == "device__attribute_max_mem_frequency_khz":
            return (
                "Target-specific deterministic live fallback was used to guarantee compact, valid JSON output "
                "for this proxy memory-frequency probe.",
                "target-specific codegen hardening applied: used deterministic proxy clock probe source to guarantee valid JSON output",
            )
        return (
            "Target-specific deterministic live fallback was used to guarantee compact, valid JSON output "
            "for this bandwidth-oriented probe.",
            "target-specific codegen hardening applied: used deterministic bandwidth probe source to guarantee valid JSON output",
        )

    def _parse_strategy(self, name: str, payload: dict[str, Any]) -> StrategySpec:
        return StrategySpec(
            name=name,
            probe_family=payload["probe_family"],
            design_brief=payload["design_brief"],
            constraints=list(payload.get("constraints", [])),
            expected_measurements=list(payload.get("expected_measurements", [])),
            compiler_flags=list(payload.get("compiler_flags", [])),
            runtime_args=list(payload.get("runtime_args", ["--json"])),
            warmup_runs=int(payload.get("warmup_runs", 1)),
            repeat_runs=int(payload.get("repeat_runs", 3)),
            max_codegen_attempts=int(payload.get("max_codegen_attempts", 2)),
            output_unit=payload.get("output_unit"),
            value_key=payload.get("value_key"),
            mock_output=payload.get("mock_output"),
            generator_hints=dict(payload.get("generator_hints", {})),
            ncu_assist=dict(payload.get("ncu_assist", {})),
        )

    def _parse_llm_payload(
        self,
        target: str,
        strategy_name: str,
        attempt_index: int,
        text: str,
    ) -> GeneratedBenchmarkCandidate:
        payload = json.loads(self._extract_json_object(text))
        if "source_code" not in payload:
            raise RuntimeError("LLM response did not include `source_code`")
        return GeneratedBenchmarkCandidate(
            target=target,
            attempt_index=attempt_index,
            strategy_name=strategy_name,
            file_name=payload.get("file_name", f"{target}_attempt{attempt_index}.cu"),
            source_code=str(payload["source_code"]),
            rationale=str(payload.get("rationale", "")),
            metadata={"llm_payload": payload},
        )

    def _extract_json_object(self, text: str) -> str:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise RuntimeError("LLM response did not contain a JSON object")
        return text[start : end + 1]

    def _deterministic_generate(self, request: CodegenRequest) -> GeneratedBenchmarkCandidate:
        source = self._build_source(request)
        file_name = f"{request.target}_attempt{request.attempt_index}.cu"
        rationale = (
            "Deterministic mock synthesizer composed a CUDA benchmark from the strategy hints "
            "because API_KEY was unavailable or LLM_MOCK_MODE was enabled."
        )
        return GeneratedBenchmarkCandidate(
            target=request.target,
            attempt_index=request.attempt_index,
            strategy_name=request.strategy.name,
            file_name=file_name,
            source_code=source,
            rationale=rationale,
            metadata={"mock_mode": True, "probe_family": request.strategy.probe_family},
        )

    def _build_source(self, request: CodegenRequest) -> str:
        builders = {
            "pointer_chasing_latency": self._build_pointer_chasing_source,
            "cache_size_sweep": self._build_cache_sweep_source,
            "sustained_clock_probe": self._build_clock_probe_source,
            "global_bandwidth_probe": self._build_global_bandwidth_source,
            "shared_memory_bandwidth_probe": self._build_shared_bandwidth_source,
            "bank_conflict_probe": self._build_bank_conflict_source,
            "sm_count_probe": self._build_sm_count_source,
            "generic_hardware_metric_probe": self._build_generic_hardware_metric_source,
        }
        try:
            return builders[request.strategy.probe_family](request)
        except KeyError as error:
            raise NotImplementedError(
                f"no deterministic generator for probe family `{request.strategy.probe_family}`"
            ) from error

    def _sanitize_candidate(
        self,
        request: CodegenRequest,
        candidate: GeneratedBenchmarkCandidate,
    ) -> GeneratedBenchmarkCandidate:
        source = candidate.source_code
        repairs: list[str] = list(candidate.metadata.get("repair_notes", []))
        validator_warnings: list[str] = list(candidate.metadata.get("validator_warnings", []))

        source, include_repairs = self._ensure_common_includes(source)
        repairs.extend(include_repairs)

        source, smid_repairs = self._replace_smid_with_inline_ptx(source)
        repairs.extend(smid_repairs)

        if "main(" not in source:
            validator_warnings.append("source validator: generated source does not appear to define main()")
        if "--json" not in source and "argv" not in source:
            validator_warnings.append("source validator: generated source does not explicitly inspect the --json flag")
        if "measurements" not in source:
            validator_warnings.append(
                "source validator: generated source does not explicitly emit a measurements field; parser fallback may be required"
            )
        if "printf" not in source and "std::cout" not in source:
            validator_warnings.append("source validator: generated source does not appear to contain explicit JSON output")

        metadata = dict(candidate.metadata)
        metadata["repair_notes"] = repairs
        metadata["validator_warnings"] = validator_warnings

        if self.logger and (repairs or validator_warnings):
            self.logger.log(
                "benchmark_source_sanitized",
                target=request.target,
                strategy=request.strategy.name,
                attempt_index=request.attempt_index,
                repairs=repairs,
                validator_warnings=validator_warnings,
            )

        return GeneratedBenchmarkCandidate(
            target=candidate.target,
            attempt_index=candidate.attempt_index,
            strategy_name=candidate.strategy_name,
            file_name=candidate.file_name,
            source_code=source,
            rationale=candidate.rationale,
            metadata=metadata,
        )

    def _ensure_common_includes(self, source: str) -> tuple[str, list[str]]:
        required_includes = [
            "cuda_runtime.h",
            "cstdio",
            "cstdlib",
            "cstring",
            "string",
            "vector",
            "iostream",
        ]
        missing = [header for header in required_includes if f"#include <{header}>" not in source]
        if not missing:
            return source, []

        include_block = "".join(f"#include <{header}>\n" for header in missing)
        patched = include_block + source
        notes = [f"deterministic source repair applied before compile: added #include <{header}>" for header in missing]
        return patched, notes

    def _replace_smid_with_inline_ptx(self, source: str) -> tuple[str, list[str]]:
        if "__smid" not in source:
            return source, []

        patched = re.sub(r"__smid\s*\(\s*\)", "_codex_read_smid()", source)
        patched = re.sub(r"(?<![\\w])__smid(?![\\w])", "_codex_read_smid()", patched)
        helper = (
            "__device__ __forceinline__ unsigned int _codex_read_smid() {\n"
            "    unsigned int sm_id = 0;\n"
            "    asm volatile(\"mov.u32 %0, %%smid;\" : \"=r\"(sm_id));\n"
            "    return sm_id;\n"
            "}\n\n"
        )
        if "_codex_read_smid" not in source:
            marker_end = patched.find("} while (0)\n\n")
            if marker_end != -1:
                insert_at = marker_end + len("} while (0)\n\n")
                patched = patched[:insert_at] + helper + patched[insert_at:]
            else:
                patched = helper + patched
        notes = [
            "deterministic source repair applied before compile: replaced unsupported __smid usage with inline PTX helper"
        ]
        return patched, notes

    def _common_prefix(self) -> str:
        return (
            "#include <cuda_runtime.h>\n"
            "#include <cmath>\n"
            "#include <cstdio>\n"
            "#include <cstdlib>\n"
            "#include <cstring>\n"
            "#include <string>\n"
            "#include <vector>\n"
            "#include <iostream>\n\n"
            "#define CHECK_CUDA(call) do { \\\n"
            "  cudaError_t status = (call); \\\n"
            "  if (status != cudaSuccess) { \\\n"
            "    std::fprintf(stderr, \"CUDA error: %s\\n\", cudaGetErrorString(status)); \\\n"
            "    return 1; \\\n"
            "  } \\\n"
            "} while (0)\n\n"
        )

    def _build_pointer_chasing_source(self, request: CodegenRequest) -> str:
        hints = request.strategy.generator_hints
        working_set_kb = int(hints.get("working_set_kb", 16384))
        iterations = int(hints.get("iterations", 1 << 20))
        stride = int(hints.get("stride_elements", 32))
        return (
            self._common_prefix()
            + f"""
__global__ void pointer_chase_kernel(const int* data, int iterations, unsigned long long* cycles_out, int* sink) {{
    int index = 0;
    unsigned long long start = clock64();
    #pragma unroll 1
    for (int i = 0; i < iterations; ++i) {{
        index = data[index];
    }}
    unsigned long long stop = clock64();
    if (threadIdx.x == 0 && blockIdx.x == 0) {{
        cycles_out[0] = stop - start;
        sink[0] = index;
    }}
}}

int main(int argc, char** argv) {{
    (void)argc;
    (void)argv;
    const int working_set_kb = {working_set_kb};
    const int element_count = (working_set_kb * 1024) / static_cast<int>(sizeof(int));
    const int stride_elements = {stride};
    const int iterations = {iterations};
    std::vector<int> host_data(element_count);
    for (int i = 0; i < element_count; ++i) {{
        host_data[i] = (i + stride_elements) % element_count;
    }}

    int* device_data = nullptr;
    int* device_sink = nullptr;
    unsigned long long* device_cycles = nullptr;
    CHECK_CUDA(cudaMalloc(&device_data, sizeof(int) * element_count));
    CHECK_CUDA(cudaMalloc(&device_sink, sizeof(int)));
    CHECK_CUDA(cudaMalloc(&device_cycles, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemcpy(device_data, host_data.data(), sizeof(int) * element_count, cudaMemcpyHostToDevice));

    pointer_chase_kernel<<<1, 1>>>(device_data, iterations, device_cycles, device_sink);
    CHECK_CUDA(cudaDeviceSynchronize());

    unsigned long long total_cycles = 0;
    CHECK_CUDA(cudaMemcpy(&total_cycles, device_cycles, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    double latency_cycles = static_cast<double>(total_cycles) / static_cast<double>(iterations);
    std::printf(
        "{{\\n"
        "  \\"benchmark\\": \\"{request.strategy.name}\\",\\n"
        "  \\"unit\\": \\"cycles\\",\\n"
        "  \\"measurements\\": [{{\\"latency_cycles\\": %.4f, \\"working_set_bytes\\": %zu, \\"iterations\\": %d}}],\\n"
        "  \\"metadata\\": {{\\"probe_family\\": \\"pointer_chasing_latency\\", \\"generator_mode\\": \\"mock\\"}}\\n"
        "}}\\n",
        latency_cycles,
        sizeof(int) * host_data.size(),
        iterations
    );

    cudaFree(device_data);
    cudaFree(device_sink);
    cudaFree(device_cycles);
    return 0;
}}
"""
        )

    def _build_cache_sweep_source(self, request: CodegenRequest) -> str:
        sizes = request.strategy.generator_hints.get(
            "size_sweep_kb",
            [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
        )
        iterations = int(request.strategy.generator_hints.get("iterations", 1 << 18))
        sizes_literal = ", ".join(str(int(size)) for size in sizes)
        return (
            self._common_prefix()
            + f"""
__global__ void pointer_chase_kernel(const int* data, int iterations, unsigned long long* cycles_out) {{
    int index = 0;
    unsigned long long start = clock64();
    #pragma unroll 1
    for (int i = 0; i < iterations; ++i) {{
        index = data[index];
    }}
    unsigned long long stop = clock64();
    if (threadIdx.x == 0 && blockIdx.x == 0) {{
        cycles_out[0] = stop - start + static_cast<unsigned long long>(index == -1);
    }}
}}

int main(int argc, char** argv) {{
    (void)argc;
    (void)argv;
    const int iterations = {iterations};
    const int sweep_sizes_kb[] = {{{sizes_literal}}};
    const int sweep_count = sizeof(sweep_sizes_kb) / sizeof(sweep_sizes_kb[0]);
    std::printf("{{\\n  \\"benchmark\\": \\"{request.strategy.name}\\",\\n  \\"unit\\": \\"kb\\",\\n  \\"measurements\\": [");

    for (int sweep = 0; sweep < sweep_count; ++sweep) {{
        int size_kb = sweep_sizes_kb[sweep];
        int element_count = (size_kb * 1024) / static_cast<int>(sizeof(int));
        std::vector<int> host_data(element_count);
        for (int i = 0; i < element_count; ++i) {{
            host_data[i] = (i + 32) % element_count;
        }}

        int* device_data = nullptr;
        unsigned long long* device_cycles = nullptr;
        CHECK_CUDA(cudaMalloc(&device_data, sizeof(int) * element_count));
        CHECK_CUDA(cudaMalloc(&device_cycles, sizeof(unsigned long long)));
        CHECK_CUDA(cudaMemcpy(device_data, host_data.data(), sizeof(int) * element_count, cudaMemcpyHostToDevice));
        pointer_chase_kernel<<<1, 1>>>(device_data, iterations, device_cycles);
        CHECK_CUDA(cudaDeviceSynchronize());

        unsigned long long cycles = 0;
        CHECK_CUDA(cudaMemcpy(&cycles, device_cycles, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        double latency_cycles = static_cast<double>(cycles) / static_cast<double>(iterations);
        if (sweep > 0) {{
            std::printf(",");
        }}
        std::printf("{{\\"size_kb\\": %d, \\"latency_cycles\\": %.4f}}", size_kb, latency_cycles);

        cudaFree(device_data);
        cudaFree(device_cycles);
    }}

    std::printf("],\\n  \\"metadata\\": {{\\"probe_family\\": \\"cache_size_sweep\\", \\"generator_mode\\": \\"mock\\"}}\\n}}\\n");
    return 0;
}}
"""
        )

    def _build_clock_probe_source(self, request: CodegenRequest) -> str:
        hints = request.strategy.generator_hints
        blocks = int(hints.get("blocks", 128))
        threads = int(hints.get("threads", 256))
        iterations = int(hints.get("iterations", 1 << 20))
        primary_name = "clock_mhz"
        primary_unit = "mhz"
        primary_value_expr = "clock_mhz"
        top_level_unit = "mhz"
        if request.target in {
            "device__attribute_max_gpu_frequency_khz",
            "device__attribute_max_mem_frequency_khz",
        }:
            primary_name = "clock_khz"
            primary_unit = "khz"
            primary_value_expr = "clock_khz"
            top_level_unit = "khz"
        return (
            self._common_prefix()
            + f"""
__global__ void busy_fma_kernel(float* out, unsigned long long* cycles_out, int iterations) {{
    float value = static_cast<float>(threadIdx.x + blockIdx.x * blockDim.x);
    unsigned long long start = 0;
    unsigned long long stop = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) {{
        start = clock64();
    }}
    for (int i = 0; i < iterations; ++i) {{
        value = fmaf(value, 1.000001f, 0.000001f);
    }}
    if (blockIdx.x == 0 && threadIdx.x == 0) {{
        stop = clock64();
        cycles_out[0] = stop - start;
    }}
    out[blockIdx.x * blockDim.x + threadIdx.x] = value;
}}

int main(int argc, char** argv) {{
    (void)argc;
    (void)argv;
    const int blocks = {blocks};
    const int threads = {threads};
    const int iterations = {iterations};
    float* device_out = nullptr;
    unsigned long long* device_cycles = nullptr;
    CHECK_CUDA(cudaMalloc(&device_out, sizeof(float) * blocks * threads));
    CHECK_CUDA(cudaMalloc(&device_cycles, sizeof(unsigned long long)));

    cudaEvent_t start_event;
    cudaEvent_t stop_event;
    CHECK_CUDA(cudaEventCreate(&start_event));
    CHECK_CUDA(cudaEventCreate(&stop_event));
    CHECK_CUDA(cudaEventRecord(start_event));
    busy_fma_kernel<<<blocks, threads>>>(device_out, device_cycles, iterations);
    CHECK_CUDA(cudaEventRecord(stop_event));
    CHECK_CUDA(cudaEventSynchronize(stop_event));

    float elapsed_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event));
    unsigned long long total_cycles = 0;
    CHECK_CUDA(cudaMemcpy(&total_cycles, device_cycles, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    double clock_mhz = static_cast<double>(total_cycles) / (static_cast<double>(elapsed_ms) * 1000.0);
    double clock_khz = clock_mhz * 1000.0;
    std::printf(
        "{{\\n"
        "  \\"target\\": \\"{request.target}\\",\\n"
        "  \\"benchmark\\": \\"{request.strategy.name}\\",\\n"
        "  \\"unit\\": \\"{top_level_unit}\\",\\n"
        "  \\"measurements\\": [{{\\"name\\": \\"{primary_name}\\", \\"value\\": %.4f, \\"unit\\": \\"{primary_unit}\\", \\"clock_mhz\\": %.4f, \\"clock_khz\\": %.4f, \\"elapsed_ms\\": %.6f, \\"cycles\\": %llu}}],\\n"
        "  \\"notes\\": [],\\n"
        "  \\"warnings\\": [],\\n"
        "  \\"metadata\\": {{\\"probe_family\\": \\"sustained_clock_probe\\", \\"generator_mode\\": \\"mock\\"}}\\n"
        "}}\\n",
        {primary_value_expr},
        clock_mhz,
        clock_khz,
        elapsed_ms,
        static_cast<unsigned long long>(total_cycles)
    );
    cudaEventDestroy(start_event);
    cudaEventDestroy(stop_event);
    cudaFree(device_out);
    cudaFree(device_cycles);
    return 0;
}}
"""
        )

    def _build_global_bandwidth_source(self, request: CodegenRequest) -> str:
        hints = request.strategy.generator_hints
        element_count = int(hints.get("element_count", 1 << 24))
        repeat_inner = int(hints.get("repeat_inner", 20))
        primary_name = "bandwidth_gbps"
        primary_value_expr = "bandwidth_gbps"
        primary_unit = "gbps"
        top_level_unit = "gbps"
        if "bytes_read.sum.per_second" in request.target:
            primary_name = "bytes_read_per_second"
            primary_value_expr = "bytes_read_per_second"
            primary_unit = "bytes_per_second"
            top_level_unit = "bytes_per_second"
        elif "bytes_write.sum.per_second" in request.target:
            primary_name = "bytes_write_per_second"
            primary_value_expr = "bytes_write_per_second"
            primary_unit = "bytes_per_second"
            top_level_unit = "bytes_per_second"
        elif "bytes.sum.per_second" in request.target:
            primary_name = "bytes_per_second"
            primary_value_expr = "bytes_per_second"
            primary_unit = "bytes_per_second"
            top_level_unit = "bytes_per_second"
        return (
            self._common_prefix()
            + f"""
__global__ void copy_kernel(const float* src, float* dst, int element_count) {{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < element_count) {{
        dst[index] = src[index] * 1.000001f;
    }}
}}

int main(int argc, char** argv) {{
    (void)argc;
    (void)argv;
    const int element_count = {element_count};
    const int threads = 256;
    const int blocks = (element_count + threads - 1) / threads;
    const int repeat_inner = {repeat_inner};
    const size_t bytes = sizeof(float) * static_cast<size_t>(element_count);
    float* device_src = nullptr;
    float* device_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&device_src, bytes));
    CHECK_CUDA(cudaMalloc(&device_dst, bytes));
    cudaEvent_t start_event;
    cudaEvent_t stop_event;
    CHECK_CUDA(cudaEventCreate(&start_event));
    CHECK_CUDA(cudaEventCreate(&stop_event));
    CHECK_CUDA(cudaEventRecord(start_event));
    for (int repeat = 0; repeat < repeat_inner; ++repeat) {{
        copy_kernel<<<blocks, threads>>>(device_src, device_dst, element_count);
    }}
    CHECK_CUDA(cudaEventRecord(stop_event));
    CHECK_CUDA(cudaEventSynchronize(stop_event));
    float elapsed_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event));
    double total_bytes = static_cast<double>(bytes) * 2.0 * repeat_inner;
    double bytes_per_second = total_bytes / (static_cast<double>(elapsed_ms) / 1000.0);
    double bytes_read_per_second = (static_cast<double>(bytes) * repeat_inner) / (static_cast<double>(elapsed_ms) / 1000.0);
    double bytes_write_per_second = bytes_read_per_second;
    double bandwidth_gbps = total_bytes / (static_cast<double>(elapsed_ms) / 1000.0) / 1.0e9;
    std::printf(
        "{{\\n"
        "  \\"target\\": \\"{request.target}\\",\\n"
        "  \\"benchmark\\": \\"{request.strategy.name}\\",\\n"
        "  \\"unit\\": \\"{top_level_unit}\\",\\n"
        "  \\"measurements\\": [{{\\"name\\": \\"{primary_name}\\", \\"value\\": %.4f, \\"unit\\": \\"{primary_unit}\\", \\"bandwidth_gbps\\": %.4f, \\"bytes_moved\\": %.0f, \\"bytes_per_second\\": %.4f, \\"bytes_read_per_second\\": %.4f, \\"bytes_write_per_second\\": %.4f}}],\\n"
        "  \\"notes\\": [],\\n"
        "  \\"warnings\\": [],\\n"
        "  \\"metadata\\": {{\\"probe_family\\": \\"global_bandwidth_probe\\", \\"generator_mode\\": \\"mock\\"}}\\n"
        "}}\\n",
        {primary_value_expr},
        bandwidth_gbps,
        total_bytes,
        bytes_per_second,
        bytes_read_per_second,
        bytes_write_per_second
    );
    cudaEventDestroy(start_event);
    cudaEventDestroy(stop_event);
    cudaFree(device_src);
    cudaFree(device_dst);
    return 0;
}}
"""
        )

    def _build_shared_bandwidth_source(self, request: CodegenRequest) -> str:
        hints = request.strategy.generator_hints
        blocks = int(hints.get("blocks", 64))
        threads = int(hints.get("threads", 256))
        iterations = int(hints.get("iterations", 1 << 18))
        return (
            self._common_prefix()
            + f"""
__global__ void shared_stream_kernel(float* out, int iterations) {{
    __shared__ float scratch[256];
    float value = static_cast<float>(threadIdx.x);
    for (int i = 0; i < iterations; ++i) {{
        scratch[threadIdx.x] = value + static_cast<float>(i);
        __syncthreads();
        value += scratch[(threadIdx.x + 1) & 255];
        __syncthreads();
    }}
    out[blockIdx.x * blockDim.x + threadIdx.x] = value;
}}

int main(int argc, char** argv) {{
    (void)argc;
    (void)argv;
    const int blocks = {blocks};
    const int threads = {threads};
    const int iterations = {iterations};
    float* device_out = nullptr;
    CHECK_CUDA(cudaMalloc(&device_out, sizeof(float) * blocks * threads));
    cudaEvent_t start_event;
    cudaEvent_t stop_event;
    CHECK_CUDA(cudaEventCreate(&start_event));
    CHECK_CUDA(cudaEventCreate(&stop_event));
    CHECK_CUDA(cudaEventRecord(start_event));
    shared_stream_kernel<<<blocks, threads>>>(device_out, iterations);
    CHECK_CUDA(cudaEventRecord(stop_event));
    CHECK_CUDA(cudaEventSynchronize(stop_event));
    float elapsed_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event));
    double bytes_moved = static_cast<double>(blocks) * threads * iterations * sizeof(float) * 2.0;
    double bandwidth_gbps = bytes_moved / (static_cast<double>(elapsed_ms) / 1000.0) / 1.0e9;
    std::printf(
        "{{\\n"
        "  \\"benchmark\\": \\"{request.strategy.name}\\",\\n"
        "  \\"unit\\": \\"gbps\\",\\n"
        "  \\"measurements\\": [{{\\"bandwidth_gbps\\": %.4f, \\"bytes_moved\\": %.0f}}],\\n"
        "  \\"metadata\\": {{\\"probe_family\\": \\"shared_memory_bandwidth_probe\\", \\"generator_mode\\": \\"mock\\"}}\\n"
        "}}\\n",
        bandwidth_gbps,
        bytes_moved
    );
    cudaEventDestroy(start_event);
    cudaEventDestroy(stop_event);
    cudaFree(device_out);
    return 0;
}}
"""
        )

    def _build_bank_conflict_source(self, request: CodegenRequest) -> str:
        hints = request.strategy.generator_hints
        threads = int(hints.get("threads", 256))
        iterations = int(hints.get("iterations", 1 << 16))
        return (
            self._common_prefix()
            + f"""
__global__ void no_conflict_kernel(unsigned long long* cycles_out, int iterations) {{
    __shared__ int scratch[256];
    unsigned long long start = 0;
    unsigned long long stop = 0;
    if (threadIdx.x == 0) {{
        start = clock64();
    }}
    for (int i = 0; i < iterations; ++i) {{
        scratch[threadIdx.x] = i + threadIdx.x;
    }}
    if (threadIdx.x == 0) {{
        stop = clock64();
        cycles_out[0] = stop - start;
    }}
}}

__global__ void high_conflict_kernel(unsigned long long* cycles_out, int iterations) {{
    __shared__ int scratch[256];
    unsigned long long start = 0;
    unsigned long long stop = 0;
    if (threadIdx.x == 0) {{
        start = clock64();
    }}
    for (int i = 0; i < iterations; ++i) {{
        scratch[(threadIdx.x * 32) & 255] = i + threadIdx.x;
    }}
    if (threadIdx.x == 0) {{
        stop = clock64();
        cycles_out[0] = stop - start;
    }}
}}

int main(int argc, char** argv) {{
    (void)argc;
    (void)argv;
    const int threads = {threads};
    const int iterations = {iterations};
    unsigned long long* device_no_conflict = nullptr;
    unsigned long long* device_conflict = nullptr;
    CHECK_CUDA(cudaMalloc(&device_no_conflict, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMalloc(&device_conflict, sizeof(unsigned long long)));
    no_conflict_kernel<<<1, threads>>>(device_no_conflict, iterations);
    high_conflict_kernel<<<1, threads>>>(device_conflict, iterations);
    CHECK_CUDA(cudaDeviceSynchronize());
    unsigned long long no_conflict_cycles = 0;
    unsigned long long conflict_cycles = 0;
    CHECK_CUDA(cudaMemcpy(&no_conflict_cycles, device_no_conflict, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&conflict_cycles, device_conflict, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    double no_conflict_per_iter = static_cast<double>(no_conflict_cycles) / static_cast<double>(iterations);
    double conflict_per_iter = static_cast<double>(conflict_cycles) / static_cast<double>(iterations);
    double penalty_cycles = conflict_per_iter - no_conflict_per_iter;
    std::printf(
        "{{\\n"
        "  \\"benchmark\\": \\"{request.strategy.name}\\",\\n"
        "  \\"unit\\": \\"cycles\\",\\n"
        "  \\"measurements\\": [{{\\"penalty_cycles\\": %.4f, \\"no_conflict_cycles\\": %.4f, \\"conflict_cycles\\": %.4f}}],\\n"
        "  \\"metadata\\": {{\\"probe_family\\": \\"bank_conflict_probe\\", \\"generator_mode\\": \\"mock\\"}}\\n"
        "}}\\n",
        penalty_cycles,
        no_conflict_per_iter,
        conflict_per_iter
    );
    cudaFree(device_no_conflict);
    cudaFree(device_conflict);
    return 0;
}}
"""
        )

    def _build_sm_count_source(self, request: CodegenRequest) -> str:
        hints = request.strategy.generator_hints
        threads = int(hints.get("threads", 128))
        blocks_per_sm = int(hints.get("blocks_per_sm", 8))
        iterations = int(hints.get("iterations", 1 << 16))
        return (
            self._common_prefix()
            + f"""
__global__ void sm_count_kernel(int* smids, int iterations) {{
    unsigned int smid = 0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    float value = static_cast<float>(threadIdx.x + blockIdx.x);
    for (int i = 0; i < iterations; ++i) {{
        value = fmaf(value, 1.000001f, 0.000001f);
    }}
    if (threadIdx.x == 0) {{
        smids[blockIdx.x] = static_cast<int>(smid + (value < 0.0f ? 1 : 0));
    }}
}}

int main(int argc, char** argv) {{
    (void)argc;
    (void)argv;
    cudaDeviceProp props;
    CHECK_CUDA(cudaGetDeviceProperties(&props, 0));
    const int threads = {threads};
    const int blocks_per_sm = {blocks_per_sm};
    const int iterations = {iterations};
    const int blocks = props.multiProcessorCount * blocks_per_sm;

    int* device_smids = nullptr;
    CHECK_CUDA(cudaMalloc(&device_smids, sizeof(int) * blocks));
    sm_count_kernel<<<blocks, threads>>>(device_smids, iterations);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int> host_smids(blocks, -1);
    CHECK_CUDA(cudaMemcpy(host_smids.data(), device_smids, sizeof(int) * blocks, cudaMemcpyDeviceToHost));
    std::vector<int> seen(props.multiProcessorCount, 0);
    int unique_sm_count = 0;
    for (int smid : host_smids) {{
        if (smid >= 0 && smid < props.multiProcessorCount && seen[smid] == 0) {{
            seen[smid] = 1;
            unique_sm_count += 1;
        }}
    }}

    std::printf(
        "{{\\n"
        "  \\"target\\": \\"{request.target}\\",\\n"
        "  \\"benchmark\\": \\"{request.strategy.name}\\",\\n"
        "  \\"unit\\": \\"count\\",\\n"
        "  \\"measurements\\": [{{\\"name\\": \\"sm_count\\", \\"value\\": %d, \\"unit\\": \\"count\\", \\"sm_count\\": %d, \\"blocks_launched\\": %d, \\"threads_per_block\\": %d, \\"device_property_sm_count\\": %d}}],\\n"
        "  \\"notes\\": [],\\n"
        "  \\"warnings\\": [],\\n"
        "  \\"metadata\\": {{\\"probe_family\\": \\"sm_count_probe\\", \\"generator_mode\\": \\"mock\\"}}\\n"
        "}}\\n",
        unique_sm_count,
        unique_sm_count,
        blocks,
        threads,
        props.multiProcessorCount
    );

    cudaFree(device_smids);
    return 0;
}}
"""
        )

    def _build_generic_hardware_metric_source(self, request: CodegenRequest) -> str:
        hints = request.strategy.generator_hints
        blocks = int(hints.get("blocks", 64))
        threads = int(hints.get("threads", 128))
        iterations = int(hints.get("iterations", 1 << 18))
        return (
            self._common_prefix()
            + f"""
__global__ void generic_probe_kernel(float* out, int iterations) {{
    float value = static_cast<float>(threadIdx.x + blockIdx.x * blockDim.x);
    for (int i = 0; i < iterations; ++i) {{
        value = fmaf(value, 1.000001f, 0.000001f);
    }}
    out[blockIdx.x * blockDim.x + threadIdx.x] = value;
}}

int main(int argc, char** argv) {{
    (void)argc;
    (void)argv;
    const int blocks = {blocks};
    const int threads = {threads};
    const int iterations = {iterations};
    float* device_out = nullptr;
    CHECK_CUDA(cudaMalloc(&device_out, sizeof(float) * blocks * threads));

    cudaEvent_t start_event;
    cudaEvent_t stop_event;
    CHECK_CUDA(cudaEventCreate(&start_event));
    CHECK_CUDA(cudaEventCreate(&stop_event));
    CHECK_CUDA(cudaEventRecord(start_event));
    generic_probe_kernel<<<blocks, threads>>>(device_out, iterations);
    CHECK_CUDA(cudaEventRecord(stop_event));
    CHECK_CUDA(cudaEventSynchronize(stop_event));

    float elapsed_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event));
    double generic_value = static_cast<double>(blocks) * threads * iterations /
        (static_cast<double>(elapsed_ms) + 1.0e-6);
    std::printf(
        "{{\\n"
        "  \\"target\\": \\"{request.target}\\",\\n"
        "  \\"benchmark\\": \\"{request.strategy.name}\\",\\n"
        "  \\"unit\\": \\"arbitrary\\",\\n"
        "  \\"measurements\\": [{{\\"name\\": \\"generic_value\\", \\"value\\": %.4f, \\"unit\\": \\"arbitrary\\", \\"generic_value\\": %.4f, \\"elapsed_ms\\": %.6f, \\"blocks_launched\\": %d, \\"threads_per_block\\": %d}}],\\n"
        "  \\"notes\\": [],\\n"
        "  \\"warnings\\": [],\\n"
        "  \\"metadata\\": {{\\"probe_family\\": \\"generic_hardware_metric_probe\\", \\"generator_mode\\": \\"mock\\", \\"target\\": \\"{request.target}\\"}}\\n"
        "}}\\n",
        generic_value,
        generic_value,
        elapsed_ms,
        blocks,
        threads
    );

    cudaEventDestroy(start_event);
    cudaEventDestroy(stop_event);
    cudaFree(device_out);
    return 0;
}}
"""
        )
