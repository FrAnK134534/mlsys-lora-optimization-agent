"""Strategy-driven candidate synthesis for the LoRA optimization agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BlockConfig:
    x: int
    y: int


@dataclass(frozen=True)
class OperatorDecomposition:
    wx: str
    btx: str
    low_rank_add: str


@dataclass(frozen=True)
class StrategyPlan:
    candidate_id: str
    strategy_name: str
    decomposition: OperatorDecomposition
    expected_benefit: str
    risk: str
    block_config: BlockConfig | None = None
    use_custom_rank16_kernel: bool = False
    use_cublas_sgemm: bool = False
    use_cuda_streams: bool = False
    body_template_id: str | None = None
    parameters: dict[str, Any] | None = None
    hypothesis: str | None = None
    origin: str = "deterministic"


@dataclass(frozen=True)
class Component:
    name: str
    code: str


@dataclass(frozen=True)
class CandidateSpec:
    candidate_id: str
    strategy_name: str
    decomposition: dict[str, str]
    generated_components: list[str]
    block_config: dict[str, int] | None
    expected_benefit: str
    risk: str
    validation_metadata: dict[str, Any]
    source: str

    @property
    def strategy(self) -> str:
        """Backward-compatible alias for older tests and logs."""

        return self.strategy_name

    @property
    def block_x(self) -> int | None:
        return None if self.block_config is None else self.block_config["x"]

    @property
    def block_y(self) -> int | None:
        return None if self.block_config is None else self.block_config["y"]

    def metadata(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "strategy_name": self.strategy_name,
            "decomposition": self.decomposition,
            "generated_components": self.generated_components,
            "block_config": self.block_config,
            "expected_benefit": self.expected_benefit,
            "risk": self.risk,
            "validation_metadata": self.validation_metadata,
        }


class KernelFragmentGenerator:
    """Generate the optional custom CUDA fragment selected by a strategy."""

    def rank16_add_kernel(self) -> Component:
        lines = [
            "namespace {",
            "",
            "__global__ void add_rank16_kernel(float* __restrict__ Y,",
            "                                  const float* __restrict__ A,",
            "                                  const float* __restrict__ T,",
            "                                  int64_t d) {",
            "  const int col = blockIdx.x * blockDim.x + threadIdx.x;",
            "  const int row = blockIdx.y * blockDim.y + threadIdx.y;",
            "  if (row >= d || col >= d) {",
            "    return;",
            "  }",
            "",
            "  float acc = 0.0f;",
            "#pragma unroll",
            "  for (int k = 0; k < 16; ++k) {",
            "    acc += A[row * 16 + k] * T[k * d + col];",
            "  }",
            "  Y[row * d + col] += acc;",
            "}",
            "",
            "}  // namespace",
        ]
        return Component("kernel_fragment:rank16_add", "\n".join(lines))

    def cublas_sgemm_helpers(self) -> Component:
        lines = [
            "namespace {",
            "",
            "inline void check_cublas(cublasStatus_t status, const char* where) {",
            "  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, where, \" failed with cuBLAS status \", static_cast<int>(status));",
            "}",
            "",
            "inline cublasHandle_t current_blas_handle() {",
            "  auto handle = at::cuda::getCurrentCUDABlasHandle();",
            "  check_cublas(cublasSetStream(handle, at::cuda::getCurrentCUDAStream()), \"cublasSetStream\");",
            "  return handle;",
            "}",
            "",
            "inline void row_major_sgemm(cublasHandle_t handle,",
            "                            int64_t m, int64_t n, int64_t k,",
            "                            const float* A, const float* B, float* C,",
            "                            float beta) {",
            "  const float alpha = 1.0f;",
            "  check_cublas(",
            "      cublasSgemm(handle,",
            "                  CUBLAS_OP_N, CUBLAS_OP_N,",
            "                  static_cast<int>(n), static_cast<int>(m), static_cast<int>(k),",
            "                  &alpha,",
            "                  B, static_cast<int>(n),",
            "                  A, static_cast<int>(k),",
            "                  &beta,",
            "                  C, static_cast<int>(n)),",
            "      \"row_major_sgemm\");",
            "}",
            "",
            "inline void btx_from_row_major_b_no_transpose(cublasHandle_t handle,",
            "                                               int64_t d,",
            "                                               const float* B,",
            "                                               const float* X,",
            "                                               float* T) {",
            "  const float alpha = 1.0f;",
            "  const float beta = 0.0f;",
            "  check_cublas(",
            "      cublasSgemm(handle,",
            "                  CUBLAS_OP_N, CUBLAS_OP_T,",
            "                  static_cast<int>(d), 16, static_cast<int>(d),",
            "                  &alpha,",
            "                  X, static_cast<int>(d),",
            "                  B, 16,",
            "                  &beta,",
            "                  T, static_cast<int>(d)),",
            "      \"btx_from_row_major_b_no_transpose\");",
            "}",
            "",
            "}  // namespace",
        ]
        return Component("library_fragment:cublas_sgemm_helpers", "\n".join(lines))


class ForwardWrapperGenerator:
    """Generate validation and forward wrapper code from an operator plan."""

    def common_validation(self, *, require_cuda_float: bool) -> Component:
        checks = [
            '  TORCH_CHECK(W.dim() == 2 && X.dim() == 2 && A.dim() == 2 && B.dim() == 2, "all inputs must be rank-2 tensors");',
            '  TORCH_CHECK(W.size(0) == W.size(1), "W must be square");',
            '  TORCH_CHECK(X.size(0) == W.size(1), "X has incompatible rows");',
            '  TORCH_CHECK(A.size(0) == W.size(0), "A has incompatible rows");',
            '  TORCH_CHECK(B.size(0) == X.size(0), "B has incompatible rows");',
            '  TORCH_CHECK(A.size(1) == 16 && B.size(1) == 16, "this candidate expects LoRA rank r=16");',
        ]
        if require_cuda_float:
            checks.insert(
                0,
                '  TORCH_CHECK(W.is_cuda() && X.is_cuda() && A.is_cuda() && B.is_cuda(), "custom rank16 candidate expects CUDA tensors");',
            )
            checks.insert(
                1,
                '  TORCH_CHECK(W.scalar_type() == torch::kFloat32 && X.scalar_type() == torch::kFloat32 && A.scalar_type() == torch::kFloat32 && B.scalar_type() == torch::kFloat32, "custom rank16 candidate expects float32 tensors");',
            )
            checks.append(
                '  TORCH_CHECK(W.is_contiguous() && X.is_contiguous() && A.is_contiguous() && B.is_contiguous(), "CUDA candidates expect contiguous row-major tensors");'
            )
        return Component("forward_fragment:validation", "\n".join(checks))

    def forward(
        self,
        *,
        plan: StrategyPlan,
        validation: Component,
        branch_strategies: dict[str, str] | None = None,
    ) -> Component:
        if plan.body_template_id == "aten_addmm":
            body = self._api_aten_addmm_body(plan.parameters or {})
        elif plan.body_template_id == "aten_addmm_out":
            body = self._api_aten_addmm_body({**(plan.parameters or {}), "inplace_addmm": False})
        elif plan.body_template_id == "aten_addmm_inplace":
            body = self._api_aten_addmm_body({**(plan.parameters or {}), "inplace_addmm": True})
        elif plan.body_template_id == "aten_stream_overlap":
            body = self._api_stream_overlap_body(plan.parameters or {})
        elif plan.body_template_id == "shape_aware_dispatch":
            body = self._shape_aware_addmm_body()
        elif plan.use_custom_rank16_kernel:
            assert plan.block_config is not None
            body = self._custom_rank16_body(plan.block_config)
        elif plan.strategy_name == "cublas_rowmajor_three_sgemm":
            body = self._cublas_rowmajor_three_sgemm_body()
        elif plan.strategy_name == "cublas_sgemm_three_stage":
            body = self._cublas_three_stage_body(contiguous_bt=True)
        elif plan.strategy_name == "cublas_sgemm_strided_b_no_transpose":
            body = self._cublas_three_stage_body(contiguous_bt=False)
        elif plan.strategy_name == "measured_shape_aware_best_of_candidates":
            body = self._measured_shape_aware_body()
        elif plan.strategy_name == "measured_shape_aware_v2":
            body = self._measured_shape_aware_v2_body(branch_strategies or {})
        elif plan.strategy_name == "aten_addmm_inplace_contiguous_bt":
            body = self._aten_addmm_inplace_body(contiguous_bt=True)
        elif plan.strategy_name == "aten_addmm_inplace_strided_bt":
            body = self._aten_addmm_inplace_body(contiguous_bt=False)
        elif plan.strategy_name == "aten_addmm_out_contiguous_bt":
            body = self._aten_addmm_fused_body(use_mm=False, contiguous_bt=True)
        elif plan.strategy_name == "aten_addmm_out_strided_bt":
            body = self._aten_addmm_fused_body(use_mm=False, contiguous_bt=False)
        elif plan.strategy_name == "shape_aware_addmm":
            body = self._shape_aware_addmm_body()
        elif plan.strategy_name == "aten_addmm_fused_contiguous":
            body = self._aten_addmm_fused_body(use_mm=False, contiguous_bt=True)
        elif plan.strategy_name == "aten_mm_addmm_fused_contiguous":
            body = self._aten_addmm_fused_body(use_mm=True, contiguous_bt=True)
        elif plan.strategy_name == "aten_addmm_fused_strided_bt":
            body = self._aten_addmm_fused_body(use_mm=False, contiguous_bt=False)
        elif plan.strategy_name == "aten_decomposed_explicit_intermediate":
            body = self._aten_decomposed_body()
        else:
            body = self._aten_baseline_body()
        code = "\n".join(
            [
                "torch::Tensor forward(torch::Tensor W, torch::Tensor X, torch::Tensor A, torch::Tensor B) {",
                validation.code,
                "",
                body,
                "}",
            ]
        )
        return Component("forward_wrapper:torch_tensor_forward", code)

    @classmethod
    def _strategy_body(cls, strategy_name: str) -> str:
        if strategy_name == "cublas_sgemm_three_stage":
            return cls._cublas_three_stage_body(contiguous_bt=True)
        if strategy_name == "cublas_sgemm_strided_b_no_transpose":
            return cls._cublas_three_stage_body(contiguous_bt=False)
        return cls._aten_addmm_fused_body(use_mm=False, contiguous_bt=False)

    @classmethod
    def _measured_shape_aware_v2_body(cls, branch_strategies: dict[str, str]) -> str:
        small = cls._strategy_body(branch_strategies.get("small", "aten_addmm_out_strided_bt"))
        mid = cls._strategy_body(branch_strategies.get("mid", "aten_addmm_out_strided_bt"))
        large = cls._strategy_body(branch_strategies.get("large", "aten_addmm_out_strided_bt"))
        return "\n".join(
            [
                "  const auto d = W.size(0);",
                "  if (d <= 3840) {",
                *("  " + line if line else "" for line in small.splitlines()),
                "  }",
                "  if (d <= 4352) {",
                *("  " + line if line else "" for line in mid.splitlines()),
                "  }",
                "  {",
                *("  " + line if line else "" for line in large.splitlines()),
                "  }",
            ]
        )

    @staticmethod
    def _aten_baseline_body() -> str:
        return "\n".join(
            [
                "  auto T = torch::matmul(B.transpose(0, 1).contiguous(), X);",
                "  auto Y = torch::matmul(W, X);",
                "  return Y + torch::matmul(A, T);",
            ]
        )

    @staticmethod
    def _cublas_three_stage_body(*, contiguous_bt: bool) -> str:
        if contiguous_bt:
            btx_lines = [
                "  auto Bt = B.transpose(0, 1).contiguous();",
                "  row_major_sgemm(handle, 16, d, d, Bt.data_ptr<float>(), X.data_ptr<float>(), T.data_ptr<float>(), 0.0f);",
            ]
        else:
            btx_lines = [
                "  btx_from_row_major_b_no_transpose(handle, d, B.data_ptr<float>(), X.data_ptr<float>(), T.data_ptr<float>());",
            ]
        return "\n".join(
            [
                "  const at::cuda::CUDAGuard device_guard(W.device());",
                "  const int64_t d = W.size(0);",
                "  auto handle = current_blas_handle();",
                "  auto Y = torch::empty_like(W);",
                "  auto T = torch::empty({16, d}, W.options());",
                "",
                "  row_major_sgemm(handle, d, d, d, W.data_ptr<float>(), X.data_ptr<float>(), Y.data_ptr<float>(), 0.0f);",
                *btx_lines,
                "  row_major_sgemm(handle, d, d, 16, A.data_ptr<float>(), T.data_ptr<float>(), Y.data_ptr<float>(), 1.0f);",
                "  return Y;",
            ]
        )

    @staticmethod
    def _cublas_rowmajor_three_sgemm_body() -> str:
        return "\n".join(
            [
                "  const at::cuda::CUDAGuard device_guard(W.device());",
                "  const int d = static_cast<int>(W.size(0));",
                "  auto Y = torch::empty_like(W);",
                "  auto U = torch::empty({d, 16}, W.options());",
                "",
                "  auto handle = current_blas_handle();",
                "  const float zero = 0.0f;",
                "  const float one = 1.0f;",
                "",
                "  check_cublas(",
                "      cublasSgemm(handle,",
                "                  CUBLAS_OP_N, CUBLAS_OP_N,",
                "                  d, d, d,",
                "                  &one,",
                "                  X.data_ptr<float>(), d,",
                "                  W.data_ptr<float>(), d,",
                "                  &zero,",
                "                  Y.data_ptr<float>(), d),",
                "      \"cublasSgemm_rowmajor_WX\");",
                "",
                "  check_cublas(",
                "      cublasSgemm(handle,",
                "                  CUBLAS_OP_N, CUBLAS_OP_T,",
                "                  d, 16, d,",
                "                  &one,",
                "                  X.data_ptr<float>(), d,",
                "                  B.data_ptr<float>(), 16,",
                "                  &zero,",
                "                  U.data_ptr<float>(), d),",
                "      \"cublasSgemm_rowmajor_XTB\");",
                "",
                "  check_cublas(",
                "      cublasSgemm(handle,",
                "                  CUBLAS_OP_N, CUBLAS_OP_N,",
                "                  d, d, 16,",
                "                  &one,",
                "                  U.data_ptr<float>(), d,",
                "                  A.data_ptr<float>(), 16,",
                "                  &one,",
                "                  Y.data_ptr<float>(), d),",
                "      \"cublasSgemm_rowmajor_low_rank\");",
                "  return Y;",
            ]
        )

    @staticmethod
    def _measured_shape_aware_body() -> str:
        return "\n".join(
            [
                "  const auto d = W.size(0);",
                "  if (d <= 3840) {",
                "    const at::cuda::CUDAGuard device_guard(W.device());",
                "    auto handle = current_blas_handle();",
                "    auto Y = torch::empty_like(W);",
                "    auto T = torch::empty({16, d}, W.options());",
                "    row_major_sgemm(handle, d, d, d, W.data_ptr<float>(), X.data_ptr<float>(), Y.data_ptr<float>(), 0.0f);",
                "    btx_from_row_major_b_no_transpose(handle, d, B.data_ptr<float>(), X.data_ptr<float>(), T.data_ptr<float>());",
                "    row_major_sgemm(handle, d, d, 16, A.data_ptr<float>(), T.data_ptr<float>(), Y.data_ptr<float>(), 1.0f);",
                "    return Y;",
                "  }",
                "",
                "  auto Y = torch::matmul(W, X);",
                "  auto T = torch::matmul(B.transpose(0, 1), X);",
                "  if (d <= 4352) {",
                "    Y.addmm_(A, T, 1.0, 1.0);",
                "    return Y;",
                "  }",
                "  return torch::addmm(Y, A, T, 1.0, 1.0);",
            ]
        )

    @staticmethod
    def _aten_decomposed_body() -> str:
        return "\n".join(
            [
                "  auto Bt = B.transpose(0, 1).contiguous();",
                "  auto T = torch::matmul(Bt, X);",
                "  auto Y = torch::matmul(W, X);",
                "  auto L = torch::matmul(A, T);",
                "  Y.add_(L);",
                "  return Y;",
            ]
        )

    @staticmethod
    def _aten_addmm_fused_body(*, use_mm: bool, contiguous_bt: bool) -> str:
        btx_source = (
            "B.transpose(0, 1).contiguous()"
            if contiguous_bt
            else "B.transpose(0, 1)"
        )
        gemm = "torch::mm" if use_mm else "torch::matmul"
        return "\n".join(
            [
                f"  auto T = {gemm}({btx_source}, X);",
                f"  auto Y = {gemm}(W, X);",
                "  return torch::addmm(Y, A, T, 1.0, 1.0);",
            ]
        )

    @staticmethod
    def _aten_addmm_inplace_body(*, contiguous_bt: bool) -> str:
        btx_source = (
            "B.transpose(0, 1).contiguous()"
            if contiguous_bt
            else "B.transpose(0, 1)"
        )
        return "\n".join(
            [
                "  auto Y = torch::matmul(W, X);",
                f"  auto T = torch::matmul({btx_source}, X);",
                "  Y.addmm_(A, T, 1.0, 1.0);",
                "  return Y;",
            ]
        )

    @staticmethod
    def _api_aten_addmm_body(parameters: dict[str, Any]) -> str:
        contiguous_bt = bool(parameters.get("contiguous_bt", False))
        use_mm = bool(parameters.get("use_mm", False))
        inplace = bool(parameters.get("inplace_addmm", False))
        btx_source = "B.transpose(0, 1).contiguous()" if contiguous_bt else "B.transpose(0, 1)"
        gemm = "torch::mm" if use_mm else "torch::matmul"
        if inplace:
            return "\n".join(
                [
                    f"  auto T = {gemm}({btx_source}, X);",
                    f"  auto Y = {gemm}(W, X);",
                    "  Y.addmm_(A, T, 1.0, 1.0);",
                    "  return Y;",
                ]
            )
        return "\n".join(
            [
                f"  auto T = {gemm}({btx_source}, X);",
                f"  auto Y = {gemm}(W, X);",
                "  return torch::addmm(Y, A, T, 1.0, 1.0);",
            ]
        )

    @staticmethod
    def _api_stream_overlap_body(parameters: dict[str, Any]) -> str:
        contiguous_bt = bool(parameters.get("contiguous_bt", True))
        btx_source = "B.transpose(0, 1).contiguous()" if contiguous_bt else "B.transpose(0, 1)"
        return "\n".join(
            [
                "  const at::cuda::CUDAGuard device_guard(W.device());",
                "  auto current_stream = at::cuda::getCurrentCUDAStream();",
                "  auto side_stream = at::cuda::getStreamFromPool(false, W.device().index());",
                "  torch::Tensor T;",
                "  {",
                "    at::cuda::CUDAStreamGuard stream_guard(side_stream);",
                f"    T = torch::matmul({btx_source}, X);",
                "  }",
                "  auto Y = torch::matmul(W, X);",
                "  at::cuda::CUDAEvent done;",
                "  done.record(side_stream);",
                "  done.block(current_stream);",
                "  Y.addmm_(A, T, 1.0, 1.0);",
                "  return Y;",
            ]
        )

    @staticmethod
    def _shape_aware_addmm_body() -> str:
        return "\n".join(
            [
                "  const auto d = W.size(0);",
                "  auto Y = torch::matmul(W, X);",
                "",
                "  if (d <= 3840) {",
                "    auto T = torch::matmul(B.transpose(0, 1), X);",
                "    return torch::addmm(Y, A, T, 1.0, 1.0);",
                "  }",
                "",
                "  if (d <= 4352) {",
                "    auto T = torch::matmul(B.transpose(0, 1).contiguous(), X);",
                "    Y.addmm_(A, T, 1.0, 1.0);",
                "    return Y;",
                "  }",
                "",
                "  auto T = torch::matmul(B.transpose(0, 1), X);",
                "  return torch::addmm(Y, A, T, 1.0, 1.0);",
            ]
        )

    @staticmethod
    def _custom_rank16_body(block: BlockConfig) -> str:
        return "\n".join(
            [
                "  const at::cuda::CUDAGuard device_guard(W.device());",
                "  auto Wc = W.contiguous();",
                "  auto Xc = X.contiguous();",
                "  auto Ac = A.contiguous();",
                "  auto Bc = B.contiguous();",
                "  auto T = torch::matmul(Bc.transpose(0, 1).contiguous(), Xc).contiguous();",
                "  auto Y = torch::matmul(Wc, Xc).contiguous();",
                "",
                "  const int64_t d = Y.size(0);",
                f"  const dim3 block({block.x}, {block.y});",
                "  const dim3 grid((d + block.x - 1) / block.x, (d + block.y - 1) / block.y);",
                "  add_rank16_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(",
                "      Y.data_ptr<float>(), Ac.data_ptr<float>(), T.data_ptr<float>(), d);",
                "  C10_CUDA_KERNEL_LAUNCH_CHECK();",
                "  return Y;",
            ]
        )


class TranslationUnitGenerator:
    """Assemble a self-contained PyTorch extension translation unit."""

    def includes(self, *, needs_cuda: bool) -> Component:
        headers = ["#include <torch/extension.h>"]
        if needs_cuda:
            headers.extend(
                [
                    "#include <ATen/cuda/CUDAContext.h>",
                    "#include <ATen/cuda/CUDAEvent.h>",
                    "#include <cublas_v2.h>",
                    "#include <c10/cuda/CUDAException.h>",
                    "#include <c10/cuda/CUDAGuard.h>",
                ]
            )
        return Component("translation_unit:includes", "\n".join(headers))

    def pybind(self, *, doc: str) -> Component:
        code = "\n".join(
            [
                "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {",
                f'  m.def("forward", &forward, "{doc}");',
                "}",
            ]
        )
        return Component("translation_unit:pybind", code)

    def assemble(self, components: list[Component]) -> str:
        return "\n\n".join(component.code for component in components) + "\n"


class CandidateGenerator:
    """Generate deterministic candidates from explicit strategy plans."""

    def __init__(self, candidates_dir: Path) -> None:
        self.candidates_dir = candidates_dir
        self.candidates_dir.mkdir(parents=True, exist_ok=True)
        self.kernel_generator = KernelFragmentGenerator()
        self.forward_generator = ForwardWrapperGenerator()
        self.translation_unit_generator = TranslationUnitGenerator()

    def generate(self, max_candidates: int) -> list[CandidateSpec]:
        plans: list[StrategyPlan] = []
        seen: set[str] = set()
        for plan in self._ordered_plans():
            if plan.strategy_name in seen:
                continue
            seen.add(plan.strategy_name)
            plans.append(plan)
        return [self._synthesize(plan) for plan in plans[:max_candidates]]

    def synthesize_external_plans(self, plans: list[StrategyPlan]) -> list[CandidateSpec]:
        return [self._synthesize(plan) for plan in plans]

    def _ordered_plans(self) -> list[StrategyPlan]:
        """Keep the previous best family in the default budget; leave riskier sprint ideas opt-in."""

        stable_default_order = {
            "aten_baseline": 0,
            "aten_decomposed_explicit_intermediate": 1,
            "aten_addmm_fused_contiguous": 2,
            "aten_mm_addmm_fused_contiguous": 3,
            "cublas_rowmajor_three_sgemm": 4,
            "aten_addmm_fused_strided_bt": 5,
            "aten_addmm_inplace_contiguous_bt": 6,
            "aten_addmm_inplace_strided_bt": 7,
            "aten_addmm_out_contiguous_bt": 8,
            "aten_addmm_out_strided_bt": 9,
            "custom_lora_add_kernel_16x16": 9,
            "custom_lora_add_kernel_32x8": 10,
            "shape_aware_addmm": 11,
            "aten_gemm_plus_custom_rank16_add": 12,
            "cublas_sgemm_three_stage": 20,
            "cublas_sgemm_strided_b_no_transpose": 21,
            "measured_shape_aware_best_of_candidates": 22,
        }
        return sorted(
            self._plans(),
            key=lambda plan: (
                stable_default_order.get(plan.strategy_name, 100),
                plan.candidate_id,
            ),
        )

    def generate_measured_shape_aware_v2(self, branch_strategies: dict[str, str]) -> CandidateSpec:
        plan = StrategyPlan(
            candidate_id="candidate_measured_shape_aware_v2",
            strategy_name="measured_shape_aware_v2",
            decomposition=OperatorDecomposition(
                wx="range branch selects the measured fastest verified W@X implementation family",
                btx="range branch selects the measured fastest verified B^T@X implementation family",
                low_rank_add="range branch selects the measured fastest verified low-rank add implementation family",
            ),
            expected_benefit="combines per-range winners from the search pass without exact-shape specialization",
            risk="may overfit public-range timing noise, so it must be recompiled and rebenchmarked before promotion",
            use_cublas_sgemm=True,
        )
        return self._synthesize(plan, branch_strategies=branch_strategies)

    def write_candidate(self, spec: CandidateSpec) -> Path:
        path = self.candidates_dir / f"{spec.candidate_id}.cu"
        path.write_text(spec.source, encoding="utf-8")
        return path

    def _plans(self) -> list[StrategyPlan]:
        base_decomposition = OperatorDecomposition(
            wx="ATen torch::matmul(W, X)",
            btx="ATen torch::matmul(B.transpose(0, 1).contiguous(), X)",
            low_rank_add="ATen torch::matmul(A, T) followed by add",
        )
        return [
            StrategyPlan(
                candidate_id="candidate_000_aten_baseline",
                strategy_name="aten_baseline",
                decomposition=base_decomposition,
                expected_benefit="correctness reference and compile sanity check",
                risk="usually similar to PyTorch reference speed",
            ),
            StrategyPlan(
                candidate_id="candidate_001_aten_addmm_out_strided_bt",
                strategy_name="aten_addmm_out_strided_bt",
                decomposition=OperatorDecomposition(
                    wx="ATen torch::matmul(W, X)",
                    btx="ATen torch::matmul(B.transpose(0, 1), X) without explicit contiguous copy",
                    low_rank_add="torch::addmm(Y, A, T, beta=1, alpha=1)",
                ),
                expected_benefit="keeps the previous promoted family early in the search as a regression fallback candidate",
                risk="backend may insert an implicit copy or choose a slower strided path",
            ),
            StrategyPlan(
                candidate_id="candidate_002_cublas_sgemm_three_stage",
                strategy_name="cublas_sgemm_three_stage",
                decomposition=OperatorDecomposition(
                    wx="direct cuBLAS SGEMM for W@X into Y",
                    btx="direct cuBLAS SGEMM using B.transpose(0, 1).contiguous() @ X into T",
                    low_rank_add="direct cuBLAS SGEMM for A@T with beta=1 into Y",
                ),
                expected_benefit="removes ATen matmul/addmm dispatch overhead while preserving cuBLAS GEMM quality",
                risk="manual row-major cuBLAS mapping may not beat ATen for all shapes",
                use_cublas_sgemm=True,
            ),
            StrategyPlan(
                candidate_id="candidate_002b_cublas_rowmajor_three_sgemm",
                strategy_name="cublas_rowmajor_three_sgemm",
                decomposition=OperatorDecomposition(
                    wx="direct cuBLAS SGEMM uses row-major/column-major duality to compute W@X into Y",
                    btx="direct cuBLAS SGEMM computes U=X^T@B, the transpose of B^T@X, without materializing B^T",
                    low_rank_add="direct cuBLAS SGEMM computes Y += U@A^T in column-major view, equivalent to A@(B^T@X)",
                ),
                expected_benefit="matches the high-scoring three-SGEMM formulation with no B.T contiguous copy and no dxd low-rank temporary",
                risk="relies on correct row-major/column-major interpretation and PyTorch cuBLAS handle math mode",
                use_cublas_sgemm=True,
            ),
            StrategyPlan(
                candidate_id="candidate_003_cublas_sgemm_strided_b_no_transpose",
                strategy_name="cublas_sgemm_strided_b_no_transpose",
                decomposition=OperatorDecomposition(
                    wx="direct cuBLAS SGEMM for W@X into Y",
                    btx="direct cuBLAS SGEMM computes B^T@X from original row-major B using CUBLAS_OP_T",
                    low_rank_add="direct cuBLAS SGEMM for A@T with beta=1 into Y",
                ),
                expected_benefit="avoids constructing B.T while keeping all three stages in cuBLAS",
                risk="strided-B cuBLAS mapping may have less favorable memory access than an explicit compact B^T",
                use_cublas_sgemm=True,
            ),
            StrategyPlan(
                candidate_id="candidate_004_measured_shape_aware_best_of_candidates",
                strategy_name="measured_shape_aware_best_of_candidates",
                decomposition=OperatorDecomposition(
                    wx="branch by d: direct cuBLAS for low range, ATen matmul for mid/high ranges",
                    btx="branch by d: cuBLAS no-transpose B for low range, ATen strided B^T otherwise",
                    low_rank_add="branch by d: cuBLAS beta=1 or ATen addmm/addmm_",
                ),
                expected_benefit="uses prior measured families to choose a range-specific implementation without exact-shape specialization",
                risk="range branches can overfit public sizes if timings are noisy",
                use_cublas_sgemm=True,
            ),
            StrategyPlan(
                candidate_id="candidate_005_aten_addmm_inplace_strided_bt",
                strategy_name="aten_addmm_inplace_strided_bt",
                decomposition=OperatorDecomposition(
                    wx="ATen torch::matmul(W, X)",
                    btx="ATen torch::matmul(B.transpose(0, 1), X) without explicit contiguous copy",
                    low_rank_add="Y.addmm_(A, T, beta=1, alpha=1) mutates the W@X output in place",
                ),
                expected_benefit="combines strided B^T dispatch with output-buffer reuse",
                risk="strided B^T may trigger an implicit copy and in-place addmm may not improve runtime",
            ),
            StrategyPlan(
                candidate_id="candidate_006_aten_addmm_inplace_contiguous_bt",
                strategy_name="aten_addmm_inplace_contiguous_bt",
                decomposition=OperatorDecomposition(
                    wx="ATen torch::matmul(W, X)",
                    btx="ATen torch::matmul(B.transpose(0, 1).contiguous(), X)",
                    low_rank_add="Y.addmm_(A, T, beta=1, alpha=1) mutates the W@X output in place",
                ),
                expected_benefit="reuses the W@X output buffer and avoids allocating a separate addmm return tensor",
                risk="in-place addmm may dispatch similarly to out-of-place addmm and give little speedup",
            ),
            StrategyPlan(
                candidate_id="candidate_007_aten_addmm_inplace_strided_bt",
                strategy_name="aten_addmm_inplace_strided_bt",
                decomposition=OperatorDecomposition(
                    wx="ATen torch::matmul(W, X)",
                    btx="ATen torch::matmul(B.transpose(0, 1), X) without explicit contiguous copy",
                    low_rank_add="Y.addmm_(A, T, beta=1, alpha=1) mutates the W@X output in place",
                ),
                expected_benefit="combines strided B^T dispatch with output-buffer reuse",
                risk="strided B^T may trigger an implicit copy and in-place addmm may not improve runtime",
            ),
            StrategyPlan(
                candidate_id="candidate_008_aten_addmm_out_contiguous_bt",
                strategy_name="aten_addmm_out_contiguous_bt",
                decomposition=OperatorDecomposition(
                    wx="ATen torch::matmul(W, X)",
                    btx="ATen torch::matmul(B.transpose(0, 1).contiguous(), X)",
                    low_rank_add="torch::addmm(Y, A, T, beta=1, alpha=1) returns the fused low-rank add result",
                ),
                expected_benefit="uses GEMM beta path for the low-rank term and removes one explicit elementwise add",
                risk="out-of-place addmm may allocate similarly to matmul plus add on this PyTorch build",
            ),
            StrategyPlan(
                candidate_id="candidate_009_custom_lora_add_kernel_16x16",
                strategy_name="custom_lora_add_kernel_16x16",
                decomposition=OperatorDecomposition(
                    wx="ATen/cuBLAS torch::matmul(W, X)",
                    btx="ATen/cuBLAS torch::matmul(B.transpose(0, 1).contiguous(), X)",
                    low_rank_add="generated CUDA elementwise rank-16 fused add into Y with a 16x16 block",
                ),
                expected_benefit="avoids launching a small-rank GEMM for A @ T and fuses add into one memory pass",
                risk="custom add kernel may be memory-bandwidth limited or slower than cuBLAS for some d",
                block_config=BlockConfig(16, 16),
                use_custom_rank16_kernel=True,
            ),
            StrategyPlan(
                candidate_id="candidate_010_custom_lora_add_kernel_32x8",
                strategy_name="custom_lora_add_kernel_32x8",
                decomposition=OperatorDecomposition(
                    wx="ATen/cuBLAS torch::matmul(W, X)",
                    btx="ATen/cuBLAS torch::matmul(B.transpose(0, 1).contiguous(), X)",
                    low_rank_add="generated CUDA elementwise rank-16 fused add into Y with a 32x8 block",
                ),
                expected_benefit="tests a wider-column block that may improve coalescing for the rank-16 add pass",
                risk="custom add kernel may be memory-bandwidth limited or slower than cuBLAS for some d",
                block_config=BlockConfig(32, 8),
                use_custom_rank16_kernel=True,
            ),
            StrategyPlan(
                candidate_id="candidate_011_shape_aware_addmm",
                strategy_name="shape_aware_addmm",
                decomposition=OperatorDecomposition(
                    wx="ATen torch::matmul(W, X)",
                    btx="branch by d: strided B^T for small/large d, contiguous B^T for midrange d",
                    low_rank_add="branch by d: out-of-place addmm or in-place addmm_ depending on range",
                ),
                expected_benefit="lets the agent test d-range-specific choices while preserving correctness for the full public interval",
                risk="branch choices may overfit noisy public-size timings and not generalize to hidden d values",
            ),
            StrategyPlan(
                candidate_id="candidate_012_aten_decomposed",
                strategy_name="aten_decomposed_explicit_intermediate",
                decomposition=base_decomposition,
                expected_benefit="reduces ambiguity in intermediate materialization and enables in-place add",
                risk="may add no speedup if ATen already chooses the same graph",
            ),
            StrategyPlan(
                candidate_id="candidate_013_aten_addmm_fused_contiguous",
                strategy_name="aten_addmm_fused_contiguous",
                decomposition=OperatorDecomposition(
                    wx="ATen torch::matmul(W, X)",
                    btx="ATen torch::matmul(B.transpose(0, 1).contiguous(), X)",
                    low_rank_add="torch::addmm(Y, A, T, beta=1, alpha=1) to avoid separate A@T temporary plus add",
                ),
                expected_benefit="legacy candidate retained for comparison with previous sprint logs",
                risk="duplicates aten_addmm_out_contiguous_bt behavior under the previous strategy name",
            ),
            StrategyPlan(
                candidate_id="candidate_014_aten_mm_addmm_fused_contiguous",
                strategy_name="aten_mm_addmm_fused_contiguous",
                decomposition=OperatorDecomposition(
                    wx="ATen torch::mm(W, X)",
                    btx="ATen torch::mm(B.transpose(0, 1).contiguous(), X)",
                    low_rank_add="torch::addmm(Y, A, T, beta=1, alpha=1)",
                ),
                expected_benefit="uses rank-2 mm dispatch and fused addmm for slightly lower overhead",
                risk="mm and matmul often dispatch to the same backend for 2D tensors",
            ),
            StrategyPlan(
                candidate_id="candidate_015_aten_addmm_fused_strided_bt",
                strategy_name="aten_addmm_fused_strided_bt",
                decomposition=OperatorDecomposition(
                    wx="ATen torch::matmul(W, X)",
                    btx="ATen torch::matmul(B.transpose(0, 1), X) without explicit contiguous copy",
                    low_rank_add="torch::addmm(Y, A, T, beta=1, alpha=1)",
                ),
                expected_benefit="legacy current-best strategy retained for reproducibility",
                risk="backend may insert an implicit copy or choose a slower strided path",
            ),
            StrategyPlan(
                candidate_id="candidate_016_custom_rank16_32x16",
                strategy_name="aten_gemm_plus_custom_rank16_add",
                decomposition=OperatorDecomposition(
                    wx="ATen/cuBLAS torch::matmul(W, X)",
                    btx="ATen/cuBLAS torch::matmul(B.transpose(0, 1).contiguous(), X)",
                    low_rank_add="generated CUDA elementwise rank-16 fused add into Y",
                ),
                expected_benefit="legacy custom-kernel tile retained for comparison with previous sprint logs",
                risk="custom add kernel may be memory-bandwidth limited or slower than cuBLAS for some d",
                block_config=BlockConfig(32, 16),
                use_custom_rank16_kernel=True,
            ),
        ]

    def _synthesize(self, plan: StrategyPlan, branch_strategies: dict[str, str] | None = None) -> CandidateSpec:
        components: list[Component] = []
        needs_cuda = plan.use_custom_rank16_kernel or plan.use_cublas_sgemm or plan.use_cuda_streams
        components.append(self.translation_unit_generator.includes(needs_cuda=needs_cuda))
        if plan.use_custom_rank16_kernel:
            components.append(self.kernel_generator.rank16_add_kernel())
        if plan.use_cublas_sgemm:
            components.append(self.kernel_generator.cublas_sgemm_helpers())
        validation = self.forward_generator.common_validation(require_cuda_float=needs_cuda)
        components.append(self.forward_generator.forward(plan=plan, validation=validation, branch_strategies=branch_strategies))
        components.append(
            self.translation_unit_generator.pybind(
                doc=f"LoRA forward generated by strategy {plan.strategy_name}"
            )
        )
        source = self.translation_unit_generator.assemble(components)
        component_names = [component.name for component in components]
        metadata = {
            "requires_cuda": needs_cuda,
            "requires_float32": needs_cuda,
            "required_rank": 16,
            "promotion_requires_all_d_correct": True,
            "source_assembly": "strategy_plan_plus_generated_components",
            "origin": plan.origin,
            "body_template_id": plan.body_template_id,
            "parameters": plan.parameters or {},
            "hypothesis": plan.hypothesis,
        }
        return CandidateSpec(
            candidate_id=plan.candidate_id,
            strategy_name=plan.strategy_name,
            decomposition=asdict(plan.decomposition),
            generated_components=component_names,
            block_config=None if plan.block_config is None else asdict(plan.block_config),
            expected_benefit=plan.expected_benefit,
            risk=plan.risk,
            validation_metadata=metadata,
            source=source,
        )
