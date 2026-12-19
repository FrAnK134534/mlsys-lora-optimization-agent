"""Baseline source management for the LoRA operator submission."""

from __future__ import annotations

from pathlib import Path


BASELINE_SOURCE = r'''#include <torch/extension.h>

torch::Tensor forward(torch::Tensor W, torch::Tensor X, torch::Tensor A, torch::Tensor B) {
  TORCH_CHECK(W.dim() == 2 && X.dim() == 2 && A.dim() == 2 && B.dim() == 2,
              "all inputs must be rank-2 tensors");
  TORCH_CHECK(W.size(0) == W.size(1), "W must be square");
  TORCH_CHECK(X.size(0) == W.size(1), "X has incompatible rows");
  TORCH_CHECK(A.size(0) == W.size(0), "A has incompatible rows");
  TORCH_CHECK(B.size(0) == X.size(0), "B has incompatible rows");
  TORCH_CHECK(A.size(1) == B.size(1), "A and B rank dimensions must match");

  auto T = torch::matmul(B.transpose(0, 1).contiguous(), X);
  auto Y = torch::matmul(W, X);
  return Y + torch::matmul(A, T);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward, "LoRA forward baseline");
}
'''


def ensure_baseline(path: Path, *, force: bool = False) -> bool:
    """Ensure a correctness-first implementation is present.

    Returns True when the file was created or refreshed.
    """

    if force or not path.exists() or path.stat().st_size == 0:
        path.write_text(BASELINE_SOURCE, encoding="utf-8")
        return True
    return False
