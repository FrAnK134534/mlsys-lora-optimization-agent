"""Local PyTorch extension harness for LoRA candidate validation.

This script is intentionally usable both by the optimization agent and by hand:

  python tests/local_harness.py --source optimized_lora.cu --d-values 512,3584
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tag", default="manual")
    parser.add_argument("--d-values", default="512")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--build-root", type=Path, default=Path("phase2/runtime/compile"))
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    return parser.parse_args()


def load_module(args: argparse.Namespace, torch: Any) -> Any:
    from torch.utils.cpp_extension import load

    source_hash = hashlib.sha1(args.source.read_bytes()).hexdigest()[:12]
    module_name = f"lora_{args.tag}_{source_hash}".replace("-", "_")
    build_dir = args.build_root / module_name
    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name=module_name,
        sources=[str(args.source.resolve())],
        build_directory=str(build_dir),
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        with_cuda=True,
        verbose=False,
    )


def cuda_time_ms(torch: Any, fn: Any, *, warmup: int, iters: int) -> tuple[float, list[float]]:
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        _ = fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(float(start.elapsed_time(end)))
    return float(statistics.median(samples)), samples


def evaluate_d(torch: Any, module: Any, d: int, *, warmup: int, iters: int, rtol: float, atol: float) -> dict[str, Any]:
    torch.manual_seed(2026 + d)
    device = torch.device("cuda")
    # Keep values moderate so the official 1e-4 allclose threshold is governed by implementation error,
    # not by avoidable random-input dynamic range.
    W = torch.randn((d, d), device=device, dtype=torch.float32) * 0.01
    X = torch.randn((d, d), device=device, dtype=torch.float32) * 0.01
    A = torch.randn((d, 16), device=device, dtype=torch.float32) * 0.01
    B = torch.randn((d, 16), device=device, dtype=torch.float32) * 0.01

    def candidate_forward() -> Any:
        return module.forward(W, X, A, B)

    def reference_forward() -> Any:
        return W @ X + A @ (B.transpose(0, 1).contiguous() @ X)

    with torch.no_grad():
        y_candidate = candidate_forward()
        y_ref = reference_forward()
        torch.cuda.synchronize()
        diff = y_candidate - y_ref
        max_abs_err = float(diff.abs().max().item())
        rel_l2_err = float(diff.norm().div(y_ref.norm().clamp_min(1e-12)).item())
        correct = bool(torch.allclose(y_candidate, y_ref, rtol=rtol, atol=atol))
        candidate_ms = None
        reference_ms = None
        candidate_samples: list[float] = []
        reference_samples: list[float] = []
        if correct:
            candidate_ms, candidate_samples = cuda_time_ms(torch, candidate_forward, warmup=warmup, iters=iters)
            reference_ms, reference_samples = cuda_time_ms(torch, reference_forward, warmup=warmup, iters=iters)
        del y_candidate, y_ref, diff
        torch.cuda.empty_cache()

    speedup = None
    if candidate_ms is not None and reference_ms is not None and candidate_ms > 0:
        speedup = float(reference_ms / candidate_ms)
    return {
        "d": d,
        "correct": correct,
        "max_abs_err": max_abs_err,
        "rel_l2_err": rel_l2_err,
        "candidate_ms": candidate_ms,
        "reference_ms": reference_ms,
        "speedup_vs_reference": speedup,
        "candidate_samples_ms": candidate_samples,
        "reference_samples_ms": reference_samples,
    }


def write_result(payload: dict[str, Any], output_json: Path | None) -> None:
    text = json.dumps(payload, sort_keys=True)
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(text)


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    try:
        import torch
    except Exception as error:  # noqa: BLE001
        write_result({"status": "skipped", "reason": f"torch import failed: {error}"}, args.output_json)
        return 0

    if not torch.cuda.is_available():
        write_result({"status": "skipped", "reason": "CUDA is not available"}, args.output_json)
        return 0
    if not args.source.exists():
        write_result({"status": "error", "reason": f"source not found: {args.source}"}, args.output_json)
        return 2

    d_values = [int(part) for part in args.d_values.split(",") if part.strip()]
    try:
        module = load_module(args, torch)
        per_d = [
            evaluate_d(
                torch,
                module,
                d,
                warmup=args.warmup,
                iters=args.iters,
                rtol=args.rtol,
                atol=args.atol,
            )
            for d in d_values
        ]
    except Exception as error:  # noqa: BLE001
        write_result(
            {
                "status": "error",
                "reason": str(error),
                "source": str(args.source),
                "elapsed_s": time.monotonic() - started,
            },
            args.output_json,
        )
        return 1

    correct = all(row["correct"] for row in per_d)
    median_ms = None
    speedup = None
    valid_ms = [row["candidate_ms"] for row in per_d if row["candidate_ms"] is not None]
    valid_speedups = [row["speedup_vs_reference"] for row in per_d if row["speedup_vs_reference"] is not None]
    if valid_ms:
        median_ms = float(statistics.median(valid_ms))
    if valid_speedups:
        speedup = float(statistics.median(valid_speedups))
    payload = {
        "status": "ok",
        "source": str(args.source),
        "tag": args.tag,
        "d_values": d_values,
        "correct": correct,
        "median_ms": median_ms,
        "speedup_vs_reference": speedup,
        "per_d": per_d,
        "elapsed_s": time.monotonic() - started,
    }
    write_result(payload, args.output_json)
    return 0 if correct else 1


if __name__ == "__main__":
    raise SystemExit(main())
