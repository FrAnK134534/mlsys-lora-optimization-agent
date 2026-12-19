"""Prompt builders for benchmark code generation."""

from __future__ import annotations

import json

from phase1.models.plan import CodegenRequest


def build_codegen_system_prompt() -> str:
    """System prompt for CUDA benchmark synthesis."""

    return (
        "You generate CUDA C++17 micro-benchmarks for hardware probing.\n"
        "Do not use third-party benchmark code.\n"
        "Generate a compile-ready single-file CUDA program that accepts `--json` and prints JSON.\n"
        "Always emit a legal JSON object on stdout when `--json` is passed.\n"
        "The top-level JSON must include: target, measurements, notes, warnings.\n"
        "measurements should be a non-empty array whenever a value can be measured.\n"
        "Each measurement should include at least name, value, and unit, and may also include target-specific keys.\n"
        "If measurement is unavailable, still emit structured JSON with measurements: [] plus notes/warnings.\n"
        "Prefer these standard headers unless clearly unnecessary: <cuda_runtime.h>, <cstdio>, <cstdlib>, <cstring>, <string>, <vector>, <iostream>.\n"
        "Never use __smid(); for SM ID use inline PTX such as asm volatile(\"mov.u32 %0, %%smid;\" : \"=r\"(sm_id));.\n"
        "Return strict JSON with keys: file_name, rationale, source_code.\n"
        "Do not wrap the JSON in markdown fences.\n"
        "The source_code must be newly written for the requested target, not a verbatim copy of a stored template.\n"
        "Prefer clear benchmark logic, explicit timing, and machine-readable outputs."
    )


def build_codegen_user_prompt(request: CodegenRequest) -> str:
    """User prompt describing the target, strategy, and prior attempt feedback."""

    payload = {
        "target": request.target,
        "attempt_index": request.attempt_index,
        "probe_family": request.strategy.probe_family,
        "design_brief": request.strategy.design_brief,
        "constraints": request.strategy.constraints,
        "expected_measurements": request.strategy.expected_measurements,
        "generator_hints": request.strategy.generator_hints,
        "compile_constraints": request.compile_constraints,
        "prior_failures": request.prior_failures,
        "prior_measurements": request.prior_measurements,
    }
    return (
        "Generate a new CUDA micro-benchmark candidate for the following request.\n"
        "If this is a retry, fix the previously observed failures instead of emitting the same program again.\n"
        "Emit strict JSON only.\n\n"
        f"{json.dumps(payload, indent=2, ensure_ascii=False)}"
    )
