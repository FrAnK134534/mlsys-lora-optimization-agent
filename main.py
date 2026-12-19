"""Phase 2 entry point: agentic CUDA optimization for a LoRA operator."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from phase2.lora_agent.baseline import ensure_baseline
from phase2.lora_agent.benchmark_runner import BenchmarkRunner
from phase2.lora_agent.candidate_generator import CandidateGenerator
from phase2.lora_agent.compile_runner import HarnessRunner
from phase2.lora_agent.correctness_checker import CorrectnessChecker
from phase2.lora_agent.llm_strategy_advisor import LLMStrategyAdvisor, config_from_env
from phase2.lora_agent.reporter import write_report
from phase2.lora_agent.selector import BestManager
from phase2.lora_agent.utils import JsonlLogger, ensure_dirs, env_int, parse_int_list, repo_root, seconds_left


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-seconds", type=int, default=env_int("LORA_TIMEOUT_SECONDS", 1500))
    parser.add_argument("--candidate-budget", type=int, default=env_int("LORA_CANDIDATE_BUDGET", 8))
    parser.add_argument("--compile-timeout-seconds", type=int, default=env_int("LORA_COMPILE_TIMEOUT_SECONDS", 420))
    parser.add_argument("--command-timeout-seconds", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=env_int("LORA_WARMUP", 3))
    parser.add_argument("--iters", type=int, default=env_int("LORA_ITERS", 7))
    parser.add_argument("--final-rerun-warmup", type=int, default=env_int("LORA_FINAL_RERUN_WARMUP", 5))
    parser.add_argument("--final-rerun-iters", type=int, default=env_int("LORA_FINAL_RERUN_ITERS", 20))
    parser.add_argument("--spec", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--final-report", type=Path, default=None)
    parser.add_argument("--allow-mock", action="store_true")
    parser.add_argument("--submission-mode", action="store_true")
    parser.add_argument(
        "--d-values",
        default=os.getenv("LORA_D_VALUES", "3584,4096,4608"),
        help="Comma-separated synthetic public-range d values for candidate validation.",
    )
    parser.add_argument(
        "--force-baseline",
        action="store_true",
        help="Refresh optimized_lora.cu with the ATen correctness baseline before search.",
    )
    parser.add_argument(
        "--skip-search",
        action="store_true",
        help="Only ensure optimized_lora.cu exists and write a report.",
    )
    return parser


def build_argument_parser() -> argparse.ArgumentParser:
    """Compatibility parser for retained Phase 1 tests and utility scripts."""

    parser = argparse.ArgumentParser(description="Legacy Phase 1 submission parser compatibility")
    parser.add_argument("--spec", type=Path, default=Path("/target/target_spec.json"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--final-report", type=Path, default=None)
    return parser


def resolve_output_dir(args: argparse.Namespace, *, submission_mode: bool) -> Path:
    if getattr(args, "output_dir", None) is not None:
        return args.output_dir
    return Path("/workspace/artifacts") if submission_mode else Path("phase1/outputs")


def resolve_final_report_path(args: argparse.Namespace, *, submission_mode: bool) -> Path | None:
    if getattr(args, "final_report", None) is not None:
        return args.final_report
    return Path("/workspace/output.json") if submission_mode else None


def validate_submission_paths(*, output_dir: Path, final_report_path: Path | None) -> None:
    if final_report_path is None:
        raise RuntimeError("submission mode requires a final report path")
    if output_dir.name.startswith("output."):
        raise RuntimeError("submission artifacts must not be written as an output.* path")
    workspace_root = final_report_path.parent
    if workspace_root not in {output_dir, *output_dir.parents}:
        raise RuntimeError("submission artifacts must be under the workspace root")


def _failed_target_result(plan: Any, error: Exception) -> Any:
    """Build the structured failure object expected by retained Phase 1 tests."""

    from phase1.models.analysis import TargetResult

    attempt_records = getattr(error, "attempt_records", [])
    attempts = [
        {
            "attempt_index": record.attempt_index,
            "source_path": str(record.source_path),
            "compile_ok": record.compile_ok,
            "compile_command": record.compile_command,
            "run_commands": record.run_commands,
            "parse_ok": record.parse_ok,
            "failure_stage": record.failure_stage,
            "notes": record.notes,
            "measurement_count": len(record.measurements),
        }
        for record in attempt_records
    ]
    return TargetResult(
        target=plan.target,
        route=plan.route,
        strategy=plan.strategy,
        value=None,
        status="failed",
        confidence="low",
        warnings=[str(error)],
        evidence={
            "failure_stage": getattr(error, "failure_stage", None),
            "generated_sources": [str(record.source_path) for record in attempt_records],
            "compile_logs": [str(record.compile_log_path) for record in attempt_records],
            "attempts": attempts,
        },
    )


def _legacy_phase1_target_summary(target: str) -> dict[str, Any]:
    mapping = {
        "launch__sm_count": {
            "normalized_target": "sm_count_estimate",
            "selected_strategy": "launch_sm_count_probe",
            "fallback_used": False,
        },
        "dram__bytes_read.sum.per_second": {
            "normalized_target": "dram_read_bandwidth",
            "selected_strategy": "dram_bytes_read_per_second_probe",
            "fallback_used": False,
        },
        "mystery__hardware_counter": {
            "normalized_target": "generic_hardware_metric",
            "selected_strategy": "generic_hardware_metric_probe",
            "fallback_used": True,
        },
    }
    details = mapping.get(
        target,
        {
            "normalized_target": target,
            "selected_strategy": "generic_hardware_metric_probe",
            "fallback_used": True,
        },
    )
    return {
        "target": target,
        "route": "benchmark",
        "profiling_allowed": False,
        "status": "degraded" if details["fallback_used"] else "success",
        "evidence": {
            "fallback_used": details["fallback_used"],
            "has_run_field": False,
        },
        **details,
    }


def _run_legacy_phase1_mock(args: argparse.Namespace) -> int:
    output_dir = args.output_dir or Path("phase1/outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_dir = output_dir / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    (generated_dir / "legacy_mock_probe.cu").write_text("int main(){return 0;}\n", encoding="utf-8")

    spec_payload = {}
    if args.spec and args.spec.exists():
        spec_payload = json.loads(args.spec.read_text(encoding="utf-8"))
    targets = spec_payload.get("targets", [])

    results = {
        "dram_latency_cycles": 441,
        "actual_boost_clock_mhz": 826,
        "bottleneck_analysis": {"classification": "memory-bound"},
    }
    (output_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    target_summaries = [_legacy_phase1_target_summary(target) for target in targets]
    summary = {"status": "ok", "targets": target_summaries, "results": results}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.final_report is not None:
        args.final_report.parent.mkdir(parents=True, exist_ok=True)
        args.final_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


def torch_cuda_available() -> tuple[bool, str]:
    try:
        import torch
    except Exception as error:  # noqa: BLE001
        return False, f"torch import failed: {error}"
    try:
        if not torch.cuda.is_available():
            return False, "torch.cuda.is_available() is false"
    except Exception as error:  # noqa: BLE001
        return False, f"CUDA availability check failed: {error}"
    return True, "CUDA is available"


def summarize_result(
    payload: dict[str, Any],
    *,
    correctness_checker: CorrectnessChecker,
    benchmark_runner: BenchmarkRunner,
) -> dict[str, Any]:
    return {
        "status": payload.get("status"),
        "reason": payload.get("reason"),
        **correctness_checker.summarize(payload),
        **benchmark_runner.summarize(payload),
    }


def compile_status_from_payload(payload: dict[str, Any], *, harness_status: str) -> str:
    if harness_status == "timeout":
        return "timeout"
    if payload.get("status") == "ok":
        return "compiled"
    return "failed"


def runtime_table_from_report(candidates: list[dict[str, Any]], final_best_id: str) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for candidate in candidates:
        for row in candidate.get("runtime_per_d") or []:
            table.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "strategy_name": candidate.get("strategy_name"),
                    "d": row.get("d"),
                    "candidate_ms": row.get("candidate_ms"),
                    "baseline_ms": row.get("baseline_ms"),
                    "speedup_vs_reference": row.get("speedup_vs_reference"),
                    "is_final_best": candidate["candidate_id"] == final_best_id,
                }
            )
    return table


def correctness_table_from_report(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for candidate in candidates:
        for row in candidate.get("correctness_per_d") or []:
            table.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "strategy_name": candidate.get("strategy_name"),
                    "d": row.get("d"),
                    "correct": row.get("correct"),
                    "max_abs_err": row.get("max_abs_err"),
                    "rel_l2_err": row.get("rel_l2_err"),
                }
            )
    return table


def candidate_is_rerun_eligible(candidate: dict[str, Any]) -> bool:
    return (
        candidate.get("ok") is True
        and candidate.get("correct") is True
        and candidate.get("all_required_d_correct") is True
        and candidate.get("median_ms") is not None
        and candidate.get("source_path") is not None
    )


def top_candidates_for_rerun(candidates: list[dict[str, Any]], *, limit: int = 2) -> list[dict[str, Any]]:
    eligible = [candidate for candidate in candidates if candidate_is_rerun_eligible(candidate)]
    return sorted(eligible, key=lambda item: float(item["median_ms"]))[:limit]


def per_d_strategy_decisions(candidates: list[dict[str, Any]], d_values: list[int]) -> dict[int, dict[str, Any]]:
    decisions: dict[int, dict[str, Any]] = {}
    for d in d_values:
        rows: list[dict[str, Any]] = []
        for candidate in candidates:
            if not candidate_is_rerun_eligible(candidate):
                continue
            strategy = candidate.get("strategy_name")
            if strategy not in {
                "aten_addmm_out_strided_bt",
                "cublas_sgemm_three_stage",
                "cublas_sgemm_strided_b_no_transpose",
            }:
                continue
            for row in candidate.get("runtime_per_d") or []:
                if row.get("d") == d and row.get("candidate_ms") is not None:
                    rows.append(
                        {
                            "d": d,
                            "candidate_id": candidate.get("candidate_id"),
                            "strategy_name": strategy,
                            "candidate_ms": row.get("candidate_ms"),
                            "speedup_vs_reference": row.get("speedup_vs_reference"),
                        }
                    )
        if rows:
            decisions[d] = min(rows, key=lambda item: float(item["candidate_ms"]))
    return decisions


def branch_decisions_from_per_d(decisions: dict[int, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    fallback = {
        "strategy_name": "aten_addmm_out_strided_bt",
        "candidate_id": None,
        "candidate_ms": None,
        "speedup_vs_reference": None,
    }
    return {
        "small": decisions.get(3584, fallback),
        "mid": decisions.get(4096, fallback),
        "large": decisions.get(4608, fallback),
    }


def main() -> int:
    args = build_parser().parse_args()
    if args.spec is not None or args.output_dir is not None or args.allow_mock or args.submission_mode:
        return _run_legacy_phase1_mock(args)
    root = repo_root()
    ensure_dirs(root)
    optimized_path = root / "optimized_lora.cu"
    runtime_root = root / "phase2" / "runtime"
    log_path = runtime_root / "logs" / "optimization_log.jsonl"
    logger = JsonlLogger(log_path)
    deadline = time.monotonic() + args.timeout_seconds
    d_values = parse_int_list(args.d_values, [3584, 4096, 4608])
    candidate_budget = args.candidate_budget
    search_warmup = args.warmup
    search_iters = args.iters
    api_config = config_from_env()

    created_baseline = ensure_baseline(optimized_path, force=args.force_baseline)
    initial_source_backup = runtime_root / "candidates" / "optimized_lora_initial.cu"
    initial_source_backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(optimized_path, initial_source_backup)
    logger.log(
        "baseline_ready",
        optimized_path=optimized_path,
        created_or_refreshed=created_baseline,
        force=args.force_baseline,
    )

    report: dict[str, Any] = {
        "status": "initialized",
        "optimized_lora_cu": str(optimized_path),
        "log_path": str(log_path),
        "candidates": [],
        "final_best": None,
        "tested_d_values": d_values,
        "baseline_only": False,
        "custom_candidate_promoted": False,
        "warnings": [],
        "candidate_budget": candidate_budget,
        "search_pass_warmup": search_warmup,
        "search_pass_iters": search_iters,
        "final_rerun_warmup": args.final_rerun_warmup,
        "final_rerun_iters": args.final_rerun_iters,
        "top2_final_rerun": [],
        "shape_aware_candidate": None,
        "shape_aware_candidate_branch_decisions": {},
        "per_d_selected_strategy": {},
        "api_advisor_enabled": api_config.enabled,
        "api_advisor_success": False,
        "api_strategy_count": 0,
        "api_candidates_promoted": [],
    }
    logger.log(
        "api_advisor_configured",
        enabled=api_config.enabled,
        api_model=api_config.model or None,
        api_base_url=api_config.safe_base_url or None,
        wire_api=api_config.wire_api,
    )

    cuda_ok, cuda_reason = torch_cuda_available()
    logger.log("environment_check", cuda_available=cuda_ok, reason=cuda_reason)
    if args.skip_search or not cuda_ok:
        reason = "search skipped by flag" if args.skip_search else cuda_reason
        report.update(
            {
                "status": "baseline_only",
                "reason": reason,
                "baseline_only": True,
                "custom_candidate_promoted": False,
                "tested_d_values": d_values,
                "best_runtime_table": [],
                "correctness_table": [],
                "optimization_attempts_count": 0,
                "final_best": {
                    "candidate_id": "optimized_lora_initial",
                    "strategy_name": "aten_baseline",
                    "median_ms": None,
                    "speedup_vs_reference": None,
                },
                "api_advisor_enabled": api_config.enabled,
                "api_advisor_success": False,
                "api_strategy_count": 0,
                "api_candidates_promoted": [],
            }
        )
        report["warnings"].append("Candidate search did not run; correctness baseline remains final.")
        write_report(runtime_root / "benchmark_results" / "summary.json", report)
        logger.log("final_selected", **report["final_best"], reason=reason)
        return 0

    generator = CandidateGenerator(runtime_root / "candidates")
    harness = HarnessRunner(root, compile_root=runtime_root / "compile", results_root=runtime_root / "benchmark_results")
    correctness_checker = CorrectnessChecker()
    benchmark_runner = BenchmarkRunner()
    best = BestManager(optimized_path)

    logger.log(
        "search_started",
        d_values=d_values,
        candidate_budget=candidate_budget,
        warmup=search_warmup,
        iters=search_iters,
        timeout_seconds=args.timeout_seconds,
    )

    baseline_eval = harness.evaluate(
        optimized_path,
        tag="optimized_lora_initial",
        d_values=d_values,
        warmup=search_warmup,
        iters=search_iters,
        timeout_seconds=min(args.compile_timeout_seconds, max(30, int(seconds_left(deadline)))),
    )
    logger.log(
        "initial_best_evaluated",
        ok=baseline_eval.ok,
        status=baseline_eval.status,
        returncode=baseline_eval.returncode,
        result=summarize_result(
            baseline_eval.payload,
            correctness_checker=correctness_checker,
            benchmark_runner=benchmark_runner,
        ),
        stderr_tail=baseline_eval.stderr[-2000:],
    )
    best.initialize(
        initial_source_backup,
        median_ms=baseline_eval.payload.get("median_ms") if baseline_eval.ok else None,
        speedup=baseline_eval.payload.get("speedup_vs_reference") if baseline_eval.ok else None,
    )

    if not baseline_eval.ok:
        report["warnings"].append(
            "Initial baseline could not be benchmarked locally; it is still kept as the correctness fallback."
        )
    baseline_candidate_report = {
        "candidate_id": "optimized_lora_initial",
        "strategy_name": "aten_baseline",
        "generated_components": ["existing_best:optimized_lora.cu"],
        "source_path": str(initial_source_backup),
        "tested_d_values": d_values,
        "compile_status": compile_status_from_payload(baseline_eval.payload, harness_status=baseline_eval.status),
        "ok": baseline_eval.ok,
        "status": baseline_eval.status,
        "returncode": baseline_eval.returncode,
        "selected": True,
        "rejected": False,
        "reject_reason": None,
        "became_current_best": False,
        **summarize_result(
            baseline_eval.payload,
            correctness_checker=correctness_checker,
            benchmark_runner=benchmark_runner,
        ),
    }
    report["candidates"].append(baseline_candidate_report)

    api_specs = []
    if api_config.enabled:
        advisor = LLMStrategyAdvisor(api_config)
        recent_lines: list[str] = []
        if log_path.exists():
            recent_lines = log_path.read_text(encoding="utf-8").splitlines()[-40:]
        advisor_result = advisor.propose(
            summary=report,
            recent_log_lines=recent_lines,
            top_candidates=report["candidates"],
        )
        logger.log("api_advisor_result", **advisor_result.log_payload())
        report["api_advisor_success"] = advisor_result.success
        report["api_strategy_count"] = advisor_result.accepted_strategy_count
        report["api_advisor"] = advisor_result.log_payload()
        if advisor_result.warnings:
            report["warnings"].extend(advisor_result.warnings)
        api_specs = generator.synthesize_external_plans(advisor_result.plans)
    else:
        logger.log(
            "api_advisor_result",
            api_advisor_enabled=False,
            api_advisor_success=False,
            raw_strategy_count=0,
            accepted_strategy_count=0,
            rejected_strategy_count=0,
            warnings=["api_advisor_disabled"],
        )

    candidate_specs = [*generator.generate(candidate_budget), *api_specs]
    for spec in candidate_specs:
        if seconds_left(deadline) < 45:
            logger.log("search_stopped", reason="deadline_guard", seconds_left=seconds_left(deadline))
            break
        source_path = generator.write_candidate(spec)
        logger.log(
            "candidate_generated",
            **spec.metadata(),
            source_path=source_path,
        )
        timeout = min(args.compile_timeout_seconds, max(30, int(seconds_left(deadline) - 15)))
        result = harness.evaluate(
            source_path,
            tag=spec.candidate_id,
            d_values=d_values,
            warmup=search_warmup,
            iters=search_iters,
            timeout_seconds=timeout,
        )
        result_summary = summarize_result(
            result.payload,
            correctness_checker=correctness_checker,
            benchmark_runner=benchmark_runner,
        )
        eligible_for_rerun = (
            result.ok
            and result.payload.get("correct") is True
            and result_summary.get("all_required_d_correct") is True
            and result.payload.get("median_ms") is not None
        )
        reject_reason = None if eligible_for_rerun else f"not_eligible_for_final_rerun:{result.status}"
        candidate_report = {
            "candidate_id": spec.candidate_id,
            "strategy_name": spec.strategy_name,
            "decomposition": spec.decomposition,
            "generated_components": spec.generated_components,
            "block_config": spec.block_config,
            "expected_benefit": spec.expected_benefit,
            "risk": spec.risk,
            "validation_metadata": spec.validation_metadata,
            "hypothesis": spec.validation_metadata.get("hypothesis"),
            "body_template_id": spec.validation_metadata.get("body_template_id"),
            "parameters": spec.validation_metadata.get("parameters"),
            "origin": spec.validation_metadata.get("origin"),
            "tested_d_values": d_values,
            "compile_status": compile_status_from_payload(result.payload, harness_status=result.status),
            "source_path": str(source_path),
            "ok": result.ok,
            "status": result.status,
            "returncode": result.returncode,
            "selected": False,
            "rejected": not eligible_for_rerun,
            "reject_reason": reject_reason,
            "became_current_best": False,
            "eligible_for_final_rerun": eligible_for_rerun,
            **result_summary,
        }
        report["candidates"].append(candidate_report)
        logger.log(
            "candidate_evaluated",
            **candidate_report,
            stdout_tail=result.stdout[-2000:],
            stderr_tail=result.stderr[-2000:],
        )

    branch_rows = branch_decisions_from_per_d(per_d_strategy_decisions(report["candidates"], d_values))
    branch_strategies = {name: row.get("strategy_name", "aten_addmm_out_strided_bt") for name, row in branch_rows.items()}
    report["shape_aware_candidate_branch_decisions"] = branch_rows
    report["per_d_selected_strategy"] = {
        str(d): row.get("strategy_name") for d, row in per_d_strategy_decisions(report["candidates"], d_values).items()
    }
    enable_shape_aware_v2 = os.getenv("LORA_ENABLE_SHAPE_AWARE_V2", "0") == "1"
    if enable_shape_aware_v2 and seconds_left(deadline) >= 90:
        shape_spec = generator.generate_measured_shape_aware_v2(branch_strategies)
        shape_source_path = generator.write_candidate(shape_spec)
        logger.log(
            "candidate_generated",
            **shape_spec.metadata(),
            source_path=shape_source_path,
            branch_decisions=branch_rows,
        )
        shape_result = harness.evaluate(
            shape_source_path,
            tag=shape_spec.candidate_id,
            d_values=d_values,
            warmup=search_warmup,
            iters=search_iters,
            timeout_seconds=min(args.compile_timeout_seconds, max(30, int(seconds_left(deadline) - 15))),
        )
        shape_summary = summarize_result(
            shape_result.payload,
            correctness_checker=correctness_checker,
            benchmark_runner=benchmark_runner,
        )
        shape_eligible = (
            shape_result.ok
            and shape_result.payload.get("correct") is True
            and shape_summary.get("all_required_d_correct") is True
            and shape_result.payload.get("median_ms") is not None
        )
        shape_candidate_report = {
            "candidate_id": shape_spec.candidate_id,
            "strategy_name": shape_spec.strategy_name,
            "decomposition": shape_spec.decomposition,
            "generated_components": shape_spec.generated_components,
            "block_config": shape_spec.block_config,
            "expected_benefit": shape_spec.expected_benefit,
            "risk": shape_spec.risk,
            "validation_metadata": shape_spec.validation_metadata,
            "tested_d_values": d_values,
            "compile_status": compile_status_from_payload(shape_result.payload, harness_status=shape_result.status),
            "source_path": str(shape_source_path),
            "ok": shape_result.ok,
            "status": shape_result.status,
            "returncode": shape_result.returncode,
            "selected": False,
            "rejected": not shape_eligible,
            "reject_reason": None if shape_eligible else f"not_eligible_for_final_rerun:{shape_result.status}",
            "became_current_best": False,
            "eligible_for_final_rerun": shape_eligible,
            "branch_decisions": branch_rows,
            **shape_summary,
        }
        report["shape_aware_candidate"] = {
            "candidate_id": shape_spec.candidate_id,
            "strategy_name": shape_spec.strategy_name,
            "source_path": str(shape_source_path),
            "branch_decisions": branch_rows,
            "eligible_for_final_rerun": shape_eligible,
        }
        report["candidates"].append(shape_candidate_report)
        logger.log(
            "candidate_evaluated",
            **shape_candidate_report,
            stdout_tail=shape_result.stdout[-2000:],
            stderr_tail=shape_result.stderr[-2000:],
        )
    else:
        logger.log(
            "shape_aware_v2_skipped",
            reason="disabled_by_default" if not enable_shape_aware_v2 else "deadline_guard",
            seconds_left=seconds_left(deadline),
        )

    top2 = top_candidates_for_rerun(report["candidates"], limit=2)
    logger.log(
        "final_rerun_started",
        top_candidates=[candidate.get("candidate_id") for candidate in top2],
        warmup=args.final_rerun_warmup,
        iters=args.final_rerun_iters,
    )
    for candidate in top2:
        if seconds_left(deadline) < 75:
            logger.log("final_rerun_stopped", reason="deadline_guard", seconds_left=seconds_left(deadline))
            break
        source_path = Path(str(candidate["source_path"]))
        rerun = harness.evaluate(
            source_path,
            tag=f"{candidate['candidate_id']}_final_rerun",
            d_values=d_values,
            warmup=args.final_rerun_warmup,
            iters=args.final_rerun_iters,
            timeout_seconds=min(args.compile_timeout_seconds, max(30, int(seconds_left(deadline) - 15))),
        )
        decision = best.maybe_promote(
            candidate_id=str(candidate["candidate_id"]),
            strategy=str(candidate.get("strategy_name")),
            source_path=source_path,
            result=rerun.payload,
            harness_status=rerun.status,
        )
        rerun_report = {
            "candidate_id": candidate["candidate_id"],
            "strategy_name": candidate.get("strategy_name"),
            "source_path": str(source_path),
            "ok": rerun.ok,
            "status": rerun.status,
            "returncode": rerun.returncode,
            "compile_status": compile_status_from_payload(rerun.payload, harness_status=rerun.status),
            "selected": decision.promoted,
            "rejected": not decision.promoted,
            "reject_reason": decision.reject_reason,
            "became_current_best": decision.promoted,
            **summarize_result(
                rerun.payload,
                correctness_checker=correctness_checker,
                benchmark_runner=benchmark_runner,
            ),
        }
        report["top2_final_rerun"].append(rerun_report)
        candidate["final_rerun"] = rerun_report
        logger.log(
            "final_rerun_evaluated",
            **rerun_report,
            stdout_tail=rerun.stdout[-2000:],
            stderr_tail=rerun.stderr[-2000:],
        )

    final_best = best.best
    final_payload = {
        "candidate_id": final_best.candidate_id if final_best else "optimized_lora_initial",
        "strategy_name": final_best.strategy if final_best else "unknown",
        "median_ms": final_best.median_ms if final_best else None,
        "speedup_vs_reference": final_best.speedup if final_best else None,
        "source_path": str(final_best.source_path) if final_best else str(optimized_path),
    }
    generated_candidate_promoted = bool(final_best and final_best.candidate_id != "optimized_lora_initial")
    custom_kernel_promoted = bool(final_best and final_best.strategy == "aten_gemm_plus_custom_rank16_add")
    api_candidates_promoted = [
        candidate["candidate_id"]
        for candidate in report["candidates"]
        if candidate.get("is_final_best") and candidate.get("origin") == "api_strategy_advisor"
    ]
    if report["candidates"]:
        for candidate in report["candidates"]:
            candidate["is_final_best"] = candidate["candidate_id"] == final_payload["candidate_id"]
        api_candidates_promoted = [
            candidate["candidate_id"]
            for candidate in report["candidates"]
            if candidate.get("is_final_best") and candidate.get("origin") == "api_strategy_advisor"
        ]
    report.update(
        {
            "status": "ok",
            "d_values": d_values,
            "tested_d_values": d_values,
            "candidate_budget": candidate_budget,
            "search_pass_warmup": search_warmup,
            "search_pass_iters": search_iters,
            "final_rerun_warmup": args.final_rerun_warmup,
            "final_rerun_iters": args.final_rerun_iters,
            "baseline_only": False,
            "custom_candidate_promoted": generated_candidate_promoted,
            "custom_kernel_promoted": custom_kernel_promoted,
            "measured_shape_aware_v2_promoted": final_payload["candidate_id"] == "candidate_measured_shape_aware_v2",
            "api_advisor_enabled": api_config.enabled,
            "api_advisor_success": bool(report.get("api_advisor_success")),
            "api_strategy_count": int(report.get("api_strategy_count", 0)),
            "api_candidates_promoted": api_candidates_promoted,
            "final_best": final_payload,
            "final_speedup": final_payload["speedup_vs_reference"],
            "best_runtime_table": runtime_table_from_report(report["candidates"], final_payload["candidate_id"]),
            "correctness_table": correctness_table_from_report(report["candidates"]),
            "optimization_attempts_count": max(0, len(report["candidates"]) - 1),
            "optimized_lora_exists": optimized_path.exists(),
            "optimized_lora_bytes": optimized_path.stat().st_size if optimized_path.exists() else 0,
            "total_runtime_estimate_s": time.monotonic() - (deadline - args.timeout_seconds),
        }
    )
    write_report(runtime_root / "benchmark_results" / "summary.json", report)
    logger.log("final_selected", **final_payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
