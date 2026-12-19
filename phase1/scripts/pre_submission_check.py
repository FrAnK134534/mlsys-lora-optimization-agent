"""Submission-readiness checks for the course evaluation interface."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from phase1.agents.benchmark_codegen_agent import BenchmarkCodegenAgent
from phase1.llm.openai_client import OpenAICompatibleClient
from main import build_argument_parser, resolve_final_report_path, resolve_output_dir
from phase1.utils.env import OpenAIEnvConfig, load_openai_env


@dataclass(slots=True)
class CheckResult:
    """Single self-check result."""

    name: str
    ok: bool
    detail: str


def run_self_check(repo_root: Path | None = None) -> int:
    """Run submission-readiness checks and print a JSON summary."""

    repo_root = repo_root or Path(__file__).resolve().parents[2]
    results = [
        _check_run_sh(repo_root),
        _check_default_paths(),
        _check_no_static_runtime_mapping(repo_root),
        _check_codegen_agent(repo_root),
        _check_env_compatibility(),
        _check_run_sh_failure_behavior(repo_root),
        _check_strict_mode_failure_is_explicit(repo_root),
        _check_live_smoke_script(repo_root),
        _check_docs_exist(repo_root),
        _check_readme_mentions_submission(repo_root),
        _check_submission_dry_run(repo_root),
    ]
    ok = all(result.ok for result in results)
    payload = {
        "status": "ok" if ok else "error",
        "checks": [asdict(result) for result in results],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if ok else 1


def _check_run_sh(repo_root: Path) -> CheckResult:
    path = repo_root / "run.sh"
    if not path.exists():
        return CheckResult("run.sh_exists", False, "run.sh is missing")
    executable = bool(path.stat().st_mode & stat.S_IXUSR)
    if not executable:
        return CheckResult("run.sh_executable", False, "run.sh exists but is not executable")
    return CheckResult("run.sh_executable", True, str(path))


def _check_default_paths() -> CheckResult:
    parser = build_argument_parser()
    args = parser.parse_args([])
    output_dir = resolve_output_dir(args, submission_mode=True)
    final_report = resolve_final_report_path(args, submission_mode=True)
    if str(args.spec) != "/target/target_spec.json":
        return CheckResult("default_spec_path", False, f"unexpected default spec path: {args.spec}")
    if str(output_dir) != "/workspace/artifacts":
        return CheckResult("default_output_dir", False, f"unexpected default output dir: {output_dir}")
    if final_report is None or str(final_report) != "/workspace/output.json":
        return CheckResult("default_final_report", False, f"unexpected final report path: {final_report}")
    return CheckResult("default_paths", True, "submission defaults are compatible with /target and /workspace")


def _check_no_static_runtime_mapping(repo_root: Path) -> CheckResult:
    strategy_map = json.loads((repo_root / "phase1" / "configs" / "target_strategy_map.json").read_text(encoding="utf-8"))
    exact_targets = strategy_map.get("exact_targets", {})
    bad_targets = [name for name, payload in exact_targets.items() if "benchmark_source" in payload]
    if bad_targets:
        return CheckResult("no_static_runtime_mapping", False, f"targets still map to benchmark_source: {bad_targets}")
    return CheckResult("no_static_runtime_mapping", True, "target_strategy_map.json uses strategy names only")


def _check_codegen_agent(repo_root: Path) -> CheckResult:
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
    agent = BenchmarkCodegenAgent(repo_root / "phase1" / "configs" / "codegen_strategies.json", llm_client=client)
    candidate = agent.generate("dram_latency_cycles", "pointer_chasing_latency", attempt_index=1)
    if not candidate.file_name.endswith(".cu") or "#include <cuda_runtime.h>" not in candidate.source_code:
        return CheckResult("codegen_agent_runtime_source", False, "codegen agent did not emit compile-ready CUDA")
    return CheckResult("codegen_agent_runtime_source", True, candidate.file_name)


def _check_env_compatibility() -> CheckResult:
    original = {
        "API_KEY": os.getenv("API_KEY"),
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
        "BASE_MODEL": os.getenv("BASE_MODEL"),
        "BASE_URL": os.getenv("BASE_URL"),
    }
    try:
        os.environ["API_KEY"] = "primary"
        os.environ["OPENAI_API_KEY"] = "fallback"
        os.environ["BASE_MODEL"] = "submission-model"
        os.environ["BASE_URL"] = "https://example.invalid/v1"
        config = load_openai_env()
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    if config.api_key != "primary":
        return CheckResult("api_key_priority", False, "API_KEY was not preferred over OPENAI_API_KEY")
    if config.model != "submission-model" or config.base_url != "https://example.invalid/v1":
        return CheckResult("base_model_base_url", False, "BASE_MODEL or BASE_URL was not respected")
    if config.api_key_source != "API_KEY":
        return CheckResult("api_key_source", False, f"unexpected API key source: {config.api_key_source}")
    if config.model_source != "BASE_MODEL" or config.base_url_source != "BASE_URL":
        return CheckResult(
            "env_sources",
            False,
            f"unexpected model/base URL sources: model={config.model_source}, base_url={config.base_url_source}",
        )
    return CheckResult("env_compatibility", True, "API_KEY/BASE_MODEL/BASE_URL are wired correctly")


def _check_run_sh_failure_behavior(repo_root: Path) -> CheckResult:
    with tempfile.TemporaryDirectory() as tmp_dir:
        workspace = Path(tmp_dir) / "workspace"
        artifacts = workspace / "artifacts"
        output_path = workspace / "output.json"
        artifacts.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(
            [str(repo_root / "run.sh")],
            check=False,
            capture_output=True,
            text=True,
            cwd=str(repo_root),
            env={
                **os.environ,
                "TARGET_SPEC_PATH": str(workspace / "missing_target_spec.json"),
                "ARTIFACT_DIR": str(artifacts),
                "FINAL_OUTPUT_PATH": str(output_path),
                "ALLOW_MOCK": "0",
            },
        )
        if completed.returncode == 0:
            return CheckResult("run_sh_failure_behavior", False, "run.sh unexpectedly succeeded on a missing spec path")
        if not output_path.exists():
            return CheckResult("run_sh_failure_behavior", False, "run.sh did not emit an output.json on failure")
        output_files = sorted(path.name for path in workspace.glob("output.*"))
        if output_files != ["output.json"]:
            return CheckResult(
                "run_sh_failure_behavior",
                False,
                f"run.sh failure path created unexpected output.* files: {output_files}",
            )
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        if payload.get("status") != "error":
            return CheckResult("run_sh_failure_behavior", False, "run.sh failure output did not report status=error")
        return CheckResult("run_sh_failure_behavior", True, f"non-zero exit preserved with {output_path}")


def _check_strict_mode_failure_is_explicit(repo_root: Path) -> CheckResult:
    with tempfile.TemporaryDirectory() as tmp_dir:
        workspace = Path(tmp_dir) / "workspace"
        artifacts = workspace / "artifacts"
        output_path = workspace / "output.json"
        artifacts.mkdir(parents=True, exist_ok=True)
        env = {**os.environ}
        env.pop("API_KEY", None)
        env.pop("OPENAI_API_KEY", None)
        env.pop("LLM_MOCK_MODE", None)
        completed = subprocess.run(
            [
                "python3",
                str(repo_root / "main.py"),
                "--submission-mode",
                "--spec",
                str(repo_root / "phase1" / "mocks" / "target_spec.mock.json"),
                "--output-dir",
                str(artifacts),
                "--final-report",
                str(output_path),
                "--timeout-seconds",
                "120",
            ],
            check=False,
            capture_output=True,
            text=True,
            cwd=str(repo_root),
            env=env,
        )
        if completed.returncode == 0:
            return CheckResult(
                "strict_mode_failure_is_explicit",
                False,
                "submission mode unexpectedly succeeded without live dependencies",
            )
        if not output_path.exists():
            return CheckResult(
                "strict_mode_failure_is_explicit",
                False,
                "submission mode failed but did not emit output.json",
            )
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        if payload.get("status") != "error":
            return CheckResult(
                "strict_mode_failure_is_explicit",
                False,
                "strict submission mode did not produce an explicit error report",
            )
        message = str(payload.get("message", ""))
        if "API_KEY" not in message and "nvcc" not in message and "ncu" not in message:
            return CheckResult(
                "strict_mode_failure_is_explicit",
                False,
                f"strict failure message was not actionable: {message}",
            )
        return CheckResult(
            "strict_mode_failure_is_explicit",
            True,
            message,
        )


def _check_live_smoke_script(repo_root: Path) -> CheckResult:
    path = repo_root / "phase1" / "scripts" / "live_smoke_test.sh"
    if not path.exists():
        return CheckResult("live_smoke_script", False, "phase1/scripts/live_smoke_test.sh is missing")
    executable = bool(path.stat().st_mode & stat.S_IXUSR)
    if not executable:
        return CheckResult("live_smoke_script", False, "scripts/live_smoke_test.sh exists but is not executable")
    completed = subprocess.run(
        ["bash", "-n", str(path)],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    if completed.returncode != 0:
        return CheckResult("live_smoke_script", False, completed.stderr or completed.stdout)
    return CheckResult("live_smoke_script", True, str(path))


def _check_docs_exist(repo_root: Path) -> CheckResult:
    required_paths = [
        repo_root / "docs" / "live_gpu_validation.md",
        repo_root / "docs" / "troubleshooting.md",
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        return CheckResult("docs_exist", False, f"missing required docs: {missing}")
    return CheckResult("docs_exist", True, ", ".join(str(path) for path in required_paths))


def _check_readme_mentions_submission(repo_root: Path) -> CheckResult:
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    required_phrases = [
        "run.sh",
        "/target/target_spec.json",
        "/workspace/output.json",
        "API_KEY",
        "BASE_MODEL",
        "BASE_URL",
        "docs/live_gpu_validation.md",
        "docs/troubleshooting.md",
    ]
    missing = [phrase for phrase in required_phrases if phrase not in readme]
    if missing:
        return CheckResult("readme_submission_docs", False, f"README is missing submission details: {missing}")
    return CheckResult("readme_submission_docs", True, "README documents submission adapter behavior")


def _check_submission_dry_run(repo_root: Path) -> CheckResult:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        workspace = tmp_root / "workspace"
        artifacts = workspace / "artifacts"
        workspace.mkdir(parents=True, exist_ok=True)
        artifacts.mkdir(parents=True, exist_ok=True)
        final_report = workspace / "output.json"
        completed = subprocess.run(
            [
                "python3",
                str(repo_root / "main.py"),
                "--submission-mode",
                "--allow-mock",
                "--spec",
                str(repo_root / "phase1" / "mocks" / "target_spec.mock.json"),
                "--output-dir",
                str(artifacts),
                "--final-report",
                str(final_report),
                "--timeout-seconds",
                "120",
            ],
            check=False,
            capture_output=True,
            text=True,
            cwd=str(repo_root),
        )
        if completed.returncode != 0:
            return CheckResult("submission_dry_run", False, completed.stderr or completed.stdout)
        if not final_report.exists():
            return CheckResult("submission_dry_run", False, "final report was not written")
        output_files = sorted(path.name for path in workspace.glob("output.*"))
        if output_files != ["output.json"]:
            return CheckResult(
                "submission_dry_run",
                False,
                f"workspace must contain exactly one output.* file, found: {output_files}",
            )
        payload = json.loads(final_report.read_text(encoding="utf-8"))
        if payload.get("status") != "ok":
            return CheckResult("submission_dry_run", False, f"unexpected final report status: {payload.get('status')}")
        environment_summary = payload.get("environment_summary") or payload.get("metadata", {}).get("environment")
        if not environment_summary:
            return CheckResult("submission_dry_run", False, "final report did not include an environment summary")
        for key in ("api_key_configured", "base_model_configured", "base_url_configured", "nvcc_available"):
            if key not in environment_summary:
                return CheckResult("submission_dry_run", False, f"environment summary is missing `{key}`")
        modes = set(payload.get("metadata", {}).get("target_modes", []))
        if not modes:
            return CheckResult("submission_dry_run", False, "final report did not record target modes")
        summary_path = artifacts / "summary.json"
        execution_log_path = artifacts / "execution_log.jsonl"
        if not summary_path.exists() or not execution_log_path.exists():
            return CheckResult("submission_dry_run", False, "submission dry run did not materialize summary/log artifacts")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if "environment_summary" not in summary:
            return CheckResult("submission_dry_run", False, "summary.json did not include environment_summary")
        benchmark_targets = [target for target in summary.get("targets", []) if target.get("route") == "benchmark"]
        if not benchmark_targets:
            return CheckResult("submission_dry_run", False, "dry run did not include any benchmark targets")
        for target in benchmark_targets:
            evidence = target.get("evidence", {})
            if not evidence.get("generated_sources"):
                return CheckResult(
                    "submission_dry_run",
                    False,
                    f"benchmark target {target.get('target')} did not record generated_sources",
                )
            attempts = evidence.get("attempts", [])
            if not attempts:
                return CheckResult(
                    "submission_dry_run",
                    False,
                    f"benchmark target {target.get('target')} did not record execution attempts",
                )
            if any(attempt.get("compile_ok") for attempt in attempts):
                if not any(attempt.get("run_commands") for attempt in attempts):
                    return CheckResult(
                        "submission_dry_run",
                        False,
                        f"benchmark target {target.get('target')} compiled but did not record run_commands",
                    )
            elif "mock_exec" not in (target.get("mode") or ""):
                return CheckResult(
                    "submission_dry_run",
                    False,
                    f"benchmark target {target.get('target')} degraded without an explicit mock_exec mode",
                )
        log_lines = execution_log_path.read_text(encoding="utf-8").splitlines()
        if not any('"event": "generated_benchmark_written"' in line for line in log_lines):
            return CheckResult(
                "submission_dry_run",
                False,
                "execution log did not record generated_benchmark_written",
            )
        if not any('"event": "final_report_written"' in line for line in log_lines):
            return CheckResult(
                "submission_dry_run",
                False,
                "execution log did not record final_report_written",
            )
        return CheckResult(
            "submission_dry_run",
            True,
            f"{final_report} modes={sorted(modes)} output_files={output_files}",
        )


if __name__ == "__main__":
    raise SystemExit(run_self_check())
