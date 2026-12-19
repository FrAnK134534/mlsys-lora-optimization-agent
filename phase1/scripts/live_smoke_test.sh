#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LIVE_SMOKE_ENTRYPOINT="${LIVE_SMOKE_ENTRYPOINT:-run_sh}"
LIVE_SMOKE_TARGET="${LIVE_SMOKE_TARGET:-dram_latency_cycles}"
LIVE_SMOKE_TIMEOUT_SECONDS="${LIVE_SMOKE_TIMEOUT_SECONDS:-300}"
LIVE_SMOKE_COMMAND_TIMEOUT_SECONDS="${LIVE_SMOKE_COMMAND_TIMEOUT_SECONDS:-90}"
LIVE_SMOKE_KEEP_ARTIFACTS="${LIVE_SMOKE_KEEP_ARTIFACTS:-1}"
LIVE_SMOKE_ROOT="${LIVE_SMOKE_ROOT:-$(mktemp -d /tmp/mlsys-live-smoke.XXXXXX)}"

TARGET_DIR="${LIVE_SMOKE_ROOT}/target"
WORKSPACE_DIR="${LIVE_SMOKE_ROOT}/workspace"
ARTIFACT_DIR="${WORKSPACE_DIR}/artifacts"
OUTPUT_PATH="${WORKSPACE_DIR}/output.json"
SPEC_PATH="${TARGET_DIR}/target_spec.json"

cleanup() {
  if [[ "${LIVE_SMOKE_KEEP_ARTIFACTS}" != "1" ]]; then
    rm -rf "${LIVE_SMOKE_ROOT}"
  fi
}
trap cleanup EXIT

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "[live_smoke_test] missing required command: $1" >&2
    exit 2
  fi
}

require_command python3
require_command nvcc
require_command nvidia-smi

if [[ -z "${API_KEY:-}" ]]; then
  echo "[live_smoke_test] API_KEY must be set for a real live benchmark run" >&2
  exit 2
fi

if [[ -z "${BASE_MODEL:-}" || -z "${BASE_URL:-}" ]]; then
  echo "[live_smoke_test] BASE_MODEL and BASE_URL must be set explicitly for course-style live validation" >&2
  exit 2
fi

mkdir -p "${TARGET_DIR}" "${ARTIFACT_DIR}"

cat > "${SPEC_PATH}" <<EOF
{
  "targets": ["${LIVE_SMOKE_TARGET}"]
}
EOF

echo "[live_smoke_test] repo_root=${REPO_ROOT}" >&2
echo "[live_smoke_test] smoke_root=${LIVE_SMOKE_ROOT}" >&2
echo "[live_smoke_test] target=${LIVE_SMOKE_TARGET}" >&2
echo "[live_smoke_test] entrypoint=${LIVE_SMOKE_ENTRYPOINT}" >&2

echo "[live_smoke_test] environment probe:" >&2
nvidia-smi -L >&2
nvcc --version >&2
if command -v ncu >/dev/null 2>&1; then
  ncu --version >&2
else
  echo "[live_smoke_test] ncu not found; benchmark smoke test will continue without profiling validation" >&2
fi

if [[ "${LIVE_SMOKE_ENTRYPOINT}" == "run_sh" ]]; then
  TARGET_SPEC_PATH="${SPEC_PATH}" \
  ARTIFACT_DIR="${ARTIFACT_DIR}" \
  FINAL_OUTPUT_PATH="${OUTPUT_PATH}" \
  TIMEOUT_SECONDS="${LIVE_SMOKE_TIMEOUT_SECONDS}" \
  COMMAND_TIMEOUT_SECONDS="${LIVE_SMOKE_COMMAND_TIMEOUT_SECONDS}" \
  ALLOW_MOCK=0 \
  "${REPO_ROOT}/run.sh"
elif [[ "${LIVE_SMOKE_ENTRYPOINT}" == "main" ]]; then
  python3 "${REPO_ROOT}/main.py" \
    --submission-mode \
    --spec "${SPEC_PATH}" \
    --output-dir "${ARTIFACT_DIR}" \
    --final-report "${OUTPUT_PATH}" \
    --timeout-seconds "${LIVE_SMOKE_TIMEOUT_SECONDS}" \
    --command-timeout-seconds "${LIVE_SMOKE_COMMAND_TIMEOUT_SECONDS}"
else
  echo "[live_smoke_test] unsupported LIVE_SMOKE_ENTRYPOINT=${LIVE_SMOKE_ENTRYPOINT}; use run_sh or main" >&2
  exit 2
fi

python3 - "${OUTPUT_PATH}" "${ARTIFACT_DIR}" "${LIVE_SMOKE_TARGET}" <<'PY'
import json
import sys
from pathlib import Path

output_path = Path(sys.argv[1])
artifact_dir = Path(sys.argv[2])
target_name = sys.argv[3]

if not output_path.exists():
    raise SystemExit("final output.json was not created")

payload = json.loads(output_path.read_text(encoding="utf-8"))
if payload.get("status") != "ok":
    raise SystemExit(f"live smoke test did not finish successfully: {payload.get('message', payload)}")

workspace_root = output_path.parent
output_files = sorted(path.name for path in workspace_root.glob("output.*"))
if output_files != ["output.json"]:
    raise SystemExit(f"workspace must contain exactly one output.* file, found: {output_files}")

environment_summary = payload.get("environment_summary") or payload.get("metadata", {}).get("environment")
if not environment_summary:
    raise SystemExit("final output did not include environment_summary")

targets = payload.get("targets", [])
matching = [target for target in targets if target.get("target") == target_name]
if not matching:
    raise SystemExit(f"target {target_name} was missing from final output")

target = matching[0]
mode = target.get("mode", "")
if "mock" in mode:
    raise SystemExit(f"live smoke test degraded to mock mode: {mode}")

artifacts = target.get("artifacts", {})
generated_sources = artifacts.get("generated_sources", [])
compile_logs = artifacts.get("compile_logs", [])
attempts = artifacts.get("attempts", [])

if not generated_sources:
    raise SystemExit("no generated_sources were recorded")
if not compile_logs:
    raise SystemExit("no compile_logs were recorded")
if not attempts:
    raise SystemExit("no execution attempts were recorded")
if not any(attempt.get("compile_ok") for attempt in attempts):
    raise SystemExit(f"benchmark never compiled successfully: {attempts}")
if not any(attempt.get("run_commands") for attempt in attempts):
    raise SystemExit(f"benchmark never recorded run_commands: {attempts}")
if target_name not in payload.get("results", {}):
    raise SystemExit(f"final results did not contain {target_name}")

summary_path = artifact_dir / "summary.json"
execution_log_path = artifact_dir / "execution_log.jsonl"
if not summary_path.exists() or not execution_log_path.exists():
    raise SystemExit("artifacts are missing summary.json or execution_log.jsonl")

print(json.dumps(
    {
        "status": "ok",
        "target": target_name,
        "mode": mode,
        "output_path": str(output_path),
        "summary_path": str(summary_path),
        "execution_log_path": str(execution_log_path),
        "generated_sources": generated_sources,
        "compile_logs": compile_logs,
    },
    indent=2,
    ensure_ascii=False,
))
PY

echo "[live_smoke_test] live smoke test finished successfully" >&2
echo "[live_smoke_test] output.json=${OUTPUT_PATH}" >&2
echo "[live_smoke_test] artifacts=${ARTIFACT_DIR}" >&2
