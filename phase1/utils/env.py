"""Environment helpers for OpenAI-compatible configuration."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from urllib import request as urllib_request
from urllib.error import URLError

from phase1.models.analysis import EnvironmentReport


@dataclass(slots=True)
class OpenAIEnvConfig:
    """Runtime configuration for an OpenAI-compatible HTTP client."""

    api_key: str | None
    api_key_source: str | None
    base_url: str
    base_url_source: str
    base_url_configured: bool
    model: str
    model_source: str
    model_configured: bool
    api_style: str
    timeout_seconds: int
    mock_mode: bool


def load_openai_env() -> OpenAIEnvConfig:
    """Load OpenAI-compatible settings from environment variables."""

    api_key, api_key_source = _first_env(["API_KEY", "OPENAI_API_KEY"])
    base_url, base_url_source = _first_env(
        ["BASE_URL", "OPENAI_BASE_URL"],
        default="https://api.openai.com/v1",
    )
    model, model_source = _first_env(
        ["BASE_MODEL", "OPENAI_MODEL"],
        default="gpt-5.4",
    )
    api_style = os.getenv("OPENAI_API_STYLE", "responses")
    timeout_seconds = int(os.getenv("OPENAI_TIMEOUT_SECONDS", "120"))
    mock_mode = _env_flag("LLM_MOCK_MODE", default=False)
    return OpenAIEnvConfig(
        api_key=api_key,
        api_key_source=api_key_source,
        base_url=base_url.rstrip("/"),
        base_url_source=base_url_source,
        base_url_configured=base_url_source != "default",
        model=model,
        model_source=model_source,
        model_configured=model_source != "default",
        api_style=api_style,
        timeout_seconds=timeout_seconds,
        mock_mode=mock_mode,
    )


def detect_runtime_environment(
    llm_config: OpenAIEnvConfig,
    *,
    submission_mode: bool,
    strict: bool,
) -> EnvironmentReport:
    """Detect toolchain and GPU availability, plus LLM configuration health."""

    warnings: list[str] = []
    nvcc_available = shutil.which("nvcc") is not None
    ncu_available = shutil.which("ncu") is not None
    nvidia_smi_path = shutil.which("nvidia-smi")
    nvidia_smi_available = nvidia_smi_path is not None
    gpu_visible = False
    if nvidia_smi_available:
        try:
            completed = subprocess.run(
                [nvidia_smi_path, "-L"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            gpu_visible = completed.returncode == 0 and bool(completed.stdout.strip())
        except OSError as error:
            warnings.append(
                f"nvidia-smi exists but could not be executed ({error}); GPU visibility could not be confirmed"
            )
            nvidia_smi_available = False
        except subprocess.SubprocessError:
            warnings.append("nvidia-smi is present but GPU visibility could not be confirmed")
    elif submission_mode:
        warnings.append("nvidia-smi was not found; GPU visibility cannot be confirmed")

    if not nvcc_available:
        warnings.append("nvcc is unavailable; live benchmark compilation may fail")
    if not ncu_available:
        warnings.append("ncu is unavailable; live profiling may fail or degrade")
    if submission_mode and not llm_config.base_url_configured:
        warnings.append("BASE_URL was not explicitly set; using a default or fallback OpenAI-compatible endpoint")
    if submission_mode and not llm_config.model_configured:
        warnings.append("BASE_MODEL was not explicitly set; using a default or fallback model name")

    healthcheck_status = "not_requested"
    should_healthcheck = submission_mode and strict and bool(llm_config.api_key) and not llm_config.mock_mode
    if should_healthcheck:
        healthcheck_status = _ping_llm_endpoint(llm_config)
        if healthcheck_status != "passed":
            warnings.append(f"LLM endpoint healthcheck did not pass: {healthcheck_status}")

    return EnvironmentReport(
        api_key_configured=bool(llm_config.api_key),
        api_key_source=llm_config.api_key_source,
        base_url_configured=llm_config.base_url_configured,
        base_model_configured=llm_config.model_configured,
        llm_base_url=llm_config.base_url,
        llm_base_url_source=llm_config.base_url_source,
        llm_model=llm_config.model,
        llm_model_source=llm_config.model_source,
        llm_api_style=llm_config.api_style,
        llm_mock_mode=llm_config.mock_mode,
        llm_healthcheck_status=healthcheck_status,
        nvcc_available=nvcc_available,
        ncu_available=ncu_available,
        nvidia_smi_available=nvidia_smi_available,
        gpu_visible=gpu_visible,
        warnings=warnings,
    )


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _first_env(names: list[str], default: str | None = None) -> tuple[str | None, str | None]:
    for name in names:
        value = os.getenv(name)
        if value:
            return value, name
    if default is None:
        return None, None
    return default, "default"


def _ping_llm_endpoint(config: OpenAIEnvConfig) -> str:
    url = f"{config.base_url.rstrip('/')}/models"
    req = urllib_request.Request(
        url,
        headers={"Authorization": f"Bearer {config.api_key}"},
    )
    try:
        with urllib_request.urlopen(req, timeout=min(config.timeout_seconds, 10)) as response:
            return "passed" if response.status < 400 else f"http_{response.status}"
    except URLError as error:
        return f"failed:{error.reason}"
