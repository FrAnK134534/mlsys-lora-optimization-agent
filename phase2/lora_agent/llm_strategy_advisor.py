"""Optional OpenAI-compatible strategy advisor for Phase 2 LoRA search.

The advisor never accepts complete CUDA source. It only accepts structured
strategy proposals that are converted into local StrategyPlan objects.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from phase2.lora_agent.candidate_generator import BlockConfig, OperatorDecomposition, StrategyPlan


ALLOWED_TEMPLATES = {
    "aten_addmm",
    "aten_addmm_out",
    "aten_addmm_inplace",
    "aten_stream_overlap",
    "custom_lora_add_kernel",
    "shape_aware_dispatch",
}

ALLOWED_PARAMETERS = {
    "contiguous_bt",
    "inplace_addmm",
    "use_stream_overlap",
    "use_mm",
    "block_x",
    "block_y",
    "small_template",
    "mid_template",
    "large_template",
}

SOURCE_MARKERS = (
    "#include",
    "PYBIND11_MODULE",
    "torch::Tensor forward",
    "__global__",
    "optimized_lora.cu",
)


@dataclass(frozen=True)
class AdvisorConfig:
    enabled: bool
    api_key: str
    base_url: str
    model: str
    wire_api: str
    reasoning_effort: str | None
    disable_response_storage: bool

    @property
    def safe_base_url(self) -> str:
        return self.base_url


@dataclass
class RejectedStrategy:
    strategy_name: str | None
    reason: str


@dataclass
class AdvisorResult:
    enabled: bool
    success: bool
    model: str | None = None
    base_url: str | None = None
    wire_api: str | None = None
    raw_strategy_count: int = 0
    accepted_strategy_count: int = 0
    rejected_strategy_count: int = 0
    rejected: list[RejectedStrategy] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    plans: list[StrategyPlan] = field(default_factory=list)

    def log_payload(self) -> dict[str, Any]:
        return {
            "api_advisor_enabled": self.enabled,
            "api_advisor_success": self.success,
            "api_model": self.model,
            "api_base_url": self.base_url,
            "wire_api": self.wire_api,
            "raw_strategy_count": self.raw_strategy_count,
            "accepted_strategy_count": self.accepted_strategy_count,
            "rejected_strategy_count": self.rejected_strategy_count,
            "rejected": [item.__dict__ for item in self.rejected],
            "warnings": self.warnings,
        }


def config_from_env() -> AdvisorConfig:
    model = os.getenv("OPENAI_MODEL") or os.getenv("LLM_MODEL") or ""
    return AdvisorConfig(
        enabled=os.getenv("LORA_USE_API", "0") == "1",
        api_key=os.getenv("OPENAI_API_KEY", ""),
        base_url=os.getenv("OPENAI_BASE_URL", ""),
        model=model,
        wire_api=(os.getenv("OPENAI_WIRE_API") or "responses").strip().lower(),
        reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT") or None,
        disable_response_storage=(os.getenv("OPENAI_DISABLE_RESPONSE_STORAGE", "").lower() == "true"),
    )


def strip_markdown_and_extract_json(text: str) -> str:
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        stripped = fence.group(1).strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        return stripped[start : end + 1]
    return stripped


def parse_strategy_json(text: str) -> dict[str, Any]:
    return json.loads(strip_markdown_and_extract_json(text))


def _contains_source_like_payload(value: Any) -> bool:
    if isinstance(value, str):
        return any(marker in value for marker in SOURCE_MARKERS)
    if isinstance(value, dict):
        return any(_contains_source_like_payload(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_source_like_payload(item) for item in value)
    return False


def _clean_parameters(parameters: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    cleaned: dict[str, Any] = {}
    warnings: list[str] = []
    for key, value in parameters.items():
        if key not in ALLOWED_PARAMETERS:
            warnings.append(f"ignored_unknown_parameter:{key}")
            continue
        if isinstance(value, (bool, int, str)):
            cleaned[key] = value
        else:
            warnings.append(f"ignored_non_scalar_parameter:{key}")
    return cleaned, warnings


def validate_strategy(raw: dict[str, Any], *, index: int) -> tuple[StrategyPlan | None, list[str], str | None]:
    required = {
        "strategy_name",
        "hypothesis",
        "body_template_id",
        "parameters",
        "expected_benefit",
        "risk",
        "expected_shapes",
    }
    missing = sorted(required - set(raw))
    if missing:
        return None, [], f"missing_required_fields:{','.join(missing)}"
    if _contains_source_like_payload(raw):
        return None, [], "source_like_payload_rejected"
    template = str(raw["body_template_id"])
    if template not in ALLOWED_TEMPLATES:
        return None, [], f"template_not_allowed:{template}"
    if not isinstance(raw["parameters"], dict):
        return None, [], "parameters_must_be_object"
    expected_shapes = raw["expected_shapes"]
    if not isinstance(expected_shapes, list) or len(set(expected_shapes)) < 2:
        return None, [], "expected_shapes_must_cover_multiple_public_sizes"
    params, warnings = _clean_parameters(raw["parameters"])
    strategy_name = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw["strategy_name"]))[:64] or f"api_strategy_{index}"
    plan = _strategy_to_plan(
        strategy_name=strategy_name,
        template=template,
        params=params,
        hypothesis=str(raw["hypothesis"]),
        expected_benefit=str(raw["expected_benefit"]),
        risk=str(raw["risk"]),
        index=index,
    )
    return plan, warnings, None


def _strategy_to_plan(
    *,
    strategy_name: str,
    template: str,
    params: dict[str, Any],
    hypothesis: str,
    expected_benefit: str,
    risk: str,
    index: int,
) -> StrategyPlan:
    use_custom = template == "custom_lora_add_kernel"
    use_streams = template == "aten_stream_overlap"
    block_config = None
    if use_custom:
        block_config = BlockConfig(int(params.get("block_x", 16)), int(params.get("block_y", 16)))
    return StrategyPlan(
        candidate_id=f"candidate_api_{index:03d}_{strategy_name}",
        strategy_name=f"api_{strategy_name}",
        decomposition=OperatorDecomposition(
            wx="local generator maps advisor template to a validated W@X implementation",
            btx="local generator maps advisor template to a validated B^T@X implementation",
            low_rank_add="local generator maps advisor template to addmm/addmm_ or rank-16 add",
        ),
        expected_benefit=expected_benefit,
        risk=risk,
        block_config=block_config,
        use_custom_rank16_kernel=use_custom,
        use_cuda_streams=use_streams,
        body_template_id=template,
        parameters=params,
        hypothesis=hypothesis,
        origin="api_strategy_advisor",
    )


def validate_payload(payload: dict[str, Any]) -> AdvisorResult:
    strategies = payload.get("strategies")
    result = AdvisorResult(enabled=True, success=False)
    if not isinstance(strategies, list):
        result.warnings.append("payload_missing_strategies_list")
        return result
    result.raw_strategy_count = len(strategies)
    for index, raw in enumerate(strategies):
        if not isinstance(raw, dict):
            result.rejected.append(RejectedStrategy(None, "strategy_must_be_object"))
            continue
        plan, warnings, reason = validate_strategy(raw, index=index)
        result.warnings.extend(warnings)
        if reason or plan is None:
            result.rejected.append(RejectedStrategy(raw.get("strategy_name"), reason or "unknown_rejection"))
            continue
        result.plans.append(plan)
    result.accepted_strategy_count = len(result.plans)
    result.rejected_strategy_count = len(result.rejected)
    result.success = result.accepted_strategy_count > 0
    return result


def build_prompt(summary: dict[str, Any], recent_log_lines: list[str], top_candidates: list[dict[str, Any]]) -> str:
    context = {
        "summary": summary,
        "recent_log_lines": recent_log_lines[-20:],
        "top_candidates": top_candidates[:5],
    }
    return (
        "You are advising a CUDA optimization agent for Y = W@X + A@(B^T@X), r=16, "
        "d in [3584,4608], float32 tensors. Propose only structured strategy JSON. "
        "Do not output CUDA source, headers, files, or changes to the official forward interface. "
        "Do not propose handwritten W@X GEMM, TF32 changes, hidden input assumptions, extra source files, "
        "or exact-shape-only code. Focus on torch::mm vs torch::matmul, B.T contiguous vs strided, "
        "torch::addmm vs Y.addmm_, operation order, CUDA stream overlap, shape-aware dispatch ranges "
        "d<=3840/d<=4352/otherwise, and custom rank-16 low-rank add only. "
        "Return exactly a JSON object with key strategies, each strategy having strategy_name, hypothesis, "
        "body_template_id, parameters, expected_benefit, risk, expected_shapes. Allowed body_template_id values: "
        f"{sorted(ALLOWED_TEMPLATES)}.\nContext:\n{json.dumps(context, ensure_ascii=True)[:12000]}"
    )


def _endpoint(base_url: str, suffix: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/{suffix}"
    return f"{base}/v1/{suffix}"


def _post_json(url: str, api_key: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


def _extract_text(response: dict[str, Any]) -> str:
    if isinstance(response.get("output_text"), str):
        return response["output_text"]
    if isinstance(response.get("choices"), list) and response["choices"]:
        message = response["choices"][0].get("message", {})
        if isinstance(message.get("content"), str):
            return message["content"]
    chunks: list[str] = []
    for item in response.get("output", []) if isinstance(response.get("output"), list) else []:
        for content in item.get("content", []) if isinstance(item, dict) else []:
            if isinstance(content, dict) and isinstance(content.get("text"), str):
                chunks.append(content["text"])
    return "\n".join(chunks)


class LLMStrategyAdvisor:
    def __init__(self, config: AdvisorConfig | None = None) -> None:
        self.config = config or config_from_env()

    def propose(
        self,
        *,
        summary: dict[str, Any],
        recent_log_lines: list[str],
        top_candidates: list[dict[str, Any]],
    ) -> AdvisorResult:
        cfg = self.config
        result = AdvisorResult(
            enabled=cfg.enabled,
            success=False,
            model=cfg.model or None,
            base_url=cfg.safe_base_url or None,
            wire_api=cfg.wire_api,
        )
        if not cfg.enabled:
            result.warnings.append("api_advisor_disabled")
            return result
        if not cfg.api_key or not cfg.base_url or not cfg.model:
            result.warnings.append("api_advisor_missing_config")
            return result
        prompt = build_prompt(summary, recent_log_lines, top_candidates)
        try:
            text = self._call_with_fallback(prompt)
            parsed = parse_strategy_json(text)
            validated = validate_payload(parsed)
            validated.model = result.model
            validated.base_url = result.base_url
            validated.wire_api = result.wire_api
            return validated
        except Exception as error:  # noqa: BLE001
            result.warnings.append(f"api_advisor_failed:{type(error).__name__}:{error}")
            return result

    def _call_with_fallback(self, prompt: str) -> str:
        cfg = self.config
        errors: list[str] = []
        if cfg.wire_api == "chat_completions":
            return self._call_chat(prompt, errors)
        try:
            return self._call_responses(prompt)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            errors.append("responses_404_fallback_to_chat")
        return self._call_chat(prompt, errors)

    def _call_responses(self, prompt: str) -> str:
        cfg = self.config
        payload: dict[str, Any] = {"model": cfg.model, "input": prompt}
        if cfg.reasoning_effort:
            payload["reasoning"] = {"effort": cfg.reasoning_effort}
        if cfg.disable_response_storage:
            payload["store"] = False
        response = _post_json(_endpoint(cfg.base_url, "responses"), cfg.api_key, payload, timeout=30.0)
        text = _extract_text(response)
        if not text:
            raise ValueError("empty responses output")
        return text

    def _call_chat(self, prompt: str, errors: list[str]) -> str:
        cfg = self.config
        payload: dict[str, Any] = {
            "model": cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        if cfg.disable_response_storage:
            payload["store"] = False
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                response = _post_json(_endpoint(cfg.base_url, "chat/completions"), cfg.api_key, payload, timeout=30.0)
                text = _extract_text(response)
                if not text:
                    raise ValueError("empty chat completion output")
                return text
            except urllib.error.HTTPError as error:
                if 500 <= error.code < 600 and attempt == 0:
                    last_error = error
                    time.sleep(1)
                    continue
                raise
            except (TimeoutError, urllib.error.URLError, ValueError) as error:
                last_error = error
                if attempt == 0:
                    time.sleep(1)
                    continue
                raise
        raise RuntimeError(f"chat completion failed after fallback: {errors}; last_error={last_error}")
