"""OpenAI-compatible HTTP client with mock-mode fallback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib import request as urllib_request
from urllib.error import HTTPError, URLError

from phase1.utils.env import OpenAIEnvConfig


@dataclass(slots=True)
class LLMTextResponse:
    """Normalized text response from an LLM backend."""

    text: str
    raw: dict[str, Any]
    model: str
    mock: bool = False


class OpenAICompatibleClient:
    """Minimal OpenAI-style client that reads credentials from environment config."""

    def __init__(self, config: OpenAIEnvConfig) -> None:
        self.config = config

    @property
    def is_mock(self) -> bool:
        return self.config.mock_mode

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        metadata: dict[str, Any] | None = None,
    ) -> LLMTextResponse:
        if self.config.mock_mode:
            return LLMTextResponse(
                text="",
                raw={"mock_mode": True, "metadata": metadata or {}},
                model=self.config.model,
                mock=True,
            )
        if not self.config.api_key:
            raise RuntimeError("API_KEY or OPENAI_API_KEY must be set unless LLM_MOCK_MODE=1")
        if self.config.api_style == "chat_completions":
            return self._chat_completions(system_prompt, user_prompt, temperature=temperature)
        try:
            return self._responses_api(system_prompt, user_prompt, temperature=temperature)
        except RuntimeError as error:
            if "HTTP 404" not in str(error):
                raise
            fallback = self._chat_completions(system_prompt, user_prompt, temperature=temperature)
            fallback.raw["api_style_fallback"] = "responses_to_chat_completions"
            return fallback

    def _responses_api(self, system_prompt: str, user_prompt: str, *, temperature: float) -> LLMTextResponse:
        payload = {
            "model": self.config.model,
            "temperature": temperature,
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": system_prompt}],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": user_prompt}],
                },
            ],
        }
        raw = self._post_json(f"{self.config.base_url}/responses", payload)
        text = raw.get("output_text")
        if isinstance(text, str) and text.strip():
            return LLMTextResponse(text=text, raw=raw, model=self.config.model)

        output_chunks: list[str] = []
        for item in raw.get("output", []):
            for content in item.get("content", []):
                if content.get("type") in {"output_text", "text"} and content.get("text"):
                    output_chunks.append(content["text"])
        if not output_chunks:
            raise RuntimeError("responses API returned no text output")
        return LLMTextResponse(text="\n".join(output_chunks), raw=raw, model=self.config.model)

    def _chat_completions(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
    ) -> LLMTextResponse:
        payload = {
            "model": self.config.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        raw = self._post_json(f"{self.config.base_url}/chat/completions", payload)
        try:
            text = raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("chat completions API returned an unexpected payload") from error
        return LLMTextResponse(text=text, raw=raw, model=self.config.model)

    def _post_json(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(payload).encode("utf-8")
        req = urllib_request.Request(
            url,
            data=encoded,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib_request.urlopen(req, timeout=self.config.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI-compatible API HTTP {error.code}: {body}") from error
        except URLError as error:
            raise RuntimeError(f"OpenAI-compatible API request failed: {error}") from error
