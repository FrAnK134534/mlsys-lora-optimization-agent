from phase1.utils.env import load_openai_env
from phase1.llm.openai_client import LLMTextResponse, OpenAICompatibleClient
from phase1.utils.env import OpenAIEnvConfig


def test_load_openai_env_prefers_api_key(monkeypatch) -> None:
    monkeypatch.setenv("API_KEY", "primary-key")
    monkeypatch.setenv("OPENAI_API_KEY", "fallback-key")
    monkeypatch.setenv("BASE_MODEL", "submission-model")
    monkeypatch.setenv("BASE_URL", "https://example.invalid/v1")
    monkeypatch.delenv("LLM_MOCK_MODE", raising=False)

    config = load_openai_env()

    assert config.api_key == "primary-key"
    assert config.api_key_source == "API_KEY"
    assert config.model == "submission-model"
    assert config.model_source == "BASE_MODEL"
    assert config.model_configured is True
    assert config.base_url == "https://example.invalid/v1"
    assert config.base_url_source == "BASE_URL"
    assert config.base_url_configured is True
    assert config.mock_mode is False


def test_openai_client_falls_back_from_responses_to_chat_completions(monkeypatch) -> None:
    client = OpenAICompatibleClient(
        OpenAIEnvConfig(
            api_key="test-key",
            api_key_source="API_KEY",
            base_url="https://example.invalid/v1",
            base_url_source="BASE_URL",
            base_url_configured=True,
            model="test-model",
            model_source="BASE_MODEL",
            model_configured=True,
            api_style="responses",
            timeout_seconds=30,
            mock_mode=False,
        )
    )

    def fail_responses(system_prompt, user_prompt, *, temperature):
        raise RuntimeError("OpenAI-compatible API HTTP 404: not found")

    def ok_chat(system_prompt, user_prompt, *, temperature):
        return LLMTextResponse(text="ok", raw={"choices": []}, model="test-model")

    monkeypatch.setattr(client, "_responses_api", fail_responses)
    monkeypatch.setattr(client, "_chat_completions", ok_chat)

    response = client.generate_text("system", "user")

    assert response.text == "ok"
    assert response.raw["api_style_fallback"] == "responses_to_chat_completions"
