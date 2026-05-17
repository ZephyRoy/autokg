from __future__ import annotations

import pytest

from autokg.config import Settings
from autokg.llm import (
    AnthropicLLMClient,
    LLMProviderError,
    OllamaLLMClient,
    OpenAICompatibleLLMClient,
    StaticLLMClient,
    build_llm_client,
)


class FakeTransport:
    def __init__(self, response: dict | None = None, error: Exception | None = None) -> None:
        self.response = response or {}
        self.error = error
        self.calls: list[dict] = []

    def post_json(self, url: str, headers: dict[str, str], payload: dict, timeout: float) -> dict:
        self.calls.append({"url": url, "headers": headers, "payload": payload, "timeout": timeout})
        if self.error:
            raise self.error
        return self.response


def test_static_client_keeps_complete_compatibility():
    client = StaticLLMClient('[{"source":"butyrate"}]', model="fake")

    response = client.complete_with_metadata("extract this")

    assert client.complete("extract again") == '[{"source":"butyrate"}]'
    assert response.text == '[{"source":"butyrate"}]'
    assert response.provider == "static"
    assert response.model == "fake"
    assert client.prompts == ["extract this", "extract again"]


def test_anthropic_client_parses_messages_response():
    transport = FakeTransport(
        {
            "content": [{"type": "text", "text": "[]"}],
            "usage": {"input_tokens": 11, "output_tokens": 3},
        }
    )
    client = AnthropicLLMClient(
        api_key="secret-api-key",
        model="claude-opus-4-7",
        timeout_seconds=12.5,
        max_retries=0,
        transport=transport,
    )

    response = client.complete_with_metadata("prompt")

    assert response.text == "[]"
    assert response.provider == "anthropic"
    assert response.model == "claude-opus-4-7"
    assert response.input_tokens == 11
    assert response.output_tokens == 3
    assert transport.calls[0]["headers"]["x-api-key"] == "secret-api-key"
    assert transport.calls[0]["payload"]["messages"][0]["content"] == "prompt"


def test_openai_compatible_client_uses_custom_base_url():
    transport = FakeTransport(
        {
            "choices": [{"message": {"content": "[]"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }
    )
    client = OpenAICompatibleLLMClient(
        base_url="https://llm.example/v1",
        api_key="secret-api-key",
        model="custom-model",
        timeout_seconds=10,
        max_retries=0,
        transport=transport,
    )

    response = client.complete_with_metadata("prompt")

    assert response.text == "[]"
    assert response.input_tokens == 5
    assert response.output_tokens == 2
    assert transport.calls[0]["url"] == "https://llm.example/v1/chat/completions"
    assert transport.calls[0]["headers"]["Authorization"] == "Bearer secret-api-key"


def test_ollama_client_does_not_require_authorization_header():
    transport = FakeTransport({"response": "[]", "prompt_eval_count": 7, "eval_count": 4})
    client = OllamaLLMClient(
        base_url="http://localhost:11434",
        model="llama3.1",
        timeout_seconds=10,
        max_retries=0,
        transport=transport,
    )

    response = client.complete_with_metadata("prompt")

    assert response.text == "[]"
    assert response.provider == "ollama"
    assert response.input_tokens == 7
    assert response.output_tokens == 4
    assert "Authorization" not in transport.calls[0]["headers"]


def test_build_llm_client_constructs_selected_provider(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="openai-compatible",
        llm_model="custom-model",
        llm_base_url="https://llm.example/v1",
        llm_api_key="secret-api-key",
    )

    client = build_llm_client(settings, transport=FakeTransport())

    assert isinstance(client, OpenAICompatibleLLMClient)


def test_provider_errors_do_not_include_api_key():
    transport = FakeTransport(error=LLMProviderError("provider rejected request"))
    client = AnthropicLLMClient(
        api_key="secret-api-key",
        model="claude-opus-4-7",
        timeout_seconds=1,
        max_retries=0,
        transport=transport,
    )

    with pytest.raises(LLMProviderError) as exc_info:
        client.complete_with_metadata("prompt")

    assert "secret-api-key" not in str(exc_info.value)
