from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import anthropic
import openai
import ollama

from autokg.config import Settings
from autokg.llm import (
    AnthropicLLMClient,
    LLMProviderError,
    NonRetryableLLMError,
    OllamaLLMClient,
    OpenAICompatibleLLMClient,
    RetryableLLMError,
    StaticLLMClient,
    build_llm_client,
)




def _httpx_response(status: int, url: str = "https://example.test/v1/messages") -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", url))

# ---------------------------------------------------------------------------
# Fake SDK clients
# ---------------------------------------------------------------------------


class _FakeMessages:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeAnthropic:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.messages = _FakeMessages(response=response, error=error)


class _FakeResponses:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeOpenAI:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.responses = _FakeResponses(response=response, error=error)


class FakeOllama:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


def _anthropic_response(text: str = "[]", *, input_tokens: int = 11, output_tokens: int = 3) -> Any:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason="end_turn",
    )


def _openai_response(text: str = "[]", *, input_tokens: int = 5, output_tokens: int = 2) -> Any:
    return SimpleNamespace(
        output_text=text,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
        status="completed",
    )


def _ollama_response(text: str = "[]", *, prompt_eval_count: int = 7, eval_count: int = 4) -> Any:
    return {
        "message": {"role": "assistant", "content": text},
        "prompt_eval_count": prompt_eval_count,
        "eval_count": eval_count,
        "done_reason": "stop",
    }


# ---------------------------------------------------------------------------
# Static
# ---------------------------------------------------------------------------


def test_static_client_keeps_complete_compatibility():
    client = StaticLLMClient('[{"source":"butyrate"}]', model="fake")

    response = client.complete_with_metadata("extract this")

    assert client.complete("extract again") == '[{"source":"butyrate"}]'
    assert response.text == '[{"source":"butyrate"}]'
    assert response.provider == "static"
    assert response.model == "fake"
    assert client.prompts == ["extract this", "extract again"]


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


def test_anthropic_client_uses_messages_create():
    fake = FakeAnthropic(response=_anthropic_response())
    client = AnthropicLLMClient(
        api_key="secret-api-key",
        model="claude-opus-4-7",
        timeout_seconds=12.5,
        max_retries=0,
        client=fake,
    )

    response = client.complete_with_metadata("prompt")

    assert response.text == "[]"
    assert response.provider == "anthropic"
    assert response.model == "claude-opus-4-7"
    assert response.input_tokens == 11
    assert response.output_tokens == 3
    call = fake.messages.calls[0]
    assert call["model"] == "claude-opus-4-7"
    assert call["messages"] == [{"role": "user", "content": "prompt"}]
    assert call["max_tokens"] >= 1


def test_anthropic_client_ignores_missing_usage():
    response = _anthropic_response()
    response.usage = None
    fake = FakeAnthropic(response=response)
    client = AnthropicLLMClient(
        api_key="secret-api-key",
        model="claude-opus-4-7",
        max_retries=0,
        client=fake,
    )

    parsed = client.complete_with_metadata("prompt")
    assert parsed.input_tokens is None
    assert parsed.output_tokens is None


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(content=[], usage=None),
        SimpleNamespace(content=None, usage=None),
        SimpleNamespace(content=[SimpleNamespace(type="text", text="   ")], usage=None),
    ],
)
def test_anthropic_client_rejects_empty_text(response):
    fake = FakeAnthropic(response=response)
    client = AnthropicLLMClient(api_key="secret-api-key", model="claude-opus-4-7", max_retries=0, client=fake)

    with pytest.raises(NonRetryableLLMError) as exc_info:
        client.complete_with_metadata("prompt with secret-api-key")

    assert "secret-api-key" not in str(exc_info.value)
    assert "prompt with secret-api-key" not in str(exc_info.value)


def test_anthropic_client_repr_redacts_api_key():
    client = AnthropicLLMClient(api_key="secret-api-key", model="claude-opus-4-7", client=FakeAnthropic())
    assert "secret-api-key" not in repr(client)


def test_anthropic_client_retries_rate_limit_then_succeeds():
    class _SeqAnthropic:
        def __init__(self) -> None:
            self.messages = SimpleNamespace(calls=[], create=self._create)
            self.attempts = 0

        def _create(self, **kwargs: Any) -> Any:
            self.attempts += 1
            self.messages.calls.append(kwargs)
            if self.attempts == 1:
                raise anthropic.RateLimitError(
                    message="rate limit",
                    response=_httpx_response(429),
                    body=None,
                )
            return _anthropic_response()

    fake = _SeqAnthropic()
    client = AnthropicLLMClient(
        api_key="secret-api-key",
        model="claude-opus-4-7",
        max_retries=1,
        client=fake,
    )

    response = client.complete_with_metadata("prompt")

    assert response.text == "[]"
    assert fake.attempts == 2


def test_anthropic_client_maps_authentication_error_as_non_retryable():
    class _AuthFail:
        def __init__(self) -> None:
            self.messages = SimpleNamespace(create=self._create)

        def _create(self, **_: Any) -> Any:
            raise anthropic.AuthenticationError(
                message="bad key",
                response=_httpx_response(401),
                body=None,
            )

    client = AnthropicLLMClient(
        api_key="secret-api-key",
        model="claude-opus-4-7",
        max_retries=2,
        client=_AuthFail(),
    )

    with pytest.raises(NonRetryableLLMError) as exc_info:
        client.complete_with_metadata("prompt with secret-api-key")

    assert "secret-api-key" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# OpenAI Responses
# ---------------------------------------------------------------------------


def test_openai_client_uses_responses_create():
    fake = FakeOpenAI(response=_openai_response())
    client = OpenAICompatibleLLMClient(
        base_url="https://llm.example/v1",
        api_key="secret-api-key",
        model="custom-model",
        timeout_seconds=10,
        max_retries=0,
        client=fake,
    )

    response = client.complete_with_metadata("prompt")

    assert response.text == "[]"
    assert response.provider == "openai-compatible"
    assert response.input_tokens == 5
    assert response.output_tokens == 2
    call = fake.responses.calls[0]
    assert call["model"] == "custom-model"
    assert call["input"] == "prompt"


def test_openai_client_falls_back_to_output_blocks_when_output_text_missing():
    block = SimpleNamespace(text="[]")
    item = SimpleNamespace(content=[block])
    response = SimpleNamespace(
        output_text=None,
        output=[item],
        usage=SimpleNamespace(input_tokens=4, output_tokens=1),
        status="completed",
    )
    fake = FakeOpenAI(response=response)
    client = OpenAICompatibleLLMClient(
        base_url="https://llm.example/v1",
        api_key="secret-api-key",
        model="custom-model",
        max_retries=0,
        client=fake,
    )

    parsed = client.complete_with_metadata("prompt")

    assert parsed.text == "[]"
    assert parsed.input_tokens == 4
    assert parsed.output_tokens == 1


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(output_text=None, output=None, usage=None),
        SimpleNamespace(output_text="", output=[], usage=None),
        SimpleNamespace(output_text="   ", output=None, usage=None),
    ],
)
def test_openai_client_rejects_empty_text(response):
    fake = FakeOpenAI(response=response)
    client = OpenAICompatibleLLMClient(
        base_url="https://llm.example/v1",
        api_key="secret-api-key",
        model="custom-model",
        max_retries=0,
        client=fake,
    )

    with pytest.raises(NonRetryableLLMError) as exc_info:
        client.complete_with_metadata("prompt with secret-api-key")

    assert "secret-api-key" not in str(exc_info.value)
    assert "prompt with secret-api-key" not in str(exc_info.value)


def test_openai_client_repr_redacts_api_key():
    client = OpenAICompatibleLLMClient(
        base_url="https://llm.example/v1",
        api_key="secret-api-key",
        model="custom-model",
        client=FakeOpenAI(),
    )
    assert "secret-api-key" not in repr(client)


def test_openai_client_maps_rate_limit_as_retryable():
    class _RateLimit:
        def __init__(self) -> None:
            self.responses = SimpleNamespace(create=self._create)
            self.attempts = 0

        def _create(self, **_: Any) -> Any:
            self.attempts += 1
            raise openai.RateLimitError(
                message="slow down",
                response=_httpx_response(429, url="https://llm.example/v1/responses"),
                body=None,
            )

    fake = _RateLimit()
    client = OpenAICompatibleLLMClient(
        base_url="https://llm.example/v1",
        api_key="secret-api-key",
        model="custom-model",
        max_retries=1,
        client=fake,
    )

    with pytest.raises(RetryableLLMError):
        client.complete_with_metadata("prompt with secret-api-key")

    assert fake.attempts == 2


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------


def test_ollama_client_uses_chat_call():
    fake = FakeOllama(response=_ollama_response())
    client = OllamaLLMClient(
        base_url="http://localhost:11434",
        model="llama3.1",
        max_retries=0,
        client=fake,
    )

    response = client.complete_with_metadata("prompt")

    assert response.text == "[]"
    assert response.provider == "ollama"
    assert response.input_tokens == 7
    assert response.output_tokens == 4
    call = fake.calls[0]
    assert call["model"] == "llama3.1"
    assert call["messages"] == [{"role": "user", "content": "prompt"}]


@pytest.mark.parametrize(
    "response",
    [
        {},
        {"message": {"content": ""}},
        {"message": {"content": "   "}},
        {"response": ""},
    ],
)
def test_ollama_client_rejects_empty_text(response):
    fake = FakeOllama(response=response)
    client = OllamaLLMClient(
        base_url="http://localhost:11434",
        model="llama3.1",
        max_retries=0,
        client=fake,
    )

    with pytest.raises(NonRetryableLLMError) as exc_info:
        client.complete_with_metadata("prompt with secret-api-key")

    assert "secret-api-key" not in str(exc_info.value)


def test_ollama_client_maps_response_error():
    response_error_cls = getattr(ollama, "ResponseError", None)
    if response_error_cls is None:
        pytest.skip("ollama.ResponseError not available")

    class _Fail:
        def __init__(self) -> None:
            self.attempts = 0

        def chat(self, **_: Any) -> Any:
            self.attempts += 1
            raise response_error_cls("model not loaded", status_code=503)

    fake = _Fail()
    client = OllamaLLMClient(
        base_url="http://localhost:11434",
        model="llama3.1",
        max_retries=1,
        client=fake,
    )

    with pytest.raises(RetryableLLMError):
        client.complete_with_metadata("prompt")

    assert fake.attempts == 2


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def test_build_llm_client_constructs_openai_with_injected_client(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="openai-compatible",
        llm_model="custom-model",
        llm_base_url="https://llm.example/v1",
        llm_api_key="secret-api-key",
    )

    fake_openai = FakeOpenAI(response=_openai_response())
    client = build_llm_client(settings, openai_client=fake_openai)

    assert isinstance(client, OpenAICompatibleLLMClient)
    assert client.client is fake_openai
    assert client.complete("prompt") == "[]"


def test_build_llm_client_constructs_anthropic_with_injected_client(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="anthropic",
        llm_model="claude-opus-4-7",
        llm_api_key="secret-api-key",
    )

    fake_anthropic = FakeAnthropic(response=_anthropic_response())
    client = build_llm_client(settings, anthropic_client=fake_anthropic)

    assert isinstance(client, AnthropicLLMClient)
    assert client.client is fake_anthropic
    assert client.complete("prompt") == "[]"


def test_build_llm_client_constructs_ollama_with_injected_client(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="ollama",
        llm_model="llama3.1",
        llm_base_url="http://localhost:11434",
    )

    fake_ollama = FakeOllama(response=_ollama_response())
    client = build_llm_client(settings, ollama_client=fake_ollama)

    assert isinstance(client, OllamaLLMClient)
    assert client.client is fake_ollama
    assert client.complete("prompt") == "[]"
