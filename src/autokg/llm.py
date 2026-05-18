"""LLM client abstractions backed by official provider SDKs.

The original Stage 2 client built raw HTTP requests against `/v1/messages` and
`/chat/completions`. Several OpenAI-compatible deployments now require the
Responses API instead, and the urllib transport could not surface SDK-specific
retry/auth errors. This module wraps each provider with its official SDK:

- Anthropic Messages API
- OpenAI Responses API (works for both api.openai.com and OpenAI-compatible
  base URLs that expose the Responses surface)
- Ollama chat API via the `ollama` package
- A deterministic `StaticLLMClient` for tests and demos

Clients accept an optional injected SDK instance for testability.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import anthropic
import openai
import ollama

from autokg.config import Settings


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class LLMProviderError(RuntimeError):
    """Base class for LLM provider failures surfaced to the workflow."""


class RetryableLLMError(LLMProviderError):
    """Transient failure (rate limit, 5xx, network); safe to retry."""


class NonRetryableLLMError(LLMProviderError):
    """Authoritative failure (auth/config/empty payload); do not retry."""


class LLMClient(Protocol):
    model: str

    def complete(self, prompt: str) -> str:
        raise NotImplementedError

    def complete_with_metadata(self, prompt: str) -> LLMResponse:
        raise NotImplementedError


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _require_non_empty_text(value: Any, error_message: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise NonRetryableLLMError(error_message)
    return value


def _scrub(message: str) -> str:
    # Keep error strings opaque so callers never accidentally log secrets/prompts.
    return message.split("\n", 1)[0].strip() or "LLM provider error"


# ---------------------------------------------------------------------------
# Static client (tests, deterministic demos)
# ---------------------------------------------------------------------------


@dataclass
class StaticLLMClient:
    response: str
    model: str = "static-llm"
    prompts: list[str] = field(default_factory=list)

    def complete(self, prompt: str) -> str:
        return self.complete_with_metadata(prompt).text

    def complete_with_metadata(self, prompt: str) -> LLMResponse:
        self.prompts.append(prompt)
        return LLMResponse(text=self.response, provider="static", model=self.model, latency_ms=0)


# ---------------------------------------------------------------------------
# Shared retry helper
# ---------------------------------------------------------------------------


def _retry(call, *, max_retries: int):
    attempts = max_retries + 1
    last_error: LLMProviderError | None = None
    for attempt in range(attempts):
        try:
            return call()
        except RetryableLLMError as exc:
            last_error = exc
            if attempt == attempts - 1:
                break
            time.sleep(min(2**attempt, 8) * 0.25)
        except NonRetryableLLMError:
            raise
    assert last_error is not None
    raise last_error


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


def _map_anthropic_error(exc: BaseException) -> LLMProviderError:
    if isinstance(exc, anthropic.APITimeoutError | anthropic.APIConnectionError):
        return RetryableLLMError("anthropic transport error")
    if isinstance(exc, anthropic.RateLimitError):
        return RetryableLLMError("anthropic rate limit")
    if isinstance(exc, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
        return NonRetryableLLMError("anthropic auth error")
    if isinstance(exc, anthropic.BadRequestError | anthropic.NotFoundError):
        return NonRetryableLLMError(f"anthropic request rejected: {_scrub(str(exc))}")
    if isinstance(exc, anthropic.APIStatusError):
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and (status == 429 or 500 <= status <= 599):
            return RetryableLLMError(f"anthropic http {status}")
        return NonRetryableLLMError(f"anthropic http {status}")
    if isinstance(exc, anthropic.APIError):
        return NonRetryableLLMError("anthropic api error")
    return NonRetryableLLMError("anthropic unexpected error")


@dataclass
class AnthropicLLMClient:
    api_key: str = field(default="", repr=False)
    model: str = ""
    base_url: str | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 2
    max_tokens: int = 4096
    client: Any | None = None
    provider: str = "anthropic"

    def __post_init__(self) -> None:
        if self.client is None:
            kwargs: dict[str, Any] = {"api_key": self.api_key, "timeout": self.timeout_seconds}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self.client = anthropic.Anthropic(**kwargs)

    def complete(self, prompt: str) -> str:
        return self.complete_with_metadata(prompt).text

    def complete_with_metadata(self, prompt: str) -> LLMResponse:
        started = time.perf_counter()

        def _call() -> Any:
            try:
                return self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
            except LLMProviderError:
                raise
            except Exception as exc:  # SDK exceptions
                raise _map_anthropic_error(exc) from exc

        message = _retry(_call, max_retries=self.max_retries)
        text = _extract_anthropic_text(message)
        usage = getattr(message, "usage", None)
        return LLMResponse(
            text=_require_non_empty_text(text, "anthropic response did not contain text"),
            provider=self.provider,
            model=self.model,
            input_tokens=_coerce_int(getattr(usage, "input_tokens", None)),
            output_tokens=_coerce_int(getattr(usage, "output_tokens", None)),
            latency_ms=int((time.perf_counter() - started) * 1000),
            metadata={"stop_reason": getattr(message, "stop_reason", None)},
        )


def _extract_anthropic_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        block_type = getattr(block, "type", None)
        text = getattr(block, "text", None)
        if block_type == "text" and isinstance(text, str):
            parts.append(text)
    return "".join(parts)


# ---------------------------------------------------------------------------
# OpenAI (Responses API)
# ---------------------------------------------------------------------------


def _map_openai_error(exc: BaseException) -> LLMProviderError:
    if isinstance(exc, openai.APITimeoutError | openai.APIConnectionError):
        return RetryableLLMError("openai transport error")
    if isinstance(exc, openai.RateLimitError):
        return RetryableLLMError("openai rate limit")
    if isinstance(exc, openai.AuthenticationError | openai.PermissionDeniedError):
        return NonRetryableLLMError("openai auth error")
    if isinstance(exc, openai.BadRequestError | openai.NotFoundError):
        return NonRetryableLLMError(f"openai request rejected: {_scrub(str(exc))}")
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and (status == 429 or 500 <= status <= 599):
            return RetryableLLMError(f"openai http {status}")
        return NonRetryableLLMError(f"openai http {status}")
    if isinstance(exc, openai.APIError):
        return NonRetryableLLMError("openai api error")
    return NonRetryableLLMError("openai unexpected error")


@dataclass
class OpenAICompatibleLLMClient:
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    model: str = ""
    timeout_seconds: float = 60.0
    max_retries: int = 2
    client: Any | None = None
    provider: str = "openai-compatible"

    def __post_init__(self) -> None:
        if self.client is None:
            kwargs: dict[str, Any] = {"api_key": self.api_key, "timeout": self.timeout_seconds}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self.client = openai.OpenAI(**kwargs)

    def complete(self, prompt: str) -> str:
        return self.complete_with_metadata(prompt).text

    def complete_with_metadata(self, prompt: str) -> LLMResponse:
        started = time.perf_counter()

        def _call() -> Any:
            try:
                return self.client.responses.create(model=self.model, input=prompt)
            except LLMProviderError:
                raise
            except Exception as exc:
                raise _map_openai_error(exc) from exc

        response = _retry(_call, max_retries=self.max_retries)
        text = _extract_openai_text(response)
        usage = getattr(response, "usage", None)
        return LLMResponse(
            text=_require_non_empty_text(text, "openai response did not contain text"),
            provider=self.provider,
            model=self.model,
            input_tokens=_coerce_int(getattr(usage, "input_tokens", None)),
            output_tokens=_coerce_int(getattr(usage, "output_tokens", None)),
            latency_ms=int((time.perf_counter() - started) * 1000),
            metadata={"status": getattr(response, "status", None)},
        )


def _extract_openai_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text:
        return text
    output = getattr(response, "output", None)
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            content = getattr(item, "content", None)
            if isinstance(content, list):
                for block in content:
                    candidate = getattr(block, "text", None)
                    if isinstance(candidate, str):
                        parts.append(candidate)
        if parts:
            return "".join(parts)
    return ""


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------


def _map_ollama_error(exc: BaseException) -> LLMProviderError:
    response_error = getattr(ollama, "ResponseError", None)
    request_error = getattr(ollama, "RequestError", None)
    if response_error is not None and isinstance(exc, response_error):
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and (status == 429 or 500 <= status <= 599):
            return RetryableLLMError(f"ollama http {status}")
        return NonRetryableLLMError(f"ollama http {status}")
    if request_error is not None and isinstance(exc, request_error):
        return RetryableLLMError("ollama transport error")
    return NonRetryableLLMError("ollama unexpected error")


@dataclass
class OllamaLLMClient:
    base_url: str = "http://localhost:11434"
    model: str = ""
    timeout_seconds: float = 60.0
    max_retries: int = 2
    client: Any | None = None
    provider: str = "ollama"

    def __post_init__(self) -> None:
        if self.client is None:
            kwargs: dict[str, Any] = {"timeout": self.timeout_seconds}
            if self.base_url:
                kwargs["host"] = self.base_url
            self.client = ollama.Client(**kwargs)

    def complete(self, prompt: str) -> str:
        return self.complete_with_metadata(prompt).text

    def complete_with_metadata(self, prompt: str) -> LLMResponse:
        started = time.perf_counter()

        def _call() -> Any:
            try:
                return self.client.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                )
            except LLMProviderError:
                raise
            except Exception as exc:
                raise _map_ollama_error(exc) from exc

        response = _retry(_call, max_retries=self.max_retries)
        text = _extract_ollama_text(response)
        return LLMResponse(
            text=_require_non_empty_text(text, "ollama response did not contain text"),
            provider=self.provider,
            model=self.model,
            input_tokens=_coerce_int(_get(response, "prompt_eval_count")),
            output_tokens=_coerce_int(_get(response, "eval_count")),
            latency_ms=int((time.perf_counter() - started) * 1000),
            metadata={"done_reason": _get(response, "done_reason")},
        )


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _extract_ollama_text(response: Any) -> str:
    message = _get(response, "message")
    content = _get(message, "content") if message is not None else None
    if isinstance(content, str):
        return content
    # Some SDK versions return chat content under "response"
    fallback = _get(response, "response")
    return fallback if isinstance(fallback, str) else ""


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_llm_client(
    settings: Settings,
    *,
    anthropic_client: Any | None = None,
    openai_client: Any | None = None,
    ollama_client: Any | None = None,
) -> LLMClient:
    settings.validate_provider_ready(allow_static=settings.llm_provider == "static")
    if settings.llm_provider == "static":
        return StaticLLMClient("[]", model=settings.llm_model)
    if settings.llm_provider == "anthropic":
        return AnthropicLLMClient(
            api_key=settings.llm_api_key or "",
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            client=anthropic_client,
        )
    if settings.llm_provider == "openai-compatible":
        return OpenAICompatibleLLMClient(
            base_url=settings.llm_base_url or "",
            api_key=settings.llm_api_key or "",
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            client=openai_client,
        )
    if settings.llm_provider == "ollama":
        return OllamaLLMClient(
            base_url=settings.llm_base_url or "",
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            client=ollama_client,
        )
    raise ValueError(f"unsupported LLM provider: {settings.llm_provider}")
