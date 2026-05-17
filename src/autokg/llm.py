from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib import error, request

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
    pass


class RetryableLLMError(LLMProviderError):
    pass


class NonRetryableLLMError(LLMProviderError):
    pass


class JsonTransport(Protocol):
    def post_json(self, url: str, headers: dict[str, str], payload: dict, timeout: float) -> dict:
        raise NotImplementedError


class UrllibJsonTransport:
    def post_json(self, url: str, headers: dict[str, str], payload: dict, timeout: float) -> dict:
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=timeout) as response:
                decoded = json.loads(response.read().decode("utf-8"))
            return _require_json_object(decoded, "LLM provider returned invalid JSON object")
        except error.HTTPError as exc:
            status = exc.code
            message = f"LLM provider HTTP {status}"
            if status == 429 or 500 <= status <= 599:
                raise RetryableLLMError(message) from exc
            raise NonRetryableLLMError(message) from exc
        except error.URLError as exc:
            raise RetryableLLMError("LLM provider connection failed") from exc
        except TimeoutError as exc:
            raise RetryableLLMError("LLM provider request timed out") from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise NonRetryableLLMError("LLM provider returned invalid JSON") from exc


class LLMClient(Protocol):
    model: str

    def complete(self, prompt: str) -> str:
        raise NotImplementedError

    def complete_with_metadata(self, prompt: str) -> LLMResponse:
        raise NotImplementedError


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


@dataclass
class _HTTPClientBase:
    model: str
    timeout_seconds: float
    max_retries: int
    transport: JsonTransport = field(default_factory=UrllibJsonTransport)

    provider: str = "http"

    def complete(self, prompt: str) -> str:
        return self.complete_with_metadata(prompt).text

    def complete_with_metadata(self, prompt: str) -> LLMResponse:
        started = time.perf_counter()
        response = _require_json_object(
            self._post_with_retries(prompt),
            "LLM provider returned invalid JSON object",
        )
        parsed = self._parse_response(response)
        parsed.latency_ms = int((time.perf_counter() - started) * 1000)
        return parsed

    def _post_with_retries(self, prompt: str) -> dict:
        attempts = self.max_retries + 1
        last_error: LLMProviderError | None = None
        for attempt in range(attempts):
            try:
                return self.transport.post_json(
                    self._url(),
                    self._headers(),
                    self._payload(prompt),
                    self.timeout_seconds,
                )
            except RetryableLLMError as exc:
                last_error = exc
                if attempt == attempts - 1:
                    break
                time.sleep(min(2**attempt, 8) * 0.25)
            except NonRetryableLLMError:
                raise
        if last_error is not None:
            raise last_error
        raise LLMProviderError("LLM provider request failed")

    def _url(self) -> str:
        raise NotImplementedError

    def _headers(self) -> dict[str, str]:
        raise NotImplementedError

    def _payload(self, prompt: str) -> dict:
        raise NotImplementedError

    def _parse_response(self, response: dict) -> LLMResponse:
        raise NotImplementedError


def _join_url(base_url: str, suffix: str) -> str:
    return f"{base_url.rstrip('/')}/{suffix.lstrip('/')}"


def _usage_int(data: Any, key: str) -> int | None:
    if not isinstance(data, dict):
        return None
    value = data.get(key)
    return int(value) if isinstance(value, int | float) else None



def _require_json_object(value: Any, error_message: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise NonRetryableLLMError(error_message)
    return value



def _require_non_empty_text(value: Any, error_message: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise NonRetryableLLMError(error_message)
    return value


@dataclass
class AnthropicLLMClient(_HTTPClientBase):
    api_key: str = field(default="", repr=False)
    base_url: str = "https://api.anthropic.com"
    provider: str = "anthropic"

    def _url(self) -> str:
        return _join_url(self.base_url, "/v1/messages")

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}

    def _payload(self, prompt: str) -> dict:
        return {
            "model": self.model,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}],
        }

    def _parse_response(self, response: dict) -> LLMResponse:
        content = response.get("content")
        if not isinstance(content, list):
            raise NonRetryableLLMError("anthropic response did not contain text")

        text_parts = [part.get("text") for part in content if isinstance(part, dict) and isinstance(part.get("text"), str)]
        text = _require_non_empty_text("".join(text_parts), "anthropic response did not contain text")
        usage = response.get("usage") or {}
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            input_tokens=_usage_int(usage, "input_tokens"),
            output_tokens=_usage_int(usage, "output_tokens"),
            metadata={"stop_reason": response.get("stop_reason")},
        )


@dataclass
class OpenAICompatibleLLMClient(_HTTPClientBase):
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    provider: str = "openai-compatible"

    def _url(self) -> str:
        return _join_url(self.base_url, "/chat/completions")

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def _payload(self, prompt: str) -> dict:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }

    def _parse_response(self, response: dict) -> LLMResponse:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise NonRetryableLLMError("openai-compatible response did not contain text")

        first = choices[0]
        message = first.get("message")
        if not isinstance(message, dict):
            raise NonRetryableLLMError("openai-compatible response did not contain text")

        text = _require_non_empty_text(message.get("content"), "openai-compatible response did not contain text")
        usage = response.get("usage") or {}
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            input_tokens=_usage_int(usage, "prompt_tokens"),
            output_tokens=_usage_int(usage, "completion_tokens"),
            metadata={"finish_reason": first.get("finish_reason") if isinstance(first, dict) else None},
        )


@dataclass
class OllamaLLMClient(_HTTPClientBase):
    base_url: str = "http://localhost:11434"
    provider: str = "ollama"

    def _url(self) -> str:
        return _join_url(self.base_url, "/api/generate")

    def _headers(self) -> dict[str, str]:
        return {}

    def _payload(self, prompt: str) -> dict:
        return {"model": self.model, "prompt": prompt, "stream": False}

    def _parse_response(self, response: dict) -> LLMResponse:
        text = _require_non_empty_text(response.get("response"), "ollama response did not contain text")
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            input_tokens=_usage_int(response, "prompt_eval_count"),
            output_tokens=_usage_int(response, "eval_count"),
            metadata={"done_reason": response.get("done_reason")},
        )


def build_llm_client(settings: Settings, transport: JsonTransport | None = None) -> LLMClient:
    transport = transport or UrllibJsonTransport()
    settings.validate_provider_ready(allow_static=settings.llm_provider == "static")
    if settings.llm_provider == "static":
        return StaticLLMClient("[]", model=settings.llm_model)
    if settings.llm_provider == "anthropic":
        return AnthropicLLMClient(
            api_key=settings.llm_api_key or "",
            base_url=settings.llm_base_url or "https://api.anthropic.com",
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            transport=transport,
        )
    if settings.llm_provider == "openai-compatible":
        return OpenAICompatibleLLMClient(
            base_url=settings.llm_base_url or "",
            api_key=settings.llm_api_key or "",
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            transport=transport,
        )
    if settings.llm_provider == "ollama":
        return OllamaLLMClient(
            base_url=settings.llm_base_url or "",
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            transport=transport,
        )
    raise ValueError(f"unsupported LLM provider: {settings.llm_provider}")
