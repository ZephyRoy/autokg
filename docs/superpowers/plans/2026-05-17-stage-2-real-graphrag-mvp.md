# Stage 2 Real GraphRAG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a real-run Stage 2 workflow that uses configurable LLM providers to extract biomedical triples from PubMed abstracts, writes auditable run artifacts, and preserves the deterministic Stage 1 demo path.

**Architecture:** Keep the existing compact Stage 1 shape: Typer CLI → PubMed fetch → LangGraph workflow → DuckDB + Chroma → cited answer. Add provider-neutral LLM adapters, environment-backed runtime validation, extraction metadata, export/artifact writers, and real-run CLI commands without moving the current stage modules into a larger framework.

**Tech Stack:** Python 3.11+, Pydantic v2, stdlib `urllib` HTTP calls for provider adapters, Biopython Entrez, LangGraph, DuckDB, ChromaDB, Typer, Rich, pytest.

---

## Planning notes

- Preserve the existing deterministic command `autokg run --demo-response-json ...`; placeholder PubMed emails are only rejected for `dry-run` and `run-real`.
- Tests must not require network access, real PubMed responses, or real API keys. Use fake HTTP transports, fake PubMed clients, and `StaticLLMClient`.
- API keys are read only from environment variables. Do not add CLI options for secrets.
- Use stdlib HTTP instead of adding provider SDK dependencies in Stage 2. This keeps the MVP easy to test and avoids dependency churn.
- Keep `max_concurrency` in config/CLI and validate it, but execute chunk extraction sequentially for this Stage 2 MVP.
- Every extraction failure creates a `raw_extractions` row with `parse_status="llm_failed"`, `schema_status="not_validated"`, and a non-secret `error_summary`.
- Raw prompts/responses are saved only when `AUTOKG_SAVE_RAW_LLM=true` or `--save-raw-llm` is passed.

## File structure

Modify these files:

- `src/autokg/config.py`: environment-backed Stage 2 settings, provider readiness, PubMed email validation, secret-safe status dictionaries.
- `src/autokg/llm.py`: `LLMResponse`, provider exceptions, fakeable JSON HTTP transport, Anthropic/OpenAI-compatible/Ollama adapters, `build_llm_client()`.
- `src/autokg/models.py`: add real-run extraction metadata fields to `RawExtraction`.
- `src/autokg/storage.py`: migrate `raw_extractions`, store metadata, expose table summary and KG CSV export helpers.
- `src/autokg/extraction.py`: capture provider metadata and convert per-chunk LLM failures into failed `RawExtraction` records.
- `src/autokg/pubmed.py`: add Entrez API-key support, real-run email validation integration, conservative retry/rate-limit hooks.
- `src/autokg/answering.py`: add stable `answer.md` markdown formatting.
- `src/autokg/audit.py`: enrich audit with validation failures, review counts, unresolved nodes, top predicates/categories, token totals, and latency metadata.
- `src/autokg/workflow.py`: add `dry_run`, `max_chunks`, extraction failure continuation, validation status storage, optional raw LLM artifact writing.
- `src/autokg/cli.py`: add `providers`, `dry-run`, and `run-real` while keeping `version` and `run`.
- `README.md`: document Stage 2 commands, environment variables, artifact outputs, and secret handling.

Create these files:

- `src/autokg/artifacts.py`: manifest, PubMed artifacts, answer/audit/extraction-summary writers, raw LLM debug artifact writer.
- `tests/test_llm.py`: provider adapter and client-construction tests.
- `tests/test_artifacts.py`: manifest/export/answer/audit artifact tests.
- Extend existing tests in `tests/test_config.py`, `tests/test_storage.py`, `tests/test_extraction.py`, `tests/test_pubmed.py`, `tests/test_workflow.py`, and `tests/test_cli.py`.

---

## Task 1: Runtime settings and secret-safe readiness

**Files:**
- Modify: `src/autokg/config.py`
- Modify: `tests/test_config.py`

- [ ] **Step 1: Write failing config tests**

Append these tests to `tests/test_config.py`:

```python
import pytest

from autokg.config import Settings, validate_pubmed_email


def test_settings_from_env_reads_stage_2_values_without_leaking_secret(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOKG_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("AUTOKG_LLM_MODEL", "claude-opus-4-7")
    monkeypatch.setenv("AUTOKG_LLM_API_KEY", "secret-api-key")
    monkeypatch.setenv("AUTOKG_PUBMED_EMAIL", "researcher@example.org")
    monkeypatch.setenv("AUTOKG_NCBI_API_KEY", "ncbi-secret")
    monkeypatch.setenv("AUTOKG_SAVE_RAW_LLM", "true")
    monkeypatch.setenv("AUTOKG_MAX_CONCURRENCY", "3")

    settings = Settings.from_env(data_dir=tmp_path)
    status = settings.provider_readiness()

    assert settings.llm_provider == "anthropic"
    assert settings.llm_model == "claude-opus-4-7"
    assert settings.llm_api_key == "secret-api-key"
    assert settings.pubmed_email == "researcher@example.org"
    assert settings.ncbi_api_key == "ncbi-secret"
    assert settings.save_raw_llm is True
    assert settings.max_concurrency == 3
    assert status["api_key_set"] is True
    assert status["ncbi_api_key_set"] is True
    assert "secret-api-key" not in repr(status)
    assert "ncbi-secret" not in repr(status)


def test_anthropic_requires_api_key_and_model(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="anthropic",
        llm_model="claude-opus-4-7",
        llm_api_key=None,
    )

    with pytest.raises(ValueError, match="AUTOKG_LLM_API_KEY"):
        settings.validate_provider_ready()


def test_openai_compatible_requires_base_url_api_key_and_model(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="openai-compatible",
        llm_model="custom-model",
        llm_api_key="secret-api-key",
        llm_base_url=None,
    )

    with pytest.raises(ValueError, match="AUTOKG_LLM_BASE_URL"):
        settings.validate_provider_ready()


def test_ollama_requires_base_url_and_model_without_api_key(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="ollama",
        llm_model="llama3.1",
        llm_base_url="http://localhost:11434",
        llm_api_key=None,
    )

    settings.validate_provider_ready()
    status = settings.provider_readiness()

    assert status["ready"] is True
    assert status["api_key_set"] is False


def test_static_provider_is_not_ready_for_real_runs_by_default(tmp_path):
    settings = Settings(data_dir=tmp_path, llm_provider="static", llm_model="demo-extractor")

    with pytest.raises(ValueError, match="static"):
        settings.validate_provider_ready()


def test_pubmed_email_rejects_placeholder_values():
    for value in [None, "", "you@example.org", "your-email@example.com", "test@example.com"]:
        with pytest.raises(ValueError):
            validate_pubmed_email(value)


def test_pubmed_email_accepts_realistic_contact_email():
    assert validate_pubmed_email("researcher@example.org") == "researcher@example.org"
```

- [ ] **Step 2: Run the config tests to verify failure**

Run:

```bash
pytest tests/test_config.py -q
```

Expected: FAIL because `Settings.from_env`, Stage 2 fields, and `validate_pubmed_email` do not exist.

- [ ] **Step 3: Replace `config.py` with Stage 2 settings**

Replace `src/autokg/config.py` with:

```python
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

LLMProviderName = Literal["anthropic", "openai-compatible", "ollama", "static"]
_PLACEHOLDER_EMAILS = {
    "you@example.org",
    "your-email@example.com",
    "your.email@example.com",
    "test@example.com",
    "example@example.com",
}


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value not in {None, ""} else default


def _blank_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def validate_pubmed_email(value: str | None) -> str:
    email = _blank_to_none(value)
    if email is None:
        raise ValueError("AUTOKG_PUBMED_EMAIL is required for real PubMed runs")
    lowered = email.casefold()
    if lowered in _PLACEHOLDER_EMAILS or "example" in lowered.split("@")[0]:
        raise ValueError("AUTOKG_PUBMED_EMAIL must be a non-placeholder contact email")
    if "@" not in email or email.startswith("@") or email.endswith("@"):
        raise ValueError("AUTOKG_PUBMED_EMAIL must look like an email address")
    return email


class Settings(BaseModel):
    data_dir: Path = Field(default=Path("data/local"))
    prompt_path: Path = Field(default=Path("extraction_prompt.md"))
    pubmed_email: str | None = None
    pubmed_tool: str = "autokg"
    ncbi_api_key: str | None = None
    extraction_model: str = "demo-extractor"
    answer_model: str = "template-answerer"
    max_pubmed_results: int = 20
    llm_provider: LLMProviderName = "static"
    llm_model: str = "demo-extractor"
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2
    save_raw_llm: bool = False
    max_concurrency: int = 1

    @field_validator("max_pubmed_results", "max_concurrency", "llm_max_retries")
    @classmethod
    def _validate_non_negative_ints(cls, value: int) -> int:
        if value < 0:
            raise ValueError("integer settings must be non-negative")
        return value

    @field_validator("llm_timeout_seconds")
    @classmethod
    def _validate_timeout(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("AUTOKG_LLM_TIMEOUT_SECONDS must be positive")
        return value

    @classmethod
    def from_env(cls, **overrides: Any) -> "Settings":
        values: dict[str, Any] = {
            "data_dir": Path(os.getenv("AUTOKG_DATA_DIR", "data/local")),
            "prompt_path": Path(os.getenv("AUTOKG_PROMPT_PATH", "extraction_prompt.md")),
            "pubmed_email": _blank_to_none(os.getenv("AUTOKG_PUBMED_EMAIL")),
            "pubmed_tool": os.getenv("AUTOKG_PUBMED_TOOL", "autokg"),
            "ncbi_api_key": _blank_to_none(os.getenv("AUTOKG_NCBI_API_KEY")),
            "llm_provider": os.getenv("AUTOKG_LLM_PROVIDER", "static"),
            "llm_model": os.getenv("AUTOKG_LLM_MODEL", os.getenv("AUTOKG_EXTRACTION_MODEL", "demo-extractor")),
            "llm_api_key": _blank_to_none(os.getenv("AUTOKG_LLM_API_KEY")),
            "llm_base_url": _blank_to_none(os.getenv("AUTOKG_LLM_BASE_URL")),
            "llm_timeout_seconds": float(os.getenv("AUTOKG_LLM_TIMEOUT_SECONDS", "60")),
            "llm_max_retries": _env_int("AUTOKG_LLM_MAX_RETRIES", 2),
            "save_raw_llm": _env_bool("AUTOKG_SAVE_RAW_LLM", False),
            "max_concurrency": _env_int("AUTOKG_MAX_CONCURRENCY", 1),
        }
        values["extraction_model"] = values["llm_model"]
        values.update(overrides)
        return cls(**values)

    @property
    def duckdb_path(self) -> Path:
        return self.data_dir / "autokg.duckdb"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    def provider_readiness(self) -> dict[str, Any]:
        issues = self._provider_issues(allow_static=False)
        return {
            "provider": self.llm_provider,
            "model": self.llm_model,
            "ready": not issues,
            "issues": issues,
            "api_key_set": bool(self.llm_api_key),
            "base_url_set": bool(self.llm_base_url),
            "pubmed_email_set": bool(self.pubmed_email),
            "ncbi_api_key_set": bool(self.ncbi_api_key),
            "timeout_seconds": self.llm_timeout_seconds,
            "max_retries": self.llm_max_retries,
            "max_concurrency": self.max_concurrency,
        }

    def validate_provider_ready(self, *, allow_static: bool = False) -> None:
        issues = self._provider_issues(allow_static=allow_static)
        if issues:
            raise ValueError("; ".join(issues))

    def validate_pubmed_ready(self) -> None:
        validate_pubmed_email(self.pubmed_email)

    def _provider_issues(self, *, allow_static: bool) -> list[str]:
        issues: list[str] = []
        if not self.llm_model:
            issues.append("AUTOKG_LLM_MODEL is required")
        if self.llm_provider == "anthropic" and not self.llm_api_key:
            issues.append("AUTOKG_LLM_API_KEY is required for anthropic")
        if self.llm_provider == "openai-compatible":
            if not self.llm_base_url:
                issues.append("AUTOKG_LLM_BASE_URL is required for openai-compatible")
            if not self.llm_api_key:
                issues.append("AUTOKG_LLM_API_KEY is required for openai-compatible")
        if self.llm_provider == "ollama" and not self.llm_base_url:
            issues.append("AUTOKG_LLM_BASE_URL is required for ollama")
        if self.llm_provider == "static" and not allow_static:
            issues.append("static provider is only for tests and deterministic demos")
        return issues
```

- [ ] **Step 4: Run config tests**

Run:

```bash
pytest tests/test_config.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit runtime settings**

Run:

```bash
git add src/autokg/config.py tests/test_config.py
git commit -m "feat: add stage 2 runtime settings"
```

Expected: commit succeeds.

---

## Task 2: Provider-neutral LLM adapters

**Files:**
- Modify: `src/autokg/llm.py`
- Create: `tests/test_llm.py`

- [ ] **Step 1: Write failing LLM provider tests**

Create `tests/test_llm.py`:

```python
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
```

- [ ] **Step 2: Run LLM tests to verify failure**

Run:

```bash
pytest tests/test_llm.py -q
```

Expected: FAIL because provider classes and response metadata are missing.

- [ ] **Step 3: Replace `llm.py` with metadata and provider clients**

Replace `src/autokg/llm.py` with:

```python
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
                return json.loads(response.read().decode("utf-8"))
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
        response = self._post_with_retries(prompt)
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


def _usage_int(data: dict, key: str) -> int | None:
    value = data.get(key)
    return int(value) if isinstance(value, int | float) else None


@dataclass
class AnthropicLLMClient(_HTTPClientBase):
    api_key: str = ""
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
        content = response.get("content") or []
        text_parts = [part.get("text", "") for part in content if isinstance(part, dict)]
        usage = response.get("usage") or {}
        return LLMResponse(
            text="".join(text_parts),
            provider=self.provider,
            model=self.model,
            input_tokens=_usage_int(usage, "input_tokens"),
            output_tokens=_usage_int(usage, "output_tokens"),
            metadata={"stop_reason": response.get("stop_reason")},
        )


@dataclass
class OpenAICompatibleLLMClient(_HTTPClientBase):
    base_url: str = ""
    api_key: str = ""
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
        choices = response.get("choices") or []
        first = choices[0] if choices else {}
        message = first.get("message") if isinstance(first, dict) else {}
        usage = response.get("usage") or {}
        return LLMResponse(
            text=str((message or {}).get("content", "")),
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
        return LLMResponse(
            text=str(response.get("response", "")),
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
```

- [ ] **Step 4: Run LLM and extraction regression tests**

Run:

```bash
pytest tests/test_llm.py tests/test_extraction.py -q
```

Expected: PASS; `StaticLLMClient.complete()` still returns a string for existing extraction code.

- [ ] **Step 5: Commit LLM providers**

Run:

```bash
git add src/autokg/llm.py tests/test_llm.py
git commit -m "feat: add real LLM provider adapters"
```

Expected: commit succeeds.

---

## Task 3: Real-run extraction metadata in models and storage

**Files:**
- Modify: `src/autokg/models.py`
- Modify: `src/autokg/storage.py`
- Modify: `tests/test_models.py`
- Modify: `tests/test_storage.py`

- [ ] **Step 1: Write failing metadata and export tests**

Append to `tests/test_models.py`:

```python
from autokg.models import RawExtraction


def test_raw_extraction_accepts_provider_metadata():
    raw = RawExtraction(
        raw_extraction_id="raw_1",
        evidence_id="ev_1",
        pmid="123",
        model="claude-opus-4-7",
        prompt_version="local-file",
        raw_json="[]",
        parse_status="not_parsed",
        schema_status="not_validated",
        provider="anthropic",
        input_tokens=100,
        output_tokens=20,
        latency_ms=1234,
        error_summary=None,
    )

    assert raw.provider == "anthropic"
    assert raw.input_tokens == 100
    assert raw.output_tokens == 20
    assert raw.latency_ms == 1234
```

Append to `tests/test_storage.py`:

```python
from autokg.models import RawExtraction


def test_repository_stores_real_extraction_metadata(tmp_path):
    repo = DuckDBRepository(tmp_path / "test.duckdb")
    repo.initialize()
    raw = RawExtraction(
        raw_extraction_id="raw_1",
        evidence_id="ev_1",
        pmid="123",
        model="claude-opus-4-7",
        prompt_version="local-file",
        raw_json="[]",
        parse_status="parsed",
        schema_status="valid",
        provider="anthropic",
        input_tokens=11,
        output_tokens=3,
        latency_ms=250,
    )

    repo.insert_raw_extractions([raw])
    rows = repo.raw_extraction_rows()

    assert rows[0]["provider"] == "anthropic"
    assert rows[0]["input_tokens"] == 11
    assert rows[0]["output_tokens"] == 3
    assert rows[0]["latency_ms"] == 250


def test_repository_exports_kg_csv_files(tmp_path):
    repo = DuckDBRepository(tmp_path / "test.duckdb")
    repo.initialize()
    output_dir = tmp_path / "kg_exports"

    paths = repo.export_kg_csv(output_dir)

    assert sorted(path.name for path in paths) == ["edge_provenance.csv", "kg_edges.csv", "kg_nodes.csv"]
    assert all(path.exists() for path in paths)
    assert "node_id" in (output_dir / "kg_nodes.csv").read_text(encoding="utf-8")
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_models.py tests/test_storage.py -q
```

Expected: FAIL because metadata fields and export helpers do not exist.

- [ ] **Step 3: Add metadata fields to `RawExtraction`**

In `src/autokg/models.py`, replace the `RawExtraction` class with:

```python
class RawExtraction(BaseModel):
    raw_extraction_id: str
    evidence_id: str
    pmid: str
    model: str
    prompt_version: str
    raw_json: str
    parse_status: str
    schema_status: str
    provider: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None
    error_summary: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
```

- [ ] **Step 4: Update DuckDB schema, insertion, and export helpers**

In `src/autokg/storage.py`, update the `raw_extractions` schema in `initialize()` to include the new columns:

```python
                CREATE TABLE IF NOT EXISTS raw_extractions (
                    raw_extraction_id TEXT PRIMARY KEY,
                    evidence_id TEXT,
                    pmid TEXT,
                    model TEXT,
                    prompt_version TEXT,
                    raw_json TEXT,
                    parse_status TEXT,
                    schema_status TEXT,
                    provider TEXT,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    latency_ms INTEGER,
                    error_summary TEXT,
                    created_at TIMESTAMP
                )
```

Immediately after that `CREATE TABLE` statement, add this migration loop so old local databases also work:

```python
            for column_name, ddl in {
                "provider": "TEXT",
                "input_tokens": "INTEGER",
                "output_tokens": "INTEGER",
                "latency_ms": "INTEGER",
                "error_summary": "TEXT",
            }.items():
                con.execute(f"ALTER TABLE raw_extractions ADD COLUMN IF NOT EXISTS {column_name} {ddl}")
```

Replace `insert_raw_extractions()` with:

```python
    def insert_raw_extractions(self, extractions: Iterable[RawExtraction]) -> None:
        rows = [
            (
                e.raw_extraction_id,
                e.evidence_id,
                e.pmid,
                e.model,
                e.prompt_version,
                e.raw_json,
                e.parse_status,
                e.schema_status,
                e.provider,
                e.input_tokens,
                e.output_tokens,
                e.latency_ms,
                e.error_summary,
                e.created_at,
            )
            for e in extractions
        ]
        with self.connect() as con:
            con.executemany(
                """
                INSERT OR REPLACE INTO raw_extractions
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
```

Add these methods to `DuckDBRepository`:

```python
    def raw_extraction_rows(self) -> list[dict]:
        with self.connect() as con:
            columns = [column[0] for column in con.execute("DESCRIBE raw_extractions").fetchall()]
            rows = con.execute("SELECT * FROM raw_extractions ORDER BY raw_extraction_id").fetchall()
        return [dict(zip(columns, row, strict=False)) for row in rows]

    def count_by_value(self, table: str, column: str) -> dict[str, int]:
        allowed = {
            "raw_extractions": {"parse_status", "schema_status", "provider", "model"},
            "kg_edges": {"review_status", "predicate_label"},
            "kg_nodes": {"category", "normalization_status"},
        }
        if table not in allowed or column not in allowed[table]:
            raise ValueError(f"unsupported count: {table}.{column}")
        with self.connect() as con:
            rows = con.execute(
                f"SELECT {column}, COUNT(*) FROM {table} GROUP BY {column} ORDER BY COUNT(*) DESC, {column}"
            ).fetchall()
        return {str(value): int(count) for value, count in rows if value is not None}

    def raw_extraction_summary(self) -> dict[str, int | dict[str, int]]:
        rows = self.raw_extraction_rows()
        return {
            "raw_extractions": len(rows),
            "parse_status_counts": self.count_by_value("raw_extractions", "parse_status"),
            "schema_status_counts": self.count_by_value("raw_extractions", "schema_status"),
            "input_tokens": sum(int(row["input_tokens"] or 0) for row in rows),
            "output_tokens": sum(int(row["output_tokens"] or 0) for row in rows),
            "latency_ms": sum(int(row["latency_ms"] or 0) for row in rows),
            "failed_extractions": sum(1 for row in rows if row.get("error_summary")),
        }

    def export_kg_csv(self, output_dir: Path) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        table_to_file = {
            "kg_nodes": output_dir / "kg_nodes.csv",
            "kg_edges": output_dir / "kg_edges.csv",
            "edge_provenance": output_dir / "edge_provenance.csv",
        }
        with self.connect() as con:
            for table, path in table_to_file.items():
                escaped = str(path).replace("'", "''")
                con.execute(f"COPY (SELECT * FROM {table}) TO '{escaped}' (HEADER, DELIMITER ',')")
        return list(table_to_file.values())
```

- [ ] **Step 5: Run model and storage tests**

Run:

```bash
pytest tests/test_models.py tests/test_storage.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit model and storage metadata**

Run:

```bash
git add src/autokg/models.py src/autokg/storage.py tests/test_models.py tests/test_storage.py
git commit -m "feat: store real extraction metadata"
```

Expected: commit succeeds.

---

## Task 4: Extraction runner metadata and chunk failure capture

**Files:**
- Modify: `src/autokg/extraction.py`
- Modify: `tests/test_extraction.py`

- [ ] **Step 1: Write failing extraction metadata tests**

Append to `tests/test_extraction.py`:

```python
from autokg.llm import LLMProviderError, LLMResponse


class MetadataLLMClient:
    model = "metadata-model"

    def complete(self, prompt: str) -> str:
        return self.complete_with_metadata(prompt).text

    def complete_with_metadata(self, prompt: str) -> LLMResponse:
        return LLMResponse(
            text="[]",
            provider="anthropic",
            model=self.model,
            input_tokens=9,
            output_tokens=2,
            latency_ms=333,
        )


class FailingLLMClient:
    model = "failing-model"

    def complete(self, prompt: str) -> str:
        raise LLMProviderError("provider unavailable")

    def complete_with_metadata(self, prompt: str) -> LLMResponse:
        raise LLMProviderError("provider unavailable")


def test_extraction_runner_records_provider_metadata():
    paper = Paper(pmid="123", title="Title", abstract="Butyrate increased.", source_query="query")
    chunk = build_evidence_chunks(paper)[0]
    runner = ExtractionRunner(Path("extraction_prompt.md"), MetadataLLMClient(), prompt_version="test")

    call = runner.extract_call(chunk)

    assert call.raw_extraction.raw_json == "[]"
    assert call.raw_extraction.provider == "anthropic"
    assert call.raw_extraction.input_tokens == 9
    assert call.raw_extraction.output_tokens == 2
    assert call.raw_extraction.latency_ms == 333
    assert "Butyrate increased." in call.prompt


def test_extraction_runner_converts_failure_to_raw_extraction():
    paper = Paper(pmid="123", title="Title", abstract="Butyrate increased.", source_query="query")
    chunk = build_evidence_chunks(paper)[0]
    runner = ExtractionRunner(Path("extraction_prompt.md"), FailingLLMClient(), prompt_version="test")

    call = runner.extract_safe(chunk)

    assert call.raw_extraction.raw_json == ""
    assert call.raw_extraction.parse_status == "llm_failed"
    assert call.raw_extraction.schema_status == "not_validated"
    assert call.raw_extraction.error_summary == "provider unavailable"
    assert call.response is None
```

- [ ] **Step 2: Run extraction tests to verify failure**

Run:

```bash
pytest tests/test_extraction.py -q
```

Expected: FAIL because `extract_call()` and `extract_safe()` do not exist.

- [ ] **Step 3: Update extraction runner**

In `src/autokg/extraction.py`, add imports:

```python
from dataclasses import dataclass

from autokg.llm import LLMResponse
```

Add this dataclass after `_raw_extraction_id()`:

```python
@dataclass
class ExtractionCall:
    raw_extraction: RawExtraction
    prompt: str
    response: LLMResponse | None = None
```

Replace the `ExtractionRunner` class with:

```python
class ExtractionRunner:
    def __init__(self, prompt_path: Path, llm: LLMClient, prompt_version: str) -> None:
        self.prompt_path = prompt_path
        self.llm = llm
        self.prompt_version = prompt_version
        self.prompt_template = load_prompt_template(prompt_path)

    def build_prompt(self, chunk: EvidenceChunk) -> str:
        return self.prompt_template.replace("{TEXT}", chunk.text)

    def extract(self, chunk: EvidenceChunk) -> RawExtraction:
        return self.extract_call(chunk).raw_extraction

    def extract_call(self, chunk: EvidenceChunk) -> ExtractionCall:
        prompt = self.build_prompt(chunk)
        if hasattr(self.llm, "complete_with_metadata"):
            response = self.llm.complete_with_metadata(prompt)
        else:
            response = LLMResponse(text=self.llm.complete(prompt), provider="unknown", model=self.llm.model)
        raw = RawExtraction(
            raw_extraction_id=_raw_extraction_id(chunk.evidence_id, response.model, self.prompt_version),
            evidence_id=chunk.evidence_id,
            pmid=chunk.pmid,
            model=response.model,
            prompt_version=self.prompt_version,
            raw_json=response.text,
            parse_status="not_parsed",
            schema_status="not_validated",
            provider=response.provider,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=response.latency_ms,
        )
        return ExtractionCall(raw_extraction=raw, prompt=prompt, response=response)

    def extract_safe(self, chunk: EvidenceChunk) -> ExtractionCall:
        prompt = self.build_prompt(chunk)
        try:
            return self.extract_call(chunk)
        except Exception as exc:
            return ExtractionCall(
                raw_extraction=RawExtraction(
                    raw_extraction_id=_raw_extraction_id(chunk.evidence_id, self.llm.model, self.prompt_version),
                    evidence_id=chunk.evidence_id,
                    pmid=chunk.pmid,
                    model=self.llm.model,
                    prompt_version=self.prompt_version,
                    raw_json="",
                    parse_status="llm_failed",
                    schema_status="not_validated",
                    provider=None,
                    error_summary=str(exc)[:500],
                ),
                prompt=prompt,
                response=None,
            )
```

- [ ] **Step 4: Run extraction and LLM regression tests**

Run:

```bash
pytest tests/test_extraction.py tests/test_llm.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit extraction metadata handling**

Run:

```bash
git add src/autokg/extraction.py tests/test_extraction.py
git commit -m "feat: capture extraction provider metadata"
```

Expected: commit succeeds.

---

## Task 5: PubMed API key, validation, and retry controls

**Files:**
- Modify: `src/autokg/pubmed.py`
- Modify: `tests/test_pubmed.py`

- [ ] **Step 1: Write failing PubMed runtime tests**

Append to `tests/test_pubmed.py`:

```python
from autokg.pubmed import PubMedClient, validate_pubmed_email


def test_pubmed_client_sets_entrez_api_key(monkeypatch):
    from autokg import pubmed

    monkeypatch.setattr(pubmed.Entrez, "api_key", None, raising=False)

    PubMedClient(email="researcher@example.org", tool="autokg", api_key="ncbi-secret", sleep_seconds=0)

    assert pubmed.Entrez.email == "researcher@example.org"
    assert pubmed.Entrez.tool == "autokg"
    assert pubmed.Entrez.api_key == "ncbi-secret"


def test_pubmed_module_exports_email_validator():
    assert validate_pubmed_email("researcher@example.org") == "researcher@example.org"
```

- [ ] **Step 2: Run PubMed tests to verify failure**

Run:

```bash
pytest tests/test_pubmed.py -q
```

Expected: FAIL because `api_key`, `sleep_seconds`, and re-exported validator are missing.

- [ ] **Step 3: Update PubMed client**

In `src/autokg/pubmed.py`, add imports:

```python
import time
from collections.abc import Callable

from autokg.config import validate_pubmed_email
```

Replace the `PubMedClient` class with:

```python
class PubMedClient:
    def __init__(
        self,
        email: str | None,
        tool: str = "autokg",
        api_key: str | None = None,
        sleep_seconds: float | None = None,
        max_retries: int = 2,
    ) -> None:
        Entrez.email = email
        Entrez.tool = tool
        Entrez.api_key = api_key
        self.api_key = api_key
        self.sleep_seconds = sleep_seconds if sleep_seconds is not None else (0.11 if api_key else 0.34)
        self.max_retries = max_retries

    def _entrez_call(self, call: Callable[..., Any], **kwargs: Any) -> Any:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if self.sleep_seconds > 0:
                    time.sleep(self.sleep_seconds)
                return call(**kwargs)
            except Exception as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                time.sleep(min(2**attempt, 8) * 0.25)
        if last_error is not None:
            raise last_error
        raise RuntimeError("Entrez call failed")

    def search(self, query: str, max_results: int) -> list[str]:
        with self._entrez_call(
            Entrez.esearch,
            db="pubmed",
            term=query,
            retmax=max_results,
            sort="relevance",
        ) as handle:
            record = Entrez.read(handle)
        return [str(pmid) for pmid in record.get("IdList", [])]

    def fetch(self, pmids: Iterable[str], source_query: str) -> list[Paper]:
        pmid_list = list(pmids)
        if not pmid_list:
            return []
        with self._entrez_call(
            Entrez.efetch,
            db="pubmed",
            id=",".join(pmid_list),
            retmode="xml",
        ) as handle:
            record = Entrez.read(handle)
        return [article_to_paper(article, source_query) for article in record.get("PubmedArticle", [])]
```

This keeps current parser behavior while allowing real-run CLI code to call `settings.validate_pubmed_ready()` before creating the client.

- [ ] **Step 4: Run PubMed and config tests**

Run:

```bash
pytest tests/test_pubmed.py tests/test_config.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit PubMed runtime controls**

Run:

```bash
git add src/autokg/pubmed.py tests/test_pubmed.py
git commit -m "feat: add PubMed real-run controls"
```

Expected: commit succeeds.

---

## Task 6: Stable answer markdown and enriched audit report

**Files:**
- Modify: `src/autokg/answering.py`
- Modify: `src/autokg/audit.py`
- Modify: `tests/test_retrieval_answering.py`
- Modify: `tests/test_audit.py`

- [ ] **Step 1: Write failing answer and audit tests**

Append to `tests/test_retrieval_answering.py`:

```python
from autokg.answering import format_answer_markdown


def test_format_answer_markdown_uses_stage_2_sections():
    answerer = TemplateAnswerer()
    answer = answerer.answer(
        question="What is associated with diabetes?",
        hits=[
            RetrievalHit(
                evidence_id="ev_1",
                pmid="123",
                text="Butyrate is associated with insulin sensitivity.",
                score=0.8,
                metadata={
                    "review_status": "needs_review",
                    "kg_predicates": ["is associated with"],
                },
            )
        ],
    )

    markdown = format_answer_markdown(answer)

    assert markdown.startswith("# Answer")
    assert "## Direct answer" in markdown
    assert "## Key extracted relationships" in markdown
    assert "| PMID | Review status | Snippet |" in markdown
    assert "needs_review" in markdown
```

Append to `tests/test_audit.py`:

```python
from autokg.models import RawExtraction


def test_build_audit_report_includes_extraction_metadata(tmp_path):
    repo = DuckDBRepository(tmp_path / "audit.duckdb")
    repo.initialize()
    repo.insert_raw_extractions(
        [
            RawExtraction(
                raw_extraction_id="raw_1",
                evidence_id="ev_1",
                pmid="123",
                model="claude-opus-4-7",
                prompt_version="local-file",
                raw_json="[]",
                parse_status="parsed",
                schema_status="valid",
                provider="anthropic",
                input_tokens=11,
                output_tokens=3,
                latency_ms=250,
            ),
            RawExtraction(
                raw_extraction_id="raw_2",
                evidence_id="ev_2",
                pmid="124",
                model="claude-opus-4-7",
                prompt_version="local-file",
                raw_json="",
                parse_status="llm_failed",
                schema_status="not_validated",
                provider="anthropic",
                error_summary="provider unavailable",
            ),
        ]
    )

    report = build_audit_report(repo)

    assert report["parse_status_counts"] == {"llm_failed": 1, "parsed": 1}
    assert report["schema_status_counts"] == {"not_validated": 1, "valid": 1}
    assert report["token_usage"] == {"input_tokens": 11, "output_tokens": 3}
    assert report["failed_extractions"] == 1
```

- [ ] **Step 2: Run answer and audit tests to verify failure**

Run:

```bash
pytest tests/test_retrieval_answering.py tests/test_audit.py -q
```

Expected: FAIL because markdown formatting and enriched audit keys are missing.

- [ ] **Step 3: Add answer markdown formatter**

In `src/autokg/answering.py`, add this function after `TemplateAnswerer`:

```python
def _escape_table_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def format_answer_markdown(answer: Answer) -> str:
    relationship_lines: list[str] = []
    evidence_rows = ["| PMID | Review status | Snippet |", "| --- | --- | --- |"]
    for hit in answer.evidence:
        status = str(hit.metadata.get("review_status", "not_classified"))
        predicates = hit.metadata.get("kg_predicates") or []
        for predicate in predicates:
            relationship_lines.append(f"- PMID {hit.pmid}: `{predicate}` ({status})")
        evidence_rows.append(
            "| "
            + " | ".join(
                [
                    _escape_table_cell(hit.pmid),
                    _escape_table_cell(status),
                    _escape_table_cell(hit.text),
                ]
            )
            + " |"
        )
    if not relationship_lines:
        relationship_lines.append("- No extracted KG relationships were attached to the retrieved snippets.")
    review_notes = answer.review_notes or ["No additional review notes."]
    return "\n".join(
        [
            "# Answer",
            "",
            "## Direct answer",
            answer.direct_answer,
            "",
            "## Key extracted relationships",
            *relationship_lines,
            "",
            "## Evidence table",
            *evidence_rows,
            "",
            "## Review notes and limitations",
            *[f"- {note}" for note in review_notes],
            "",
        ]
    )
```

- [ ] **Step 4: Replace audit report builder**

Replace `build_audit_report()` in `src/autokg/audit.py` with:

```python
def build_audit_report(repo: DuckDBRepository) -> dict:
    tables = [
        "papers",
        "evidence_chunks",
        "raw_extractions",
        "kg_nodes",
        "kg_edges",
        "edge_provenance",
    ]
    extraction_summary = repo.raw_extraction_summary()
    review_status_counts = repo.count_by_value("kg_edges", "review_status")
    node_status_counts = repo.count_by_value("kg_nodes", "normalization_status")
    top_predicates = repo.count_by_value("kg_edges", "predicate_label")
    top_entity_categories = repo.count_by_value("kg_nodes", "category")
    return {
        **{table: repo.count(table) for table in tables},
        "parse_status_counts": extraction_summary["parse_status_counts"],
        "schema_status_counts": extraction_summary["schema_status_counts"],
        "review_status_counts": review_status_counts,
        "normalization_status_counts": node_status_counts,
        "failed_extractions": extraction_summary["failed_extractions"],
        "token_usage": {
            "input_tokens": extraction_summary["input_tokens"],
            "output_tokens": extraction_summary["output_tokens"],
        },
        "latency_ms_total": extraction_summary["latency_ms"],
        "top_predicates": dict(list(top_predicates.items())[:10]),
        "top_entity_categories": dict(list(top_entity_categories.items())[:10]),
    }
```

- [ ] **Step 5: Run answer and audit tests**

Run:

```bash
pytest tests/test_retrieval_answering.py tests/test_audit.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit answer and audit updates**

Run:

```bash
git add src/autokg/answering.py src/autokg/audit.py tests/test_retrieval_answering.py tests/test_audit.py
git commit -m "feat: add stage 2 answer and audit outputs"
```

Expected: commit succeeds.

---

## Task 7: Run artifact writers

**Files:**
- Create: `src/autokg/artifacts.py`
- Create: `tests/test_artifacts.py`

- [ ] **Step 1: Write failing artifact tests**

Create `tests/test_artifacts.py`:

```python
import json

from autokg.answering import TemplateAnswerer
from autokg.artifacts import (
    build_run_manifest,
    export_run_artifacts,
    write_pubmed_artifacts,
    write_raw_llm_call,
)
from autokg.config import Settings
from autokg.llm import LLMResponse
from autokg.models import Paper, RawExtraction, RetrievalHit
from autokg.storage import DuckDBRepository


def test_build_run_manifest_records_secret_presence_without_values(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="anthropic",
        llm_model="claude-opus-4-7",
        llm_api_key="secret-api-key",
        pubmed_email="researcher@example.org",
        ncbi_api_key="ncbi-secret",
    )

    manifest = build_run_manifest(
        settings=settings,
        query="gut microbiome obesity",
        question="What mechanisms are associated with obesity?",
        max_results=20,
    )

    encoded = json.dumps(manifest)
    assert manifest["llm_provider"] == "anthropic"
    assert manifest["pubmed_email_set"] is True
    assert manifest["ncbi_api_key_set"] is True
    assert "secret-api-key" not in encoded
    assert "ncbi-secret" not in encoded


def test_write_pubmed_artifacts_writes_search_and_papers(tmp_path):
    papers = [Paper(pmid="123", title="Title", abstract="Abstract.", source_query="query")]

    write_pubmed_artifacts(tmp_path, query="query", pmids=["123"], papers=papers)

    search = json.loads((tmp_path / "pubmed" / "search.json").read_text(encoding="utf-8"))
    lines = (tmp_path / "pubmed" / "papers.jsonl").read_text(encoding="utf-8").splitlines()
    assert search == {"query": "query", "pmids": ["123"], "returned": 1}
    assert json.loads(lines[0])["pmid"] == "123"


def test_export_run_artifacts_writes_required_files(tmp_path):
    repo = DuckDBRepository(tmp_path / "autokg.duckdb")
    repo.initialize()
    repo.insert_raw_extractions(
        [
            RawExtraction(
                raw_extraction_id="raw_1",
                evidence_id="ev_1",
                pmid="123",
                model="fake",
                prompt_version="local-file",
                raw_json="[]",
                parse_status="parsed",
                schema_status="valid",
            )
        ]
    )
    answer = TemplateAnswerer().answer(
        "Question?",
        [RetrievalHit(evidence_id="ev_1", pmid="123", text="Snippet.", score=1.0)],
    )

    paths = export_run_artifacts(tmp_path, repo=repo, answer=answer, audit={"papers": 0})

    assert paths["answer"].name == "answer.md"
    assert paths["audit"].name == "audit.json"
    assert paths["extraction_summary"].name == "extraction_summary.json"
    assert paths["kg_exports"].is_dir()
    assert (tmp_path / "answer.md").read_text(encoding="utf-8").startswith("# Answer")


def test_write_raw_llm_call_writes_prompt_and_response(tmp_path):
    raw = RawExtraction(
        raw_extraction_id="raw_1",
        evidence_id="ev_1",
        pmid="123",
        model="fake",
        prompt_version="local-file",
        raw_json="[]",
        parse_status="not_parsed",
        schema_status="not_validated",
    )

    write_raw_llm_call(
        tmp_path,
        raw=raw,
        prompt="prompt text",
        response=LLMResponse(text="[]", provider="static", model="fake"),
    )

    assert (tmp_path / "ev_1.prompt.txt").read_text(encoding="utf-8") == "prompt text"
    response_json = json.loads((tmp_path / "ev_1.response.json").read_text(encoding="utf-8"))
    assert response_json["text"] == "[]"
    assert response_json["provider"] == "static"
```

- [ ] **Step 2: Run artifact tests to verify failure**

Run:

```bash
pytest tests/test_artifacts.py -q
```

Expected: FAIL because `autokg.artifacts` does not exist.

- [ ] **Step 3: Create artifact writer module**

Create `src/autokg/artifacts.py`:

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autokg.answering import format_answer_markdown
from autokg.config import Settings
from autokg.llm import LLMResponse
from autokg.models import Answer, Paper, RawExtraction, utc_now
from autokg.storage import DuckDBRepository


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path


def _model_dict(model: Any) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json")
    return dict(model)


def build_run_manifest(
    *,
    settings: Settings,
    query: str,
    question: str,
    max_results: int,
) -> dict[str, Any]:
    return {
        "query": query,
        "question": question,
        "max_results": max_results,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "pubmed_email_set": bool(settings.pubmed_email),
        "ncbi_api_key_set": bool(settings.ncbi_api_key),
        "save_raw_llm": settings.save_raw_llm,
        "max_concurrency": settings.max_concurrency,
        "created_at": utc_now().isoformat(),
    }


def write_run_manifest(run_dir: Path, manifest: dict[str, Any]) -> Path:
    return _write_json(run_dir / "run_manifest.json", manifest)


def write_pubmed_artifacts(run_dir: Path, *, query: str, pmids: list[str], papers: list[Paper]) -> dict[str, Path]:
    pubmed_dir = run_dir / "pubmed"
    search_path = _write_json(pubmed_dir / "search.json", {"query": query, "pmids": pmids, "returned": len(pmids)})
    papers_path = pubmed_dir / "papers.jsonl"
    papers_path.parent.mkdir(parents=True, exist_ok=True)
    papers_path.write_text(
        "".join(json.dumps(paper.model_dump(mode="json"), sort_keys=True) + "\n" for paper in papers),
        encoding="utf-8",
    )
    return {"search": search_path, "papers": papers_path}


def write_answer_markdown(run_dir: Path, answer: Answer) -> Path:
    path = run_dir / "answer.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_answer_markdown(answer), encoding="utf-8")
    return path


def write_audit_json(run_dir: Path, audit: dict[str, Any]) -> Path:
    return _write_json(run_dir / "audit.json", audit)


def write_extraction_summary(run_dir: Path, repo: DuckDBRepository) -> Path:
    return _write_json(run_dir / "extraction" / "extraction_summary.json", repo.raw_extraction_summary())


def write_raw_llm_call(
    raw_dir: Path,
    *,
    raw: RawExtraction,
    prompt: str,
    response: LLMResponse | None,
) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = raw_dir / f"{raw.evidence_id}.prompt.txt"
    response_path = raw_dir / f"{raw.evidence_id}.response.json"
    prompt_path.write_text(prompt, encoding="utf-8")
    payload = response.__dict__ if response is not None else {"error_summary": raw.error_summary}
    response_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return {"prompt": prompt_path, "response": response_path}


def export_run_artifacts(
    run_dir: Path,
    *,
    repo: DuckDBRepository,
    answer: Answer | None,
    audit: dict[str, Any],
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    if answer is not None:
        paths["answer"] = write_answer_markdown(run_dir, answer)
    paths["audit"] = write_audit_json(run_dir, audit)
    paths["extraction_summary"] = write_extraction_summary(run_dir, repo)
    kg_dir = run_dir / "kg_exports"
    repo.export_kg_csv(kg_dir)
    paths["kg_exports"] = kg_dir
    return paths
```

- [ ] **Step 4: Run artifact tests**

Run:

```bash
pytest tests/test_artifacts.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit artifact writers**

Run:

```bash
git add src/autokg/artifacts.py tests/test_artifacts.py
git commit -m "feat: write stage 2 run artifacts"
```

Expected: commit succeeds.

---

## Task 8: Real-run workflow controls and failure continuation

**Files:**
- Modify: `src/autokg/workflow.py`
- Modify: `tests/test_workflow.py`

- [ ] **Step 1: Write failing workflow tests**

Append to `tests/test_workflow.py`:

```python
from autokg.llm import LLMProviderError


class CountingLLMClient(StaticLLMClient):
    def __init__(self, response: str, model: str = "counting") -> None:
        super().__init__(response=response, model=model)


class FailsAfterFirstLLMClient:
    model = "partial-failure-model"

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls = 0

    def complete(self, prompt: str) -> str:
        self.calls += 1
        if self.calls == 1:
            return self.response
        raise LLMProviderError("provider unavailable")


def test_workflow_max_chunks_limits_extraction_calls(tmp_path):
    paper = Paper(
        pmid="123",
        title="Two sentences",
        abstract="Butyrate is associated with Crohn’s disease. Lactobacillus abundance increased.",
        source_query="query",
    )
    llm = CountingLLMClient(json.dumps(valid_payload()))
    workflow = GraphRAGWorkflow(tmp_path, Path("extraction_prompt.md"), llm=llm)

    result = workflow.run(
        WorkflowInputs(
            query="query",
            question="What is associated?",
            papers=[paper],
            max_chunks=1,
        )
    )

    assert len(llm.prompts) == 1
    assert result.audit_report["evidence_chunks"] == 1


def test_workflow_dry_run_does_not_call_llm(tmp_path):
    paper = Paper(pmid="123", title="Title", abstract="Butyrate is associated.", source_query="query")
    llm = CountingLLMClient(json.dumps(valid_payload()))
    workflow = GraphRAGWorkflow(tmp_path, Path("extraction_prompt.md"), llm=llm)

    result = workflow.run(
        WorkflowInputs(query="query", question="Question?", papers=[paper], dry_run=True)
    )

    assert llm.prompts == []
    assert result.audit_report["evidence_chunks"] == 1
    assert result.audit_report["raw_extractions"] == 0


def test_workflow_records_failed_chunk_and_continues(tmp_path):
    paper = Paper(
        pmid="123",
        title="Two sentences",
        abstract="Butyrate is associated with Crohn’s disease. Lactobacillus abundance increased.",
        source_query="query",
    )
    llm = FailsAfterFirstLLMClient(json.dumps(valid_payload()))
    workflow = GraphRAGWorkflow(tmp_path, Path("extraction_prompt.md"), llm=llm)

    result = workflow.run(WorkflowInputs(query="query", question="Question?", papers=[paper]))

    assert result.audit_report["raw_extractions"] == 2
    assert result.audit_report["parse_status_counts"]["llm_failed"] == 1
    assert result.audit_report["kg_edges"] == 1
```

- [ ] **Step 2: Run workflow tests to verify failure**

Run:

```bash
pytest tests/test_workflow.py -q
```

Expected: FAIL because `WorkflowInputs` lacks `dry_run`/`max_chunks` and the workflow stops on failed LLM calls.

- [ ] **Step 3: Update workflow inputs and constructor**

In `src/autokg/workflow.py`, add import:

```python
from autokg.artifacts import write_raw_llm_call
```

Replace `WorkflowInputs`, `WorkflowResult`, and `WorkflowState` definitions with:

```python
class WorkflowInputs(BaseModel):
    query: str
    question: str
    papers: list[Paper]
    dry_run: bool = False
    max_chunks: int | None = None


class WorkflowResult(BaseModel):
    answer: Answer | None
    audit_report: dict


class WorkflowState(TypedDict, total=False):
    query: str
    question: str
    papers: list[Paper]
    dry_run: bool
    max_chunks: int | None
    evidence_chunks: list[EvidenceChunk]
    raw_extractions: list[RawExtraction]
    validated_triplets: list[ValidatedTriplet]
    review_decisions: list[ReviewDecision]
    answer: Answer
    audit_report: dict
```

Change `GraphRAGWorkflow.__init__` signature and body start to:

```python
    def __init__(
        self,
        data_dir: Path,
        prompt_path: Path,
        llm: LLMClient,
        *,
        save_raw_llm: bool = False,
    ) -> None:
        self.data_dir = data_dir
        self.repo = DuckDBRepository(data_dir / "autokg.duckdb")
        self.repo.initialize()
        self.index = ChromaEvidenceIndex(data_dir / "chroma")
        self.extractor = ExtractionRunner(prompt_path=prompt_path, llm=llm, prompt_version="local-file")
        self.normalizer = LocalNormalizer()
        self.answerer = TemplateAnswerer()
        self.save_raw_llm = save_raw_llm
        self.graph = self._build_graph()
```

Replace `run()` with:

```python
    def run(self, inputs: WorkflowInputs) -> WorkflowResult:
        state = self.graph.invoke(
            {
                "query": inputs.query,
                "question": inputs.question,
                "papers": inputs.papers,
                "dry_run": inputs.dry_run,
                "max_chunks": inputs.max_chunks,
            }
        )
        return WorkflowResult(answer=state.get("answer"), audit_report=state.get("audit_report", {}))
```

- [ ] **Step 4: Update workflow nodes for max-chunks, dry-run, failures, and validation statuses**

Replace `_build_evidence_chunks()`, `_extract_triples()`, and `_validate_extractions()` with:

```python
    def _build_evidence_chunks(self, state: WorkflowState) -> WorkflowState:
        chunks = [chunk for paper in state["papers"] for chunk in build_evidence_chunks(paper)]
        max_chunks = state.get("max_chunks")
        if max_chunks is not None:
            chunks = chunks[:max_chunks]
        self.repo.upsert_evidence_chunks(chunks)
        return {"evidence_chunks": chunks}

    def _extract_triples(self, state: WorkflowState) -> WorkflowState:
        if state.get("dry_run", False):
            return {"raw_extractions": []}
        calls = [self.extractor.extract_safe(chunk) for chunk in state["evidence_chunks"]]
        if self.save_raw_llm:
            raw_dir = self.data_dir / "extraction" / "raw_llm"
            for call in calls:
                write_raw_llm_call(
                    raw_dir,
                    raw=call.raw_extraction,
                    prompt=call.prompt,
                    response=call.response,
                )
        return {"raw_extractions": [call.raw_extraction for call in calls]}

    def _validate_extractions(self, state: WorkflowState) -> WorkflowState:
        validated: list[ValidatedTriplet] = []
        updated_raws: list[RawExtraction] = []
        for raw in state["raw_extractions"]:
            if raw.parse_status == "llm_failed":
                updated_raws.append(raw)
                continue
            result = validate_raw_extraction(raw)
            validated.extend(result.validated)
            updated_raws.append(
                raw.model_copy(
                    update={
                        "parse_status": result.parse_status,
                        "schema_status": result.schema_status,
                    }
                )
            )
        self.repo.insert_raw_extractions(updated_raws)
        return {"raw_extractions": updated_raws, "validated_triplets": validated}
```

No changes are needed in `_classify_review_status()`, `_normalize_entities()`, `_build_or_update_indexes()`, `_retrieve_and_answer()`, or `_audit_run()` beyond their existing use of empty lists.

- [ ] **Step 5: Run workflow and artifact tests**

Run:

```bash
pytest tests/test_workflow.py tests/test_artifacts.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit workflow controls**

Run:

```bash
git add src/autokg/workflow.py tests/test_workflow.py
git commit -m "feat: add real-run workflow controls"
```

Expected: commit succeeds.

---

## Task 9: Stage 2 CLI commands

**Files:**
- Modify: `src/autokg/cli.py`
- Modify: `tests/test_cli.py`

- [ ] **Step 1: Write failing CLI command tests**

Append to `tests/test_cli.py`:

```python
import json
from pathlib import Path

from autokg.models import Paper


class FakePubMedClient:
    def __init__(self, email=None, tool="autokg", api_key=None, sleep_seconds=None, max_retries=2):
        self.email = email
        self.tool = tool
        self.api_key = api_key

    def search(self, query: str, max_results: int) -> list[str]:
        return ["123"][:max_results]

    def fetch(self, pmids, source_query: str) -> list[Paper]:
        return [
            Paper(
                pmid="123",
                title="Obesity microbiome",
                abstract="Butyrate is associated with insulin sensitivity.",
                source_query=source_query,
            )
        ]


def _valid_payload() -> str:
    return json.dumps(
        [
            {
                "source": "butyrate",
                "source_identifier": "NA",
                "source_type": "short-chain fatty acid",
                "source_category": "Metabolite",
                "source_extracted_definition": "NA",
                "source_generated_definition": "Butyrate is a microbial short-chain fatty acid.",
                "relationship": "is associated with",
                "relationship_label": "[Association / Interaction / Binding]",
                "target": "insulin sensitivity",
                "target_identifier": "NA",
                "target_type": "host metabolic trait",
                "target_category": "Clinical Phenotype / Clinical Trait / Host Condition",
                "target_extracted_definition": "NA",
                "target_generated_definition": "Insulin sensitivity is a host metabolic response to insulin.",
                "species": "Homo sapiens",
                "basis": "NA",
                "experimental_context": "in vivo::human_cohort (Homo sapiens)",
                "extracted_associated_biological_pathway_or_mechanism": "NA",
                "generated_associated_biological_pathway_or_mechanism": "metabolic regulation",
            }
        ]
    )


def test_providers_command_does_not_print_secrets(monkeypatch):
    monkeypatch.setenv("AUTOKG_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("AUTOKG_LLM_MODEL", "claude-opus-4-7")
    monkeypatch.setenv("AUTOKG_LLM_API_KEY", "secret-api-key")
    runner = CliRunner()

    result = runner.invoke(app, ["providers"])

    assert result.exit_code == 0
    assert "anthropic" in result.output
    assert "secret-api-key" not in result.output
    assert "api_key_set" in result.output


def test_dry_run_fetches_and_chunks_without_llm(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOKG_PUBMED_EMAIL", "researcher@example.org")
    monkeypatch.setattr("autokg.cli.PubMedClient", FakePubMedClient)
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "dry-run",
            "--query",
            "gut microbiome obesity",
            "--max-results",
            "1",
            "--data-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert "papers: 1" in result.output
    assert "llm_calls: 0" in result.output
    assert not (tmp_path / "autokg.duckdb").exists()


def test_run_real_writes_stage_2_artifacts(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOKG_LLM_PROVIDER", "static")
    monkeypatch.setenv("AUTOKG_LLM_MODEL", "fake")
    monkeypatch.setenv("AUTOKG_PUBMED_EMAIL", "researcher@example.org")
    monkeypatch.setattr("autokg.cli.PubMedClient", FakePubMedClient)

    from autokg.llm import StaticLLMClient

    monkeypatch.setattr("autokg.cli.build_llm_client", lambda settings: StaticLLMClient(_valid_payload(), model="fake"))
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "run-real",
            "--query",
            "gut microbiome obesity",
            "--question",
            "What is associated with insulin sensitivity?",
            "--max-results",
            "1",
            "--data-dir",
            str(tmp_path),
            "--allow-static-provider-for-tests",
        ],
    )

    assert result.exit_code == 0
    assert (tmp_path / "run_manifest.json").exists()
    assert (tmp_path / "answer.md").exists()
    assert (tmp_path / "audit.json").exists()
    assert (tmp_path / "kg_exports" / "kg_nodes.csv").exists()
    assert "secret" not in (tmp_path / "run_manifest.json").read_text(encoding="utf-8")
```

- [ ] **Step 2: Run CLI tests to verify failure**

Run:

```bash
pytest tests/test_cli.py -q
```

Expected: FAIL because `providers`, `dry-run`, and `run-real` are missing.

- [ ] **Step 3: Add CLI imports and defaults**

In `src/autokg/cli.py`, add imports:

```python
from autokg.artifacts import build_run_manifest, export_run_artifacts, write_pubmed_artifacts, write_run_manifest
from autokg.evidence import build_evidence_chunks
from autokg.llm import StaticLLMClient, build_llm_client
```

Add constants after `console = Console()`:

```python
DEFAULT_STAGE_2_QUERY = "gut microbiome obesity diabetes short-chain fatty acids insulin resistance"
DEFAULT_STAGE_2_QUESTION = (
    "What gut microbes, microbial metabolites, or microbiome-derived mechanisms are associated "
    "with obesity, diabetes, or insulin resistance?"
)
```

Add helper functions before CLI commands:

```python
def _pubmed_client(settings: Settings) -> PubMedClient:
    return PubMedClient(
        email=settings.pubmed_email,
        tool=settings.pubmed_tool,
        api_key=settings.ncbi_api_key,
    )


def _fetch_papers(settings: Settings, query: str, max_results: int) -> tuple[list[str], list]:
    client = _pubmed_client(settings)
    pmids = client.search(query, max_results=max_results)
    papers = [paper for paper in client.fetch(pmids, source_query=query) if paper.abstract]
    return pmids, papers
```

- [ ] **Step 4: Add `providers` and `dry-run` commands**

Add these commands to `src/autokg/cli.py`:

```python
@app.command("providers")
def providers() -> None:
    settings = Settings.from_env()
    console.print(json.dumps(settings.provider_readiness(), indent=2, sort_keys=True))


@app.command("dry-run")
def dry_run(
    query: str = typer.Option(DEFAULT_STAGE_2_QUERY, "--query", help="PubMed search query."),
    max_results: int = typer.Option(20, "--max-results", help="Maximum PubMed abstracts to fetch."),
    data_dir: Path = typer.Option(Path("data/runs/dry-run"), "--data-dir", help="Dry-run scratch directory."),
) -> None:
    settings = Settings.from_env(data_dir=data_dir, max_pubmed_results=max_results)
    settings.validate_pubmed_ready()
    pmids, papers = _fetch_papers(settings, query, max_results)
    chunks = [chunk for paper in papers for chunk in build_evidence_chunks(paper)]
    console.print(f"pmids: {len(pmids)}")
    console.print(f"papers: {len(papers)}")
    console.print(f"evidence_chunks: {len(chunks)}")
    console.print("llm_calls: 0")
```

- [ ] **Step 5: Add `run-real` command**

Add this command to `src/autokg/cli.py`:

```python
@app.command("run-real")
def run_real(
    query: str = typer.Option(DEFAULT_STAGE_2_QUERY, "--query", help="PubMed search query."),
    question: str = typer.Option(DEFAULT_STAGE_2_QUESTION, "--question", help="Question to answer."),
    max_results: int = typer.Option(20, "--max-results", help="Maximum PubMed abstracts to fetch."),
    max_chunks: int | None = typer.Option(None, "--max-chunks", help="Maximum evidence chunks to extract."),
    max_concurrency: int | None = typer.Option(None, "--max-concurrency", help="Validated but sequential in Stage 2."),
    data_dir: Path = typer.Option(Path("data/runs/stage-2-real"), "--data-dir", help="Run output directory."),
    save_raw_llm: bool = typer.Option(False, "--save-raw-llm", help="Write raw prompts and responses."),
    allow_static_provider_for_tests: bool = typer.Option(False, "--allow-static-provider-for-tests", help="Use only in tests."),
) -> None:
    overrides = {"data_dir": data_dir, "max_pubmed_results": max_results}
    if max_concurrency is not None:
        overrides["max_concurrency"] = max_concurrency
    if save_raw_llm:
        overrides["save_raw_llm"] = True
    settings = Settings.from_env(**overrides)
    settings.validate_pubmed_ready()
    settings.validate_provider_ready(allow_static=allow_static_provider_for_tests)
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    pmids, papers = _fetch_papers(settings, query, max_results)
    write_pubmed_artifacts(settings.data_dir, query=query, pmids=pmids, papers=papers)
    manifest = build_run_manifest(settings=settings, query=query, question=question, max_results=max_results)
    write_run_manifest(settings.data_dir, manifest)

    llm = build_llm_client(settings)
    workflow = GraphRAGWorkflow(
        data_dir=settings.data_dir,
        prompt_path=settings.prompt_path,
        llm=llm,
        save_raw_llm=settings.save_raw_llm,
    )
    result = workflow.run(
        WorkflowInputs(
            query=query,
            question=question,
            papers=papers,
            max_chunks=max_chunks,
        )
    )
    export_run_artifacts(settings.data_dir, repo=workflow.repo, answer=result.answer, audit=result.audit_report)
    console.print(f"run_dir: {settings.data_dir}")
    console.print(f"papers: {result.audit_report.get('papers', 0)}")
    console.print(f"kg_edges: {result.audit_report.get('kg_edges', 0)}")
```

Keep the existing `run` command, but update its `PubMedClient` construction to pass the optional API key only if the current `Settings` object has one:

```python
    client = PubMedClient(
        email=settings.pubmed_email,
        tool=settings.pubmed_tool,
        api_key=settings.ncbi_api_key,
    )
```

- [ ] **Step 6: Run CLI tests**

Run:

```bash
pytest tests/test_cli.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit CLI commands**

Run:

```bash
git add src/autokg/cli.py tests/test_cli.py
git commit -m "feat: add stage 2 real-run CLI"
```

Expected: commit succeeds.

---

## Task 10: README update and full verification

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Run full test suite before docs**

Run:

```bash
pytest -q
```

Expected: all tests pass.

- [ ] **Step 2: Update README with Stage 2 usage**

Append this section to `README.md` after the existing demo section:

```markdown
## Stage 2 real-run workflow

Stage 2 adds real LLM extraction while preserving the deterministic demo path above.
Secrets are read from environment variables only; API keys are not accepted as CLI options.

### Provider readiness

```bash
autokg providers
```

The command reports the selected provider, model, and whether required secret values are present without printing the secret values.

### Environment variables

```bash
export AUTOKG_LLM_PROVIDER=anthropic
export AUTOKG_LLM_MODEL=claude-opus-4-7
export AUTOKG_LLM_API_KEY=...
export AUTOKG_PUBMED_EMAIL=researcher@example.org
```

Supported providers:

- `anthropic`: requires `AUTOKG_LLM_API_KEY` and `AUTOKG_LLM_MODEL`.
- `openai-compatible`: requires `AUTOKG_LLM_BASE_URL`, `AUTOKG_LLM_API_KEY`, and `AUTOKG_LLM_MODEL`.
- `ollama`: requires `AUTOKG_LLM_BASE_URL` and `AUTOKG_LLM_MODEL`; no API key is required.
- `static`: used for tests and deterministic demos.

Optional controls:

```bash
export AUTOKG_LLM_TIMEOUT_SECONDS=60
export AUTOKG_LLM_MAX_RETRIES=2
export AUTOKG_NCBI_API_KEY=...
export AUTOKG_SAVE_RAW_LLM=false
export AUTOKG_MAX_CONCURRENCY=1
```

### Dry run

```bash
autokg dry-run \
  --query "gut microbiome obesity diabetes short-chain fatty acids insulin resistance" \
  --max-results 20
```

The dry run searches/fetches/chunks PubMed abstracts and reports the extraction workload without calling an LLM.

### Real run

```bash
autokg run-real \
  --query "gut microbiome obesity diabetes short-chain fatty acids insulin resistance" \
  --question "What gut microbes, microbial metabolites, or microbiome-derived mechanisms are associated with obesity, diabetes, or insulin resistance?" \
  --max-results 20 \
  --data-dir data/runs/obesity-diabetes
```

A successful run writes:

```text
data/runs/obesity-diabetes/
  autokg.duckdb
  chroma/
  run_manifest.json
  answer.md
  audit.json
  kg_exports/
    kg_nodes.csv
    kg_edges.csv
    edge_provenance.csv
  pubmed/
    search.json
    papers.jsonl
  extraction/
    extraction_summary.json
```

Raw prompts and responses are written under `extraction/raw_llm/` only when `AUTOKG_SAVE_RAW_LLM=true` or `--save-raw-llm` is used.
```

- [ ] **Step 3: Run full tests and CLI smoke checks**

Run:

```bash
pytest -q
autokg version
autokg providers
```

Expected:

- `pytest -q` passes.
- `autokg version` prints `autokg 0.1.0`.
- `autokg providers` prints JSON without any API key values.

- [ ] **Step 4: Verify no secrets are written by tests**

Run:

```bash
grep -R "secret-api-key\|ncbi-secret" -n README.md docs src tests data 2>/dev/null || true
```

Expected: matches only in test source files and this plan file, not in generated run artifacts.

- [ ] **Step 5: Commit README**

Run:

```bash
git add README.md
git commit -m "docs: document stage 2 real GraphRAG workflow"
```

Expected: commit succeeds.

---

## Final verification checklist

- [ ] Run `pytest -q`; expected all tests pass without network or real secrets.
- [ ] Run `autokg providers`; expected selected provider readiness and no secret values.
- [ ] Run `autokg dry-run --query "gut microbiome obesity diabetes short-chain fatty acids insulin resistance" --max-results 20` with `AUTOKG_PUBMED_EMAIL` set; expected PubMed/chunk counts and `llm_calls: 0`.
- [ ] Run `autokg run-real ...` with one configured real provider; expected nonzero `kg_edges` when the provider returns valid extraction JSON.
- [ ] Confirm `answer.md` contains `# Answer`, `## Direct answer`, `## Key extracted relationships`, and an evidence table with PMIDs/snippets.
- [ ] Confirm `audit.json` contains table counts, parse/schema status counts, review status counts, token usage, failed extraction count, and latency total.
- [ ] Confirm `kg_exports/kg_nodes.csv`, `kg_exports/kg_edges.csv`, and `kg_exports/edge_provenance.csv` exist.
- [ ] Confirm `run_manifest.json`, `audit.json`, `answer.md`, CLI output, and provider output do not contain API-key values.
- [ ] Confirm the existing deterministic demo command with `--demo-response-json data/demo/demo_extraction.json` still runs.
- [ ] Confirm `git status --short` is clean after the final commit.

## Self-review against Stage 2 spec

Spec coverage:

- Real provider calls: Task 2 adds Anthropic, OpenAI-compatible, Ollama, and static clients.
- Provider-neutral metadata: Task 2 adds `LLMResponse`; Task 4 records metadata in `RawExtraction`.
- Runtime env config: Task 1 implements all Stage 2 environment variables and provider rules.
- PubMed email/API-key rules: Task 1 validates real-run emails; Task 5 passes NCBI API keys to Entrez.
- `autokg providers`: Task 9 adds secret-safe provider reporting.
- `autokg dry-run`: Task 9 adds PubMed fetch/chunk workload estimation with no LLM calls.
- `autokg run-real`: Task 9 adds real-run CLI orchestration.
- Run manifest: Task 7 writes `run_manifest.json` without secret values.
- Artifact layout: Task 7 writes `answer.md`, `audit.json`, `kg_exports/*.csv`, `pubmed/search.json`, `pubmed/papers.jsonl`, and `extraction/extraction_summary.json`.
- Raw LLM optional saving: Task 7 writes raw prompt/response files; Task 8 gates them behind `save_raw_llm`.
- Raw extraction metadata: Task 3 extends model/storage with provider, token, latency, and error fields.
- Failed chunks continue: Task 4 creates failed raw extractions; Task 8 continues validation/normalization for successful chunks.
- Audit quality controls: Task 6 adds parse/schema failures, review counts, unresolved node status counts, predicates/categories, token totals, latency, and failed extraction count.
- Answer format: Task 6 creates the required markdown sections and PMID/snippet evidence table.
- Tests without network/secrets: Tasks 1, 2, 5, 7, 8, and 9 use fakes and environment monkeypatching.
- Existing fake demo still works: Tasks 2, 4, 8, and 9 keep `StaticLLMClient.complete()` and the `run` command compatible.

Placeholder scan result: no unresolved markers or vague implementation steps remain.

Type consistency check:

- `Settings.llm_provider` values match provider constructors and CLI provider output.
- `LLMResponse` fields match `RawExtraction` metadata fields.
- `ExtractionCall.raw_extraction` is the object stored by `DuckDBRepository.insert_raw_extractions()`.
- `WorkflowInputs.max_chunks` and `dry_run` are passed through the LangGraph state consistently.
- `export_run_artifacts()` receives the same `DuckDBRepository` instance used by `GraphRAGWorkflow`.
