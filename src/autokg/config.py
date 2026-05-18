from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

LLMProviderName = Literal["anthropic", "openai-compatible", "ollama", "static"]
_EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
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
    if not _EMAIL_PATTERN.fullmatch(email):
        raise ValueError("AUTOKG_PUBMED_EMAIL must look like an email address")
    return email


class Settings(BaseModel):
    data_dir: Path = Field(default=Path("data/local"))
    prompt_path: Path = Field(default=Path("docs/extraction_prompt.md"))
    pubmed_email: str | None = None
    pubmed_tool: str = "autokg"
    ncbi_api_key: str | None = Field(default=None, repr=False, exclude=True)
    extraction_model: str = "demo-extractor"
    answer_model: str = "template-answerer"
    max_pubmed_results: int = 20
    llm_provider: LLMProviderName = "static"
    llm_model: str = "demo-extractor"
    llm_api_key: str | None = Field(default=None, repr=False, exclude=True)
    llm_base_url: str | None = None
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2
    save_raw_llm: bool = False
    max_concurrency: int = 1

    @field_validator("max_pubmed_results")
    @classmethod
    def _validate_positive_max_pubmed_results(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("AUTOKG_MAX_PUBMED_RESULTS must be positive")
        return value

    @field_validator("max_concurrency")
    @classmethod
    def _validate_max_concurrency(cls, value: int) -> int:
        if value < 1:
            raise ValueError("AUTOKG_MAX_CONCURRENCY must be at least 1")
        return value

    @field_validator("llm_max_retries")
    @classmethod
    def _validate_non_negative_llm_max_retries(cls, value: int) -> int:
        if value < 0:
            raise ValueError("AUTOKG_LLM_MAX_RETRIES must be non-negative")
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
            "prompt_path": Path(os.getenv("AUTOKG_PROMPT_PATH", "docs/extraction_prompt.md")),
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
        normalized_api_key = _blank_to_none(self.llm_api_key)
        normalized_base_url = _blank_to_none(self.llm_base_url)
        return {
            "provider": self.llm_provider,
            "model": self.llm_model,
            "ready": not issues,
            "issues": issues,
            "api_key_set": normalized_api_key is not None,
            "base_url_set": normalized_base_url is not None,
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
        llm_model = _blank_to_none(self.llm_model)
        llm_api_key = _blank_to_none(self.llm_api_key)
        llm_base_url = _blank_to_none(self.llm_base_url)
        if llm_model is None:
            issues.append("AUTOKG_LLM_MODEL is required")
        if self.llm_provider == "anthropic" and llm_api_key is None:
            issues.append("AUTOKG_LLM_API_KEY is required for anthropic")
        if self.llm_provider == "openai-compatible":
            if llm_base_url is None:
                issues.append("AUTOKG_LLM_BASE_URL is required for openai-compatible")
            if llm_api_key is None:
                issues.append("AUTOKG_LLM_API_KEY is required for openai-compatible")
        if self.llm_provider == "ollama" and llm_base_url is None:
            issues.append("AUTOKG_LLM_BASE_URL is required for ollama")
        if self.llm_provider == "static" and not allow_static:
            issues.append("static provider is only for tests and deterministic demos")
        return issues
