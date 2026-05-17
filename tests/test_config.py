from pathlib import Path

import pytest

from autokg.config import Settings, validate_pubmed_email


def test_settings_defaults_to_local_data_dir(tmp_path):
    settings = Settings(data_dir=tmp_path)

    assert settings.duckdb_path == tmp_path / "autokg.duckdb"
    assert settings.chroma_dir == tmp_path / "chroma"
    assert settings.prompt_path == Path("extraction_prompt.md")


def test_settings_accepts_pubmed_email(tmp_path):
    settings = Settings(data_dir=tmp_path, pubmed_email="researcher@example.org")

    assert settings.pubmed_email == "researcher@example.org"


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


def test_settings_repr_and_model_dump_hide_secret_values(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_api_key="secret-api-key",
        ncbi_api_key="ncbi-secret",
    )

    assert "secret-api-key" not in repr(settings)
    assert "ncbi-secret" not in repr(settings)
    assert "secret-api-key" not in repr(settings.model_dump())
    assert "ncbi-secret" not in repr(settings.model_dump())


def test_settings_rejects_zero_max_concurrency(tmp_path):
    with pytest.raises(ValueError, match="AUTOKG_MAX_CONCURRENCY|max_concurrency"):
        Settings(data_dir=tmp_path, max_concurrency=0)


def test_settings_from_env_rejects_zero_max_concurrency(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOKG_MAX_CONCURRENCY", "0")

    with pytest.raises(ValueError, match="AUTOKG_MAX_CONCURRENCY|max_concurrency"):
        Settings.from_env(data_dir=tmp_path)


def test_anthropic_requires_api_key_and_model(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="anthropic",
        llm_model="claude-opus-4-7",
        llm_api_key=None,
    )

    with pytest.raises(ValueError, match="AUTOKG_LLM_API_KEY"):
        settings.validate_provider_ready()


def test_anthropic_rejects_whitespace_only_model_and_reports_not_ready(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="anthropic",
        llm_model="   ",
        llm_api_key="secret-api-key",
    )

    with pytest.raises(ValueError, match="AUTOKG_LLM_MODEL"):
        settings.validate_provider_ready()

    status = settings.provider_readiness()

    assert status["ready"] is False


def test_anthropic_rejects_whitespace_only_api_key(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="anthropic",
        llm_model="claude-opus-4-7",
        llm_api_key="   ",
    )

    with pytest.raises(ValueError, match="AUTOKG_LLM_API_KEY"):
        settings.validate_provider_ready()

    status = settings.provider_readiness()

    assert status["ready"] is False
    assert status["api_key_set"] is False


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


def test_openai_compatible_rejects_whitespace_only_base_url(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="openai-compatible",
        llm_model="custom-model",
        llm_api_key="secret-api-key",
        llm_base_url="   ",
    )

    with pytest.raises(ValueError, match="AUTOKG_LLM_BASE_URL"):
        settings.validate_provider_ready()

    status = settings.provider_readiness()

    assert status["ready"] is False
    assert status["base_url_set"] is False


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
    for value in [
        None,
        "",
        "you@example.org",
        "your-email@example.com",
        "your.email@example.com",
        "test@example.com",
        "example@example.com",
        "example-user@real.org",
        "local@@domain.com",
        "local@domain",
        "local domain@example.com",
    ]:
        with pytest.raises(ValueError):
            validate_pubmed_email(value)


def test_pubmed_email_accepts_realistic_contact_email():
    assert validate_pubmed_email("researcher@example.org") == "researcher@example.org"
