from pathlib import Path

from autokg.config import Settings


def test_settings_defaults_to_local_data_dir(tmp_path):
    settings = Settings(data_dir=tmp_path)

    assert settings.duckdb_path == tmp_path / "autokg.duckdb"
    assert settings.chroma_dir == tmp_path / "chroma"
    assert settings.prompt_path == Path("extraction_prompt.md")


def test_settings_accepts_pubmed_email(tmp_path):
    settings = Settings(data_dir=tmp_path, pubmed_email="researcher@example.org")

    assert settings.pubmed_email == "researcher@example.org"
