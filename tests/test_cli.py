import json
from pathlib import Path

from typer.testing import CliRunner

from autokg.cli import app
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


def test_cli_version_command():
    runner = CliRunner()

    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert "autokg" in result.output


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


def test_dry_run_reports_missing_pubmed_email_without_traceback(monkeypatch, tmp_path):
    monkeypatch.delenv("AUTOKG_PUBMED_EMAIL", raising=False)
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "dry-run",
            "--max-results",
            "1",
            "--data-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code != 0
    assert "AUTOKG_PUBMED_EMAIL" in result.output
    assert "Traceback" not in result.output


def test_dry_run_reports_invalid_max_results_without_traceback(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOKG_PUBMED_EMAIL", "researcher@example.org")
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "dry-run",
            "--max-results",
            "0",
            "--data-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code != 0
    assert "Traceback" not in result.output
    assert "max_pubmed_results" in result.output or "max-results" in result.output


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


def test_run_real_reports_static_provider_validation_without_traceback(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOKG_LLM_PROVIDER", "static")
    monkeypatch.setenv("AUTOKG_LLM_MODEL", "fake")
    monkeypatch.setenv("AUTOKG_PUBMED_EMAIL", "researcher@example.org")
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "run-real",
            "--max-results",
            "1",
            "--data-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code != 0
    assert "static provider" in result.output.lower()
    assert "Traceback" not in result.output


def test_run_real_reports_invalid_max_results_without_traceback(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOKG_PUBMED_EMAIL", "researcher@example.org")
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "run-real",
            "--max-results",
            "0",
            "--data-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code != 0
    assert "Traceback" not in result.output
    assert "max_pubmed_results" in result.output or "max-results" in result.output


def test_run_real_reports_invalid_max_chunks_without_traceback_or_artifacts(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOKG_LLM_PROVIDER", "static")
    monkeypatch.setenv("AUTOKG_LLM_MODEL", "fake")
    monkeypatch.setenv("AUTOKG_PUBMED_EMAIL", "researcher@example.org")
    monkeypatch.setattr("autokg.cli.PubMedClient", FakePubMedClient)
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "run-real",
            "--max-results",
            "1",
            "--max-chunks",
            "-1",
            "--data-dir",
            str(tmp_path),
            "--allow-static-provider-for-tests",
        ],
    )

    assert result.exit_code != 0
    assert "Traceback" not in result.output
    assert "max_chunks" in result.output or "max-chunks" in result.output
    assert not (tmp_path / "run_manifest.json").exists()
    assert not (tmp_path / "pubmed" / "search.json").exists()


def test_run_real_reports_invalid_max_concurrency_without_traceback(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOKG_PUBMED_EMAIL", "researcher@example.org")
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "run-real",
            "--max-results",
            "1",
            "--max-concurrency",
            "0",
            "--data-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code != 0
    assert "Traceback" not in result.output
    assert "max_concurrency" in result.output or "max-concurrency" in result.output
