from __future__ import annotations

import json
from pathlib import Path

import click
import typer
from pydantic import ValidationError
from rich.console import Console

from autokg import __version__
from autokg.artifacts import build_run_manifest, export_run_artifacts, write_pubmed_artifacts, write_run_manifest
from autokg.config import Settings
from autokg.evidence import build_evidence_chunks
from autokg.llm import StaticLLMClient, build_llm_client
from autokg.pubmed import PubMedClient
from autokg.workflow import GraphRAGWorkflow, WorkflowInputs

app = typer.Typer(help="Local gut microbiome GraphRAG MVP")
console = Console()

DEFAULT_STAGE_2_QUERY = "gut microbiome obesity diabetes short-chain fatty acids insulin resistance"
DEFAULT_STAGE_2_QUESTION = (
    "What gut microbes, microbial metabolites, or microbiome-derived mechanisms are associated "
    "with obesity, diabetes, or insulin resistance?"
)


def _run_cli_validation(*validators) -> None:
    try:
        for validator in validators:
            validator()
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


def _validate_max_chunks(max_chunks: int | None) -> None:
    if max_chunks is not None and max_chunks < 0:
        raise ValueError("max_chunks must be non-negative")


def _format_settings_error(exc: ValidationError) -> str:
    messages: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ())) or "settings"
        messages.append(f"{location}: {error['msg']}")
    return "; ".join(messages)


def _load_settings(**overrides) -> Settings:
    try:
        return Settings.from_env(**overrides)
    except ValidationError as exc:
        raise click.ClickException(_format_settings_error(exc)) from exc
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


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


@app.command()
def version() -> None:
    console.print(f"autokg {__version__}")


@app.command("providers")
def providers() -> None:
    settings = _load_settings()
    console.print(json.dumps(settings.provider_readiness(), indent=2, sort_keys=True))


@app.command("dry-run")
def dry_run(
    query: str = typer.Option(DEFAULT_STAGE_2_QUERY, "--query", help="PubMed search query."),
    max_results: int = typer.Option(20, "--max-results", help="Maximum PubMed abstracts to fetch."),
    data_dir: Path = typer.Option(Path("data/runs/dry-run"), "--data-dir", help="Dry-run scratch directory."),
) -> None:
    settings = _load_settings(data_dir=data_dir, max_pubmed_results=max_results)
    _run_cli_validation(settings.validate_pubmed_ready)
    pmids, papers = _fetch_papers(settings, query, max_results)
    chunks = [chunk for paper in papers for chunk in build_evidence_chunks(paper)]
    console.print(f"pmids: {len(pmids)}", highlight=False)
    console.print(f"papers: {len(papers)}", highlight=False)
    console.print(f"evidence_chunks: {len(chunks)}", highlight=False)
    console.print("llm_calls: 0", highlight=False)


@app.command("run-real")
def run_real(
    query: str = typer.Option(DEFAULT_STAGE_2_QUERY, "--query", help="PubMed search query."),
    question: str = typer.Option(DEFAULT_STAGE_2_QUESTION, "--question", help="Question to answer."),
    max_results: int = typer.Option(20, "--max-results", help="Maximum PubMed abstracts to fetch."),
    max_chunks: int | None = typer.Option(None, "--max-chunks", help="Maximum evidence chunks to extract."),
    max_concurrency: int | None = typer.Option(
        None,
        "--max-concurrency",
        help="Validated but sequential in Stage 2.",
    ),
    data_dir: Path = typer.Option(Path("data/runs/stage-2-real"), "--data-dir", help="Run output directory."),
    save_raw_llm: bool = typer.Option(False, "--save-raw-llm", help="Write raw prompts and responses."),
    allow_static_provider_for_tests: bool = typer.Option(
        False,
        "--allow-static-provider-for-tests",
        help="Use only in tests.",
    ),
) -> None:
    overrides = {"data_dir": data_dir, "max_pubmed_results": max_results}
    if max_concurrency is not None:
        overrides["max_concurrency"] = max_concurrency
    if save_raw_llm:
        overrides["save_raw_llm"] = True
    settings = _load_settings(**overrides)
    _run_cli_validation(
        lambda: _validate_max_chunks(max_chunks),
        settings.validate_pubmed_ready,
        lambda: settings.validate_provider_ready(allow_static=allow_static_provider_for_tests),
    )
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


@app.command()
def run(
    query: str = typer.Option(..., "--query", help="PubMed search query."),
    question: str = typer.Option(..., "--question", help="Question to answer from the local run."),
    max_results: int = typer.Option(5, "--max-results", help="Maximum PubMed abstracts to fetch."),
    data_dir: Path = typer.Option(Path("data/local"), "--data-dir", help="Local data directory."),
    pubmed_email: str | None = typer.Option(None, "--pubmed-email", help="NCBI contact email."),
    demo_response_json: Path | None = typer.Option(
        None,
        "--demo-response-json",
        help="Path to a JSON file used as deterministic extraction output for every chunk.",
    ),
) -> None:
    settings = Settings(data_dir=data_dir, pubmed_email=pubmed_email, max_pubmed_results=max_results)
    client = PubMedClient(
        email=settings.pubmed_email,
        tool=settings.pubmed_tool,
        api_key=settings.ncbi_api_key,
    )
    pmids = client.search(query, max_results=max_results)
    papers = [paper for paper in client.fetch(pmids, source_query=query) if paper.abstract]
    if demo_response_json is None:
        raise typer.BadParameter("Provide --demo-response-json until a real LLM adapter is configured.")
    llm = StaticLLMClient(demo_response_json.read_text(encoding="utf-8"), model=settings.extraction_model)
    workflow = GraphRAGWorkflow(data_dir=settings.data_dir, prompt_path=settings.prompt_path, llm=llm)
    result = workflow.run(WorkflowInputs(query=query, question=question, papers=papers))
    console.print(result.answer.direct_answer if result.answer else "No answer generated.")
    console.print(json.dumps(result.audit_report, indent=2, sort_keys=True))


if __name__ == "__main__":
    app()
