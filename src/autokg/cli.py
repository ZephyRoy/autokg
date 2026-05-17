from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console

from autokg import __version__
from autokg.config import Settings
from autokg.llm import StaticLLMClient
from autokg.pubmed import PubMedClient
from autokg.workflow import GraphRAGWorkflow, WorkflowInputs

app = typer.Typer(help="Local gut microbiome GraphRAG MVP")
console = Console()


@app.command()
def version() -> None:
    console.print(f"autokg {__version__}")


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
    client = PubMedClient(email=settings.pubmed_email, tool=settings.pubmed_tool)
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
