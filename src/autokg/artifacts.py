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


def _validate_evidence_id_for_filename(evidence_id: str) -> None:
    """Raise ValueError if evidence_id contains characters that could escape raw_dir."""
    if (
        "/" in evidence_id
        or "\\" in evidence_id
        or ".." in evidence_id
        or "\x00" in evidence_id
        or Path(evidence_id).name != evidence_id
    ):
        raise ValueError("invalid evidence_id for filename")


def write_raw_llm_call(
    raw_dir: Path,
    *,
    raw: RawExtraction,
    prompt: str,
    response: LLMResponse | None,
) -> dict[str, Path]:
    _validate_evidence_id_for_filename(raw.evidence_id)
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
