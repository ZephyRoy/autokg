import json

import pytest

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


def _make_raw(evidence_id: str) -> RawExtraction:
    return RawExtraction(
        raw_extraction_id="raw_x",
        evidence_id=evidence_id,
        pmid="123",
        model="fake",
        prompt_version="local-file",
        raw_json="[]",
        parse_status="not_parsed",
        schema_status="not_validated",
    )


@pytest.mark.parametrize(
    "bad_id",
    [
        "../escape",
        "dir/escape",
        "with\\backslash",
        "nul\x00char",
    ],
)
def test_write_raw_llm_call_rejects_unsafe_evidence_id(tmp_path, bad_id):
    with pytest.raises(ValueError, match="invalid evidence_id for filename"):
        write_raw_llm_call(
            tmp_path,
            raw=_make_raw(bad_id),
            prompt="p",
            response=LLMResponse(text="[]", provider="static", model="fake"),
        )
