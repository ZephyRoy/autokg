import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from autokg.llm import LLMProviderError, StaticLLMClient
from autokg.models import Paper
from autokg.workflow import GraphRAGWorkflow, WorkflowInputs


def valid_payload() -> list[dict[str, str]]:
    return [
        {
            "source": "butyrate",
            "source_identifier": "NA",
            "source_type": "short-chain fatty acid",
            "source_category": "Metabolite",
            "source_extracted_definition": "NA",
            "source_generated_definition": "Butyrate is a microbial short-chain fatty acid.",
            "relationship": "is associated with",
            "relationship_label": "[Association / Interaction / Binding]",
            "target": "Crohn’s disease",
            "target_identifier": "NA",
            "target_type": "inflammatory bowel disease",
            "target_category": "Disease",
            "target_extracted_definition": "NA",
            "target_generated_definition": "Crohn’s disease is a chronic inflammatory bowel disease.",
            "species": "Homo sapiens",
            "basis": "16S rRNA sequencing",
            "experimental_context": "in vivo::human_cohort (Homo sapiens)",
            "extracted_associated_biological_pathway_or_mechanism": "NA",
            "generated_associated_biological_pathway_or_mechanism": "immune response",
        }
    ]


def test_workflow_ingests_extracts_indexes_and_answers(tmp_path):
    paper = Paper(
        pmid="123",
        title="Butyrate and Crohn",
        abstract="Butyrate is associated with Crohn’s disease.",
        source_query="butyrate Crohn",
    )
    workflow = GraphRAGWorkflow(
        data_dir=tmp_path,
        prompt_path=Path("extraction_prompt.md"),
        llm=StaticLLMClient(json.dumps(valid_payload()), model="fake"),
    )

    result = workflow.run(
        WorkflowInputs(
            query="butyrate Crohn",
            question="What is associated with Crohn’s disease?",
            papers=[paper],
        )
    )

    assert result.answer is not None
    assert "PMID 123" in result.answer.direct_answer
    assert result.audit_report["papers"] == 1
    assert result.audit_report["kg_edges"] == 1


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


def test_workflow_dry_run_with_zero_max_chunks_skips_llm_and_reports_zero_chunks(tmp_path):
    paper = Paper(pmid="123", title="Title", abstract="Butyrate is associated.", source_query="query")
    llm = CountingLLMClient(json.dumps(valid_payload()))
    workflow = GraphRAGWorkflow(tmp_path, Path("extraction_prompt.md"), llm=llm)

    result = workflow.run(
        WorkflowInputs(
            query="query",
            question="Question?",
            papers=[paper],
            dry_run=True,
            max_chunks=0,
        )
    )

    assert llm.prompts == []
    assert result.audit_report["evidence_chunks"] == 0
    assert result.audit_report["raw_extractions"] == 0


def test_workflow_inputs_reject_negative_max_chunks():
    with pytest.raises(ValidationError, match="max_chunks"):
        WorkflowInputs(query="query", question="Question?", papers=[], max_chunks=-1)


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


def test_workflow_handles_empty_papers(tmp_path):
    workflow = GraphRAGWorkflow(
        tmp_path,
        Path("extraction_prompt.md"),
        llm=StaticLLMClient("[]", model="fake"),
    )

    result = workflow.run(
        WorkflowInputs(query="q", question="Question?", papers=[])
    )

    assert result.answer is not None
    assert result.audit_report["papers"] == 0
    assert result.audit_report["evidence_chunks"] == 0
    assert result.audit_report["raw_extractions"] == 0
    assert result.audit_report["kg_edges"] == 0
