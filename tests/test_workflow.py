import json
from pathlib import Path

from autokg.llm import StaticLLMClient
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
