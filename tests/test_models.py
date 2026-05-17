import pytest
from pydantic import ValidationError

from autokg.models import EvidenceChunk, ExtractedTriplet, Paper, RawExtraction


def valid_triplet_kwargs() -> dict[str, str]:
    return {
        "source": "Faecalibacterium prausnitzii",
        "source_identifier": "NA",
        "source_type": "bacterial species",
        "source_category": "Microbial Species",
        "source_extracted_definition": "NA",
        "source_generated_definition": "Faecalibacterium prausnitzii is a gut-associated bacterial species.",
        "relationship": "reduced abundance is associated with",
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


def test_paper_requires_pmid_and_abstract():
    paper = Paper(
        pmid="123",
        title="Gut microbiome study",
        abstract="Butyrate is associated with intestinal inflammation.",
        journal="Example Journal",
        publication_year=2024,
        authors=["A. Author"],
        doi="10.1000/example",
        mesh_terms=["Gastrointestinal Microbiome"],
        source_query="gut microbiome butyrate",
    )

    assert paper.pmid == "123"
    assert paper.mesh_terms == ["Gastrointestinal Microbiome"]


def test_evidence_chunk_has_stable_fields():
    chunk = EvidenceChunk(
        evidence_id="ev_abc",
        pmid="123",
        chunk_index=0,
        text="Butyrate inhibits NF-κB signaling.",
        section="abstract",
        char_start=0,
        char_end=34,
    )

    assert chunk.embedding_id is None
    assert chunk.section == "abstract"


def test_triplet_accepts_prompt_categories_and_labels():
    triplet = ExtractedTriplet(**valid_triplet_kwargs())

    assert triplet.source_category == "Microbial Species"
    assert triplet.relationship_label == "[Association / Interaction / Binding]"


def test_triplet_rejects_unknown_category():
    kwargs = valid_triplet_kwargs()
    kwargs["source_category"] = "Bacteria"

    with pytest.raises(ValidationError):
        ExtractedTriplet(**kwargs)


def test_triplet_enforces_definition_mutual_exclusivity():
    kwargs = valid_triplet_kwargs()
    kwargs["source_extracted_definition"] = "F. prausnitzii was described in the abstract."
    kwargs["source_generated_definition"] = "Generated definition should not coexist."

    with pytest.raises(ValidationError):
        ExtractedTriplet(**kwargs)


def test_non_gene_identifier_must_be_na():
    kwargs = valid_triplet_kwargs()
    kwargs["target_category"] = "Disease"
    kwargs["target_identifier"] = "CD"

    with pytest.raises(ValidationError):
        ExtractedTriplet(**kwargs)


def test_raw_extraction_accepts_provider_metadata():
    raw = RawExtraction(
        raw_extraction_id="raw_1",
        evidence_id="ev_1",
        pmid="123",
        model="claude-opus-4-7",
        prompt_version="local-file",
        raw_json="[]",
        parse_status="not_parsed",
        schema_status="not_validated",
        provider="anthropic",
        input_tokens=100,
        output_tokens=20,
        latency_ms=1234,
        error_summary=None,
    )

    assert raw.provider == "anthropic"
    assert raw.input_tokens == 100
    assert raw.output_tokens == 20
    assert raw.latency_ms == 1234
