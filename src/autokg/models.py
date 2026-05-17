from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

ENTITY_CATEGORIES = frozenset(
    {
        "Gene / Protein",
        "Genomic / Transcriptomic / Proteomic / Epigenomic Feature / Gene Mutant",
        "Microbial Species",
        "Virus",
        "Taxonomic / Evolutionary / Phylogenetic Group",
        "Complex / Structure / Compartment / Cell / Organ / Organism",
        "Clinical Phenotype / Clinical Trait / Host Condition",
        "Non-Clinical Phenotype",
        "Disease",
        "Treatment / Exposure / Perturbation",
        "Metabolite",
        "Chemical / Cofactor / Ligand",
        "Biological Process / Function",
        "Regulatory / Signaling Mechanism / Metabolic Pathway",
        "Computational / Model / Algorithm / Data / Metric",
        "Method / Assay / Experimental Setup / Parameter / Sample",
        "Ecological / Soil / Aquatic / Climate Context",
        "Epidemiological / Population",
        "Equipment / Device / Material / Instrument",
        "Social / Economic / Policy / Management",
        "Knowledge / Concept / Hypothesis / Theoretical Construct",
        "Property / Measurement / Characterization",
    }
)

RELATIONSHIP_LABELS = frozenset(
    {
        "[Activation / Induction / Causation / Result]",
        "[Repression / Inhibition / Negative Regulation]",
        "[Regulation / Control]",
        "[Expression / Detection / Identification]",
        "[Association / Interaction / Binding]",
        "[Localization / Containment / Composition]",
        "[Requirement / Activity / Function / Participation]",
        "[Encodes / Contains]",
        "[Lacks / Dissimilar]",
        "[Synthesis / Formation]",
        "[Modification / Changes / Alters]",
        "[Treatment / Exposure / Perturbation / Administration]",
        "[Comparison / Evaluation / Benchmarking]",
        "[Definition / Classification / Naming]",
        "[Property / Characterization]",
        "[Hypothesis / Assumption / Proposal]",
        "[Temporal / Sequential Relationship]",
        "[Is / Similarity / Equivalence / Analogy]",
        "[Limitation / Innovation / Improvement / Advancement]",
        "[No Effect / Null Relationship]",
    }
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ReviewStatus(StrEnum):
    AUTO_ACCEPTED = "auto_accepted"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


class DefinitionSource(StrEnum):
    EXTRACTED = "extracted"
    GENERATED = "generated"
    NA = "NA"


class NormalizationStatus(StrEnum):
    LOCAL_EXACT = "local_exact"
    LOCAL_SYNONYM = "local_synonym"
    UNRESOLVED = "unresolved"


class Paper(BaseModel):
    pmid: str
    title: str
    abstract: str
    journal: str | None = None
    publication_year: int | None = None
    authors: list[str] = Field(default_factory=list)
    doi: str | None = None
    mesh_terms: list[str] = Field(default_factory=list)
    source_query: str
    ingested_at: datetime = Field(default_factory=utc_now)


class EvidenceChunk(BaseModel):
    evidence_id: str
    pmid: str
    chunk_index: int
    text: str
    section: str = "abstract"
    char_start: int
    char_end: int
    embedding_id: str | None = None


class ExtractedTriplet(BaseModel):
    source: str
    source_identifier: str
    source_type: str
    source_category: str
    source_extracted_definition: str
    source_generated_definition: str
    relationship: str
    relationship_label: str
    target: str
    target_identifier: str
    target_type: str
    target_category: str
    target_extracted_definition: str
    target_generated_definition: str
    species: str
    basis: str
    experimental_context: str
    extracted_associated_biological_pathway_or_mechanism: str
    generated_associated_biological_pathway_or_mechanism: str

    @field_validator("source_category", "target_category")
    @classmethod
    def validate_category(cls, value: str) -> str:
        if value.startswith("Others:"):
            return value
        if value not in ENTITY_CATEGORIES:
            raise ValueError(f"unknown entity category: {value}")
        return value

    @field_validator("relationship_label")
    @classmethod
    def validate_relationship_label(cls, value: str) -> str:
        if value.startswith("[Others:") and value.endswith("]"):
            return value
        if value not in RELATIONSHIP_LABELS:
            raise ValueError(f"unknown relationship label: {value}")
        return value

    @model_validator(mode="after")
    def validate_prompt_invariants(self) -> "ExtractedTriplet":
        self._validate_definition_pair(
            self.source_extracted_definition,
            self.source_generated_definition,
            "source",
        )
        self._validate_definition_pair(
            self.target_extracted_definition,
            self.target_generated_definition,
            "target",
        )
        self._validate_definition_pair(
            self.extracted_associated_biological_pathway_or_mechanism,
            self.generated_associated_biological_pathway_or_mechanism,
            "pathway_or_mechanism",
        )
        if self.source_category != "Gene / Protein" and self.source_identifier != "NA":
            raise ValueError("source_identifier must be NA unless source_category is Gene / Protein")
        if self.target_category != "Gene / Protein" and self.target_identifier != "NA":
            raise ValueError("target_identifier must be NA unless target_category is Gene / Protein")
        return self

    @staticmethod
    def _validate_definition_pair(extracted: str, generated: str, field_name: str) -> None:
        extracted_has_value = extracted != "NA"
        generated_has_value = generated != "NA"
        if extracted_has_value and generated_has_value:
            raise ValueError(f"{field_name} extracted/generated fields are mutually exclusive")
        if not extracted_has_value and not generated_has_value and field_name != "pathway_or_mechanism":
            return


class RawExtraction(BaseModel):
    raw_extraction_id: str
    evidence_id: str
    pmid: str
    model: str
    prompt_version: str
    raw_json: str
    parse_status: str
    schema_status: str
    provider: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None
    error_summary: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class ValidatedTriplet(BaseModel):
    triplet_id: str
    evidence_id: str
    pmid: str
    triplet: ExtractedTriplet
    repaired: bool = False
    validation_errors: list[str] = Field(default_factory=list)


class KGNode(BaseModel):
    node_id: str
    canonical_name: str
    category: str
    entity_type: str
    identifier: str
    definition: str
    definition_source: DefinitionSource
    normalization_status: NormalizationStatus
    external_curie: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class KGEdge(BaseModel):
    edge_id: str
    subject_id: str
    predicate_label: str
    predicate_text: str
    object_id: str
    evidence_id: str
    pmid: str
    species: str
    basis: str
    experimental_context: str
    pathway_or_mechanism: str
    review_status: ReviewStatus
    confidence_flags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class EdgeProvenance(BaseModel):
    edge_id: str
    evidence_id: str
    source_text: str
    extraction_span_or_sentence: str
    review_notes: str | None = None


class RetrievalHit(BaseModel):
    evidence_id: str
    pmid: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class Answer(BaseModel):
    question: str
    direct_answer: str
    evidence: list[RetrievalHit]
    review_notes: list[str] = Field(default_factory=list)
