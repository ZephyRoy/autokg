# Gut Microbiome Agentic GraphRAG MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local-first PubMed abstracts-first gut microbiome GraphRAG MVP that extracts structured biomedical triples, stores a provenance-rich KG, and answers cited RAG questions.

**Architecture:** Use LangGraph as the orchestration layer over small Python modules with clear contracts. Store PubMed abstracts, evidence chunks, raw extractions, KG nodes/edges, and audit data in DuckDB, and store evidence embeddings in a local Chroma collection. Keep every KG edge linked to PMID and evidence snippet provenance.

**Tech Stack:** Python 3.11+, LangGraph, Pydantic v2, DuckDB, Biopython Entrez, ChromaDB, NumPy, Typer, Rich, pytest.

---

## Planning notes

- The current directory is not a git repository. Task 0 initializes a local git repository so later commit steps work.
- Tests must not hit PubMed or any external LLM by default. Use fakes in tests and make network/API use explicit at CLI runtime.
- Keep extraction provider-neutral. The MVP defines an `LLMClient` protocol and includes deterministic fake clients for tests/demo; provider adapters can be added without changing extraction, workflow, or RAG code.
- `extraction_prompt.md` remains the prompt source of truth.

## File structure

Create this structure:

```text
pyproject.toml
src/autokg/__init__.py
src/autokg/config.py
src/autokg/models.py
src/autokg/pubmed.py
src/autokg/evidence.py
src/autokg/llm.py
src/autokg/extraction.py
src/autokg/validation.py
src/autokg/review.py
src/autokg/normalization.py
src/autokg/storage.py
src/autokg/indexing.py
src/autokg/retrieval.py
src/autokg/answering.py
src/autokg/audit.py
src/autokg/workflow.py
src/autokg/cli.py
tests/conftest.py
tests/test_models.py
tests/test_pubmed.py
tests/test_evidence.py
tests/test_storage.py
tests/test_extraction.py
tests/test_validation.py
tests/test_review.py
tests/test_normalization.py
tests/test_indexing.py
tests/test_retrieval_answering.py
tests/test_workflow.py
tests/test_cli.py
```

Responsibilities:

- `config.py`: runtime settings and paths.
- `models.py`: Pydantic data contracts shared by all modules.
- `pubmed.py`: PubMed search/fetch client plus parser.
- `evidence.py`: abstract sentence/chunk creation and stable evidence IDs.
- `llm.py`: provider-neutral LLM protocol and deterministic fake/demo clients.
- `extraction.py`: prompt loading, prompt formatting, and raw extraction execution.
- `validation.py`: JSON parsing, schema validation, and limited repair integration.
- `review.py`: hybrid review status classifier.
- `normalization.py`: local stable node normalization and edge conversion.
- `storage.py`: DuckDB schema, inserts, and reads.
- `indexing.py`: deterministic local embeddings and Chroma evidence index.
- `retrieval.py`: graph-aware retrieval over DuckDB plus Chroma.
- `answering.py`: source-backed answer synthesis.
- `audit.py`: run-level audit report construction.
- `workflow.py`: LangGraph state machine tying all nodes together.
- `cli.py`: local CLI entry points.

---

## Task 0: Project scaffold and local git baseline

**Files:**
- Create: `pyproject.toml`
- Create: `src/autokg/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Initialize git and package directories**

Run:

```bash
git init
mkdir -p src/autokg tests
```

Expected: `Initialized empty Git repository` and the directories exist.

- [ ] **Step 2: Create `pyproject.toml`**

Create `pyproject.toml` with this content:

```toml
[build-system]
requires = ["hatchling>=1.25"]
build-backend = "hatchling.build"

[project]
name = "autokg"
version = "0.1.0"
description = "Local-first agentic GraphRAG for gut microbiome literature."
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
  "biopython>=1.83",
  "chromadb>=0.5.0",
  "duckdb>=1.0.0",
  "langgraph>=0.2.60",
  "numpy>=1.26.0",
  "orjson>=3.10.0",
  "pydantic>=2.7.0",
  "rich>=13.7.0",
  "typer>=0.12.0",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.2.0",
  "pytest-cov>=5.0.0",
]

[project.scripts]
autokg = "autokg.cli:app"

[tool.pytest.ini_options]
addopts = "-q"
testpaths = ["tests"]
pythonpath = ["src"]

[tool.ruff]
line-length = 100
```

- [ ] **Step 3: Create package marker**

Create `src/autokg/__init__.py` with this content:

```python
"""Local-first agentic GraphRAG for gut microbiome literature."""

__all__ = ["__version__"]
__version__ = "0.1.0"
```

- [ ] **Step 4: Create shared pytest fixtures**

Create `tests/conftest.py` with this content:

```python
from pathlib import Path

import pytest


@pytest.fixture
def fixture_dir() -> Path:
    return Path(__file__).parent / "fixtures"
```

- [ ] **Step 5: Install editable dev dependencies**

Run:

```bash
python -m pip install -e '.[dev]'
```

Expected: command exits with status 0 and package `autokg` is importable.

- [ ] **Step 6: Run empty test suite**

Run:

```bash
pytest -q
```

Expected: pytest exits successfully with no collected tests or with only collection output.

- [ ] **Step 7: Commit scaffold**

Run:

```bash
git add pyproject.toml src/autokg/__init__.py tests/conftest.py
git commit -m "chore: initialize GraphRAG Python project"
```

Expected: commit succeeds.

---

## Task 1: Shared data models and extraction constants

**Files:**
- Create: `src/autokg/models.py`
- Create: `tests/test_models.py`

- [ ] **Step 1: Write failing model tests**

Create `tests/test_models.py` with this content:

```python
import pytest
from pydantic import ValidationError

from autokg.models import EvidenceChunk, ExtractedTriplet, Paper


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
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_models.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.models'`.

- [ ] **Step 3: Implement models**

Create `src/autokg/models.py` with this content:

```python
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
```

- [ ] **Step 4: Run model tests**

Run:

```bash
pytest tests/test_models.py -q
```

Expected: `6 passed`.

- [ ] **Step 5: Commit models**

Run:

```bash
git add src/autokg/models.py tests/test_models.py
git commit -m "feat: add shared GraphRAG data models"
```

Expected: commit succeeds.

---

## Task 2: Runtime configuration

**Files:**
- Create: `src/autokg/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write failing config tests**

Create `tests/test_config.py` with this content:

```python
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
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_config.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.config'`.

- [ ] **Step 3: Implement settings**

Create `src/autokg/config.py` with this content:

```python
from pathlib import Path

from pydantic import BaseModel, Field


class Settings(BaseModel):
    data_dir: Path = Field(default=Path("data/local"))
    prompt_path: Path = Field(default=Path("extraction_prompt.md"))
    pubmed_email: str | None = None
    pubmed_tool: str = "autokg"
    extraction_model: str = "demo-extractor"
    answer_model: str = "template-answerer"
    max_pubmed_results: int = 20

    @property
    def duckdb_path(self) -> Path:
        return self.data_dir / "autokg.duckdb"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"
```

- [ ] **Step 4: Run config tests**

Run:

```bash
pytest tests/test_config.py -q
```

Expected: `2 passed`.

- [ ] **Step 5: Commit config**

Run:

```bash
git add src/autokg/config.py tests/test_config.py
git commit -m "feat: add local runtime settings"
```

Expected: commit succeeds.

---

## Task 3: PubMed search and metadata parsing

**Files:**
- Create: `src/autokg/pubmed.py`
- Create: `tests/test_pubmed.py`

- [ ] **Step 1: Write failing PubMed parser tests**

Create `tests/test_pubmed.py` with this content:

```python
from autokg.pubmed import article_to_paper


def test_article_to_paper_extracts_metadata():
    article = {
        "MedlineCitation": {
            "PMID": "12345",
            "Article": {
                "ArticleTitle": "Gut microbiome and butyrate",
                "Abstract": {"AbstractText": ["Butyrate is associated with intestinal inflammation."]},
                "Journal": {
                    "Title": "Microbiome Example",
                    "JournalIssue": {"PubDate": {"Year": "2024"}},
                },
                "AuthorList": [
                    {"LastName": "Smith", "ForeName": "Alex"},
                    {"CollectiveName": "Microbiome Consortium"},
                ],
                "ELocationID": ["10.1000/example"],
            },
            "MeshHeadingList": [
                {"DescriptorName": "Gastrointestinal Microbiome"},
            ],
        }
    }

    paper = article_to_paper(article, source_query="gut microbiome")

    assert paper.pmid == "12345"
    assert paper.title == "Gut microbiome and butyrate"
    assert paper.abstract == "Butyrate is associated with intestinal inflammation."
    assert paper.journal == "Microbiome Example"
    assert paper.publication_year == 2024
    assert paper.authors == ["Alex Smith", "Microbiome Consortium"]
    assert paper.doi == "10.1000/example"
    assert paper.mesh_terms == ["Gastrointestinal Microbiome"]


def test_article_to_paper_handles_missing_abstract():
    article = {
        "MedlineCitation": {
            "PMID": "12345",
            "Article": {
                "ArticleTitle": "Title only",
                "Journal": {"Title": "Journal"},
            },
        }
    }

    paper = article_to_paper(article, source_query="query")

    assert paper.abstract == ""
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_pubmed.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.pubmed'`.

- [ ] **Step 3: Implement PubMed client and parser**

Create `src/autokg/pubmed.py` with this content:

```python
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from Bio import Entrez

from autokg.models import Paper


def _stringify(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _extract_abstract(article_data: dict[str, Any]) -> str:
    abstract = article_data.get("Abstract", {})
    parts = abstract.get("AbstractText", []) if isinstance(abstract, dict) else []
    return " ".join(_stringify(part) for part in parts if _stringify(part))


def _extract_year(article_data: dict[str, Any]) -> int | None:
    journal = article_data.get("Journal", {})
    issue = journal.get("JournalIssue", {}) if isinstance(journal, dict) else {}
    pub_date = issue.get("PubDate", {}) if isinstance(issue, dict) else {}
    year = pub_date.get("Year") if isinstance(pub_date, dict) else None
    if year and str(year).isdigit():
        return int(year)
    return None


def _extract_authors(article_data: dict[str, Any]) -> list[str]:
    authors: list[str] = []
    for item in article_data.get("AuthorList", []) or []:
        if "CollectiveName" in item:
            authors.append(_stringify(item["CollectiveName"]))
        else:
            fore = _stringify(item.get("ForeName"))
            last = _stringify(item.get("LastName"))
            name = " ".join(part for part in [fore, last] if part)
            if name:
                authors.append(name)
    return authors


def _extract_doi(article_data: dict[str, Any]) -> str | None:
    for value in article_data.get("ELocationID", []) or []:
        text = _stringify(value)
        if text.startswith("10."):
            return text
    return None


def _extract_mesh(citation: dict[str, Any]) -> list[str]:
    terms: list[str] = []
    for heading in citation.get("MeshHeadingList", []) or []:
        descriptor = heading.get("DescriptorName")
        text = _stringify(descriptor)
        if text:
            terms.append(text)
    return terms


def article_to_paper(article: dict[str, Any], source_query: str) -> Paper:
    citation = article.get("MedlineCitation", {})
    article_data = citation.get("Article", {})
    journal = article_data.get("Journal", {}) if isinstance(article_data, dict) else {}
    return Paper(
        pmid=_stringify(citation.get("PMID")),
        title=_stringify(article_data.get("ArticleTitle")),
        abstract=_extract_abstract(article_data),
        journal=_stringify(journal.get("Title")) if isinstance(journal, dict) else None,
        publication_year=_extract_year(article_data),
        authors=_extract_authors(article_data),
        doi=_extract_doi(article_data),
        mesh_terms=_extract_mesh(citation),
        source_query=source_query,
    )


class PubMedClient:
    def __init__(self, email: str | None, tool: str = "autokg") -> None:
        Entrez.email = email
        Entrez.tool = tool

    def search(self, query: str, max_results: int) -> list[str]:
        with Entrez.esearch(db="pubmed", term=query, retmax=max_results, sort="relevance") as handle:
            record = Entrez.read(handle)
        return [str(pmid) for pmid in record.get("IdList", [])]

    def fetch(self, pmids: Iterable[str], source_query: str) -> list[Paper]:
        pmid_list = list(pmids)
        if not pmid_list:
            return []
        with Entrez.efetch(db="pubmed", id=",".join(pmid_list), retmode="xml") as handle:
            record = Entrez.read(handle)
        return [article_to_paper(article, source_query) for article in record.get("PubmedArticle", [])]
```

- [ ] **Step 4: Run PubMed tests**

Run:

```bash
pytest tests/test_pubmed.py -q
```

Expected: `2 passed`.

- [ ] **Step 5: Commit PubMed module**

Run:

```bash
git add src/autokg/pubmed.py tests/test_pubmed.py
git commit -m "feat: add PubMed metadata parser"
```

Expected: commit succeeds.

---

## Task 4: Abstract evidence chunking

**Files:**
- Create: `src/autokg/evidence.py`
- Create: `tests/test_evidence.py`

- [ ] **Step 1: Write failing chunking tests**

Create `tests/test_evidence.py` with this content:

```python
from autokg.evidence import build_evidence_chunks
from autokg.models import Paper


def test_build_evidence_chunks_splits_abstract_sentences():
    paper = Paper(
        pmid="123",
        title="Butyrate study",
        abstract="Butyrate inhibits NF-κB signaling. Lactobacillus abundance increased.",
        source_query="gut microbiome",
    )

    chunks = build_evidence_chunks(paper)

    assert len(chunks) == 2
    assert chunks[0].pmid == "123"
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == "Butyrate inhibits NF-κB signaling."
    assert chunks[0].section == "abstract"
    assert chunks[0].evidence_id.startswith("ev_")
    assert chunks[1].text == "Lactobacillus abundance increased."


def test_build_evidence_chunks_is_stable_for_same_text():
    paper = Paper(pmid="123", title="Title", abstract="One sentence.", source_query="query")

    first = build_evidence_chunks(paper)[0]
    second = build_evidence_chunks(paper)[0]

    assert first.evidence_id == second.evidence_id
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_evidence.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.evidence'`.

- [ ] **Step 3: Implement chunking**

Create `src/autokg/evidence.py` with this content:

```python
from __future__ import annotations

import hashlib
import re

from autokg.models import EvidenceChunk, Paper

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?](?:\s+|$)|[^.!?]+$")


def _stable_evidence_id(pmid: str, chunk_index: int, text: str) -> str:
    digest = hashlib.blake2b(f"{pmid}|{chunk_index}|{text}".encode(), digest_size=10).hexdigest()
    return f"ev_{digest}"


def _sentence_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for match in _SENTENCE_RE.finditer(text):
        sentence = match.group(0).strip()
        if sentence:
            spans.append((match.start(), match.end(), sentence))
    return spans


def build_evidence_chunks(paper: Paper) -> list[EvidenceChunk]:
    chunks: list[EvidenceChunk] = []
    for index, (start, end, sentence) in enumerate(_sentence_spans(paper.abstract)):
        chunks.append(
            EvidenceChunk(
                evidence_id=_stable_evidence_id(paper.pmid, index, sentence),
                pmid=paper.pmid,
                chunk_index=index,
                text=sentence,
                section="abstract",
                char_start=start,
                char_end=end,
            )
        )
    return chunks
```

- [ ] **Step 4: Run evidence tests**

Run:

```bash
pytest tests/test_evidence.py -q
```

Expected: `2 passed`.

- [ ] **Step 5: Commit evidence builder**

Run:

```bash
git add src/autokg/evidence.py tests/test_evidence.py
git commit -m "feat: add abstract evidence chunking"
```

Expected: commit succeeds.

---

## Task 5: DuckDB storage schema and repository

**Files:**
- Create: `src/autokg/storage.py`
- Create: `tests/test_storage.py`

- [ ] **Step 1: Write failing storage tests**

Create `tests/test_storage.py` with this content:

```python
from autokg.models import EvidenceChunk, Paper
from autokg.storage import DuckDBRepository


def test_repository_stores_papers_and_chunks(tmp_path):
    repo = DuckDBRepository(tmp_path / "test.duckdb")
    repo.initialize()
    paper = Paper(pmid="123", title="Title", abstract="Abstract text.", source_query="query")
    chunk = EvidenceChunk(
        evidence_id="ev_1",
        pmid="123",
        chunk_index=0,
        text="Abstract text.",
        section="abstract",
        char_start=0,
        char_end=14,
    )

    repo.upsert_papers([paper])
    repo.upsert_evidence_chunks([chunk])

    assert repo.count("papers") == 1
    assert repo.count("evidence_chunks") == 1
    assert repo.get_evidence_text("ev_1") == "Abstract text."
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_storage.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.storage'`.

- [ ] **Step 3: Implement DuckDB repository**

Create `src/autokg/storage.py` with this content:

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import duckdb

from autokg.models import EdgeProvenance, EvidenceChunk, KGEdge, KGNode, Paper, RawExtraction


class DuckDBRepository:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.path))

    def initialize(self) -> None:
        with self.connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    pmid TEXT PRIMARY KEY,
                    title TEXT,
                    abstract TEXT,
                    journal TEXT,
                    publication_year INTEGER,
                    authors JSON,
                    doi TEXT,
                    mesh_terms JSON,
                    source_query TEXT,
                    ingested_at TIMESTAMP
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS evidence_chunks (
                    evidence_id TEXT PRIMARY KEY,
                    pmid TEXT,
                    chunk_index INTEGER,
                    text TEXT,
                    section TEXT,
                    char_start INTEGER,
                    char_end INTEGER,
                    embedding_id TEXT
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS raw_extractions (
                    raw_extraction_id TEXT PRIMARY KEY,
                    evidence_id TEXT,
                    pmid TEXT,
                    model TEXT,
                    prompt_version TEXT,
                    raw_json TEXT,
                    parse_status TEXT,
                    schema_status TEXT,
                    created_at TIMESTAMP
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS kg_nodes (
                    node_id TEXT PRIMARY KEY,
                    canonical_name TEXT,
                    category TEXT,
                    entity_type TEXT,
                    identifier TEXT,
                    definition TEXT,
                    definition_source TEXT,
                    normalization_status TEXT,
                    external_curie TEXT,
                    created_at TIMESTAMP
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS kg_edges (
                    edge_id TEXT PRIMARY KEY,
                    subject_id TEXT,
                    predicate_label TEXT,
                    predicate_text TEXT,
                    object_id TEXT,
                    evidence_id TEXT,
                    pmid TEXT,
                    species TEXT,
                    basis TEXT,
                    experimental_context TEXT,
                    pathway_or_mechanism TEXT,
                    review_status TEXT,
                    confidence_flags JSON,
                    created_at TIMESTAMP
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS edge_provenance (
                    edge_id TEXT,
                    evidence_id TEXT,
                    source_text TEXT,
                    extraction_span_or_sentence TEXT,
                    review_notes TEXT,
                    PRIMARY KEY (edge_id, evidence_id)
                )
                """
            )

    def count(self, table: str) -> int:
        allowed = {
            "papers",
            "evidence_chunks",
            "raw_extractions",
            "kg_nodes",
            "kg_edges",
            "edge_provenance",
        }
        if table not in allowed:
            raise ValueError(f"unknown table: {table}")
        with self.connect() as con:
            return int(con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

    def upsert_papers(self, papers: Iterable[Paper]) -> None:
        rows = [
            (
                p.pmid,
                p.title,
                p.abstract,
                p.journal,
                p.publication_year,
                json.dumps(p.authors),
                p.doi,
                json.dumps(p.mesh_terms),
                p.source_query,
                p.ingested_at,
            )
            for p in papers
        ]
        with self.connect() as con:
            con.executemany(
                """
                INSERT OR REPLACE INTO papers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def upsert_evidence_chunks(self, chunks: Iterable[EvidenceChunk]) -> None:
        rows = [
            (
                c.evidence_id,
                c.pmid,
                c.chunk_index,
                c.text,
                c.section,
                c.char_start,
                c.char_end,
                c.embedding_id,
            )
            for c in chunks
        ]
        with self.connect() as con:
            con.executemany("INSERT OR REPLACE INTO evidence_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def insert_raw_extractions(self, extractions: Iterable[RawExtraction]) -> None:
        rows = [
            (
                e.raw_extraction_id,
                e.evidence_id,
                e.pmid,
                e.model,
                e.prompt_version,
                e.raw_json,
                e.parse_status,
                e.schema_status,
                e.created_at,
            )
            for e in extractions
        ]
        with self.connect() as con:
            con.executemany("INSERT OR REPLACE INTO raw_extractions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def upsert_nodes(self, nodes: Iterable[KGNode]) -> None:
        rows = [
            (
                n.node_id,
                n.canonical_name,
                n.category,
                n.entity_type,
                n.identifier,
                n.definition,
                n.definition_source.value,
                n.normalization_status.value,
                n.external_curie,
                n.created_at,
            )
            for n in nodes
        ]
        with self.connect() as con:
            con.executemany("INSERT OR REPLACE INTO kg_nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def upsert_edges(self, edges: Iterable[KGEdge]) -> None:
        rows = [
            (
                e.edge_id,
                e.subject_id,
                e.predicate_label,
                e.predicate_text,
                e.object_id,
                e.evidence_id,
                e.pmid,
                e.species,
                e.basis,
                e.experimental_context,
                e.pathway_or_mechanism,
                e.review_status.value,
                json.dumps(e.confidence_flags),
                e.created_at,
            )
            for e in edges
        ]
        with self.connect() as con:
            con.executemany("INSERT OR REPLACE INTO kg_edges VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def upsert_edge_provenance(self, provenance: Iterable[EdgeProvenance]) -> None:
        rows = [
            (p.edge_id, p.evidence_id, p.source_text, p.extraction_span_or_sentence, p.review_notes)
            for p in provenance
        ]
        with self.connect() as con:
            con.executemany("INSERT OR REPLACE INTO edge_provenance VALUES (?, ?, ?, ?, ?)", rows)

    def get_evidence_text(self, evidence_id: str) -> str | None:
        with self.connect() as con:
            row = con.execute(
                "SELECT text FROM evidence_chunks WHERE evidence_id = ?",
                [evidence_id],
            ).fetchone()
        return str(row[0]) if row else None
```

- [ ] **Step 4: Run storage tests**

Run:

```bash
pytest tests/test_storage.py -q
```

Expected: `1 passed`.

- [ ] **Step 5: Commit storage**

Run:

```bash
git add src/autokg/storage.py tests/test_storage.py
git commit -m "feat: add DuckDB persistence layer"
```

Expected: commit succeeds.

---

## Task 6: Prompt loading and extraction runner

**Files:**
- Create: `src/autokg/llm.py`
- Create: `src/autokg/extraction.py`
- Create: `tests/test_extraction.py`

- [ ] **Step 1: Write failing extraction tests**

Create `tests/test_extraction.py` with this content:

```python
from pathlib import Path

from autokg.evidence import build_evidence_chunks
from autokg.extraction import ExtractionRunner, load_prompt_template
from autokg.llm import StaticLLMClient
from autokg.models import Paper


def test_load_prompt_template_contains_text_placeholder():
    prompt = load_prompt_template(Path("extraction_prompt.md"))

    assert "{TEXT}" in prompt
    assert "Return **only valid JSON**" in prompt


def test_extraction_runner_records_raw_json():
    paper = Paper(
        pmid="123",
        title="Title",
        abstract="Butyrate inhibits NF-κB signaling.",
        source_query="query",
    )
    chunk = build_evidence_chunks(paper)[0]
    llm = StaticLLMClient('[{"source":"butyrate"}]', model="fake-extractor")
    runner = ExtractionRunner(prompt_path=Path("extraction_prompt.md"), llm=llm, prompt_version="test")

    raw = runner.extract(chunk)

    assert raw.evidence_id == chunk.evidence_id
    assert raw.pmid == "123"
    assert raw.model == "fake-extractor"
    assert raw.prompt_version == "test"
    assert raw.raw_json == '[{"source":"butyrate"}]'
    assert raw.parse_status == "not_parsed"
    assert "Butyrate inhibits NF-κB signaling." in llm.prompts[0]
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_extraction.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.extraction'`.

- [ ] **Step 3: Implement LLM protocol and static client**

Create `src/autokg/llm.py` with this content:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class LLMClient(Protocol):
    model: str

    def complete(self, prompt: str) -> str:
        raise NotImplementedError


@dataclass
class StaticLLMClient:
    response: str
    model: str = "static-llm"
    prompts: list[str] = field(default_factory=list)

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response
```

- [ ] **Step 4: Implement extraction runner**

Create `src/autokg/extraction.py` with this content:

```python
from __future__ import annotations

import hashlib
from pathlib import Path

from autokg.llm import LLMClient
from autokg.models import EvidenceChunk, RawExtraction


def load_prompt_template(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _raw_extraction_id(evidence_id: str, model: str, prompt_version: str) -> str:
    digest = hashlib.blake2b(f"{evidence_id}|{model}|{prompt_version}".encode(), digest_size=10).hexdigest()
    return f"raw_{digest}"


class ExtractionRunner:
    def __init__(self, prompt_path: Path, llm: LLMClient, prompt_version: str) -> None:
        self.prompt_path = prompt_path
        self.llm = llm
        self.prompt_version = prompt_version
        self.prompt_template = load_prompt_template(prompt_path)

    def extract(self, chunk: EvidenceChunk) -> RawExtraction:
        prompt = self.prompt_template.replace("{TEXT}", chunk.text)
        raw_json = self.llm.complete(prompt)
        return RawExtraction(
            raw_extraction_id=_raw_extraction_id(chunk.evidence_id, self.llm.model, self.prompt_version),
            evidence_id=chunk.evidence_id,
            pmid=chunk.pmid,
            model=self.llm.model,
            prompt_version=self.prompt_version,
            raw_json=raw_json,
            parse_status="not_parsed",
            schema_status="not_validated",
        )
```

- [ ] **Step 5: Run extraction tests**

Run:

```bash
pytest tests/test_extraction.py -q
```

Expected: `2 passed`.

- [ ] **Step 6: Commit extraction runner**

Run:

```bash
git add src/autokg/llm.py src/autokg/extraction.py tests/test_extraction.py
git commit -m "feat: add prompt-based extraction runner"
```

Expected: commit succeeds.

---

## Task 7: Extraction JSON validation and limited repair

**Files:**
- Create: `src/autokg/validation.py`
- Create: `tests/test_validation.py`

- [ ] **Step 1: Write failing validation tests**

Create `tests/test_validation.py` with this content:

```python
import json

from autokg.models import RawExtraction
from autokg.validation import validate_raw_extraction


def raw_extraction(raw_json: str) -> RawExtraction:
    return RawExtraction(
        raw_extraction_id="raw_1",
        evidence_id="ev_1",
        pmid="123",
        model="fake",
        prompt_version="v1",
        raw_json=raw_json,
        parse_status="not_parsed",
        schema_status="not_validated",
    )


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


def test_validate_raw_extraction_accepts_valid_triplet_array():
    result = validate_raw_extraction(raw_extraction(json.dumps(valid_payload())))

    assert len(result.validated) == 1
    assert result.parse_status == "parsed"
    assert result.schema_status == "valid"
    assert result.errors == []


def test_validate_raw_extraction_rejects_invalid_json():
    result = validate_raw_extraction(raw_extraction("not json"))

    assert result.validated == []
    assert result.parse_status == "parse_failed"
    assert result.schema_status == "not_validated"
    assert result.errors


def test_validate_raw_extraction_records_schema_errors():
    payload = valid_payload()
    payload[0]["relationship_label"] = "Association"

    result = validate_raw_extraction(raw_extraction(json.dumps(payload)))

    assert result.validated == []
    assert result.parse_status == "parsed"
    assert result.schema_status == "invalid"
    assert "relationship_label" in result.errors[0]
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_validation.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.validation'`.

- [ ] **Step 3: Implement validator**

Create `src/autokg/validation.py` with this content:

```python
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import orjson
from pydantic import ValidationError

from autokg.models import ExtractedTriplet, RawExtraction, ValidatedTriplet


@dataclass
class ValidationResult:
    raw_extraction: RawExtraction
    validated: list[ValidatedTriplet] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    parse_status: str = "not_parsed"
    schema_status: str = "not_validated"
    repaired: bool = False


def _triplet_id(evidence_id: str, index: int, triplet: ExtractedTriplet) -> str:
    payload = f"{evidence_id}|{index}|{triplet.source}|{triplet.relationship}|{triplet.target}"
    digest = hashlib.blake2b(payload.encode(), digest_size=10).hexdigest()
    return f"tri_{digest}"


def _loads_json_array(raw_json: str) -> list[Any]:
    loaded = orjson.loads(raw_json)
    if not isinstance(loaded, list):
        raise ValueError("extraction output must be a JSON array")
    return loaded


def validate_raw_extraction(raw: RawExtraction) -> ValidationResult:
    result = ValidationResult(raw_extraction=raw)
    try:
        items = _loads_json_array(raw.raw_json)
    except Exception as exc:
        result.parse_status = "parse_failed"
        result.schema_status = "not_validated"
        result.errors.append(str(exc))
        return result

    result.parse_status = "parsed"
    for index, item in enumerate(items):
        try:
            triplet = ExtractedTriplet.model_validate(item)
        except ValidationError as exc:
            result.errors.append(str(exc))
            continue
        result.validated.append(
            ValidatedTriplet(
                triplet_id=_triplet_id(raw.evidence_id, index, triplet),
                evidence_id=raw.evidence_id,
                pmid=raw.pmid,
                triplet=triplet,
                repaired=False,
            )
        )
    result.schema_status = "valid" if result.validated and not result.errors else "invalid"
    return result
```

- [ ] **Step 4: Run validation tests**

Run:

```bash
pytest tests/test_validation.py -q
```

Expected: `3 passed`.

- [ ] **Step 5: Commit validation**

Run:

```bash
git add src/autokg/validation.py tests/test_validation.py
git commit -m "feat: validate extracted biomedical triples"
```

Expected: commit succeeds.

---

## Task 8: Hybrid review status classifier

**Files:**
- Create: `src/autokg/review.py`
- Create: `tests/test_review.py`

- [ ] **Step 1: Write failing review tests**

Create `tests/test_review.py` with this content:

```python
from autokg.models import ExtractedTriplet, ReviewStatus, ValidatedTriplet
from autokg.review import classify_review_status


def make_triplet(**overrides: str) -> ValidatedTriplet:
    payload = {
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
    payload.update(overrides)
    return ValidatedTriplet(
        triplet_id="tri_1",
        evidence_id="ev_1",
        pmid="123",
        triplet=ExtractedTriplet(**payload),
    )


def test_association_triplet_is_auto_accepted():
    decision = classify_review_status(make_triplet())

    assert decision.status == ReviewStatus.AUTO_ACCEPTED
    assert decision.flags == []


def test_treatment_causality_needs_review():
    decision = classify_review_status(
        make_triplet(
            relationship="treatment reduces",
            relationship_label="[Treatment / Exposure / Perturbation / Administration]",
        )
    )

    assert decision.status == ReviewStatus.NEEDS_REVIEW
    assert "disease_or_treatment_causality" in decision.flags


def test_hypothesis_needs_review():
    decision = classify_review_status(
        make_triplet(
            relationship="may reduce",
            relationship_label="[Hypothesis / Assumption / Proposal]",
        )
    )

    assert decision.status == ReviewStatus.NEEDS_REVIEW
    assert "speculative_or_hedged" in decision.flags
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_review.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.review'`.

- [ ] **Step 3: Implement review classifier**

Create `src/autokg/review.py` with this content:

```python
from __future__ import annotations

from dataclasses import dataclass, field

from autokg.models import ReviewStatus, ValidatedTriplet

_SPECULATIVE_LABEL = "[Hypothesis / Assumption / Proposal]"
_TREATMENT_LABEL = "[Treatment / Exposure / Perturbation / Administration]"
_CAUSAL_LABELS = {
    "[Activation / Induction / Causation / Result]",
    "[Repression / Inhibition / Negative Regulation]",
    "[Treatment / Exposure / Perturbation / Administration]",
}
_DISEASE_OR_TREATMENT_CATEGORIES = {"Disease", "Treatment / Exposure / Perturbation"}


@dataclass
class ReviewDecision:
    triplet_id: str
    status: ReviewStatus
    flags: list[str] = field(default_factory=list)


def classify_review_status(validated: ValidatedTriplet) -> ReviewDecision:
    triplet = validated.triplet
    flags: list[str] = []
    if validated.repaired:
        flags.append("repaired_json")
    if validated.validation_errors:
        flags.append("validation_errors")
    if triplet.relationship_label == _SPECULATIVE_LABEL or any(
        word in triplet.relationship.lower()
        for word in ["may", "might", "could", "suggest", "hypothes", "likely"]
    ):
        flags.append("speculative_or_hedged")
    disease_or_treatment = (
        triplet.source_category in _DISEASE_OR_TREATMENT_CATEGORIES
        or triplet.target_category in _DISEASE_OR_TREATMENT_CATEGORIES
    )
    if disease_or_treatment and triplet.relationship_label in _CAUSAL_LABELS | {_TREATMENT_LABEL}:
        flags.append("disease_or_treatment_causality")
    status = ReviewStatus.NEEDS_REVIEW if flags else ReviewStatus.AUTO_ACCEPTED
    return ReviewDecision(triplet_id=validated.triplet_id, status=status, flags=flags)
```

- [ ] **Step 4: Run review tests**

Run:

```bash
pytest tests/test_review.py -q
```

Expected: `3 passed`.

- [ ] **Step 5: Commit review classifier**

Run:

```bash
git add src/autokg/review.py tests/test_review.py
git commit -m "feat: classify extraction review status"
```

Expected: commit succeeds.

---

## Task 9: Local entity normalization and KG edge construction

**Files:**
- Create: `src/autokg/normalization.py`
- Create: `tests/test_normalization.py`

- [ ] **Step 1: Write failing normalization tests**

Create `tests/test_normalization.py` with this content:

```python
from autokg.models import ExtractedTriplet, ReviewStatus, ValidatedTriplet
from autokg.normalization import LocalNormalizer
from autokg.review import ReviewDecision


def validated_triplet() -> ValidatedTriplet:
    triplet = ExtractedTriplet(
        source="butyrate",
        source_identifier="NA",
        source_type="short-chain fatty acid",
        source_category="Metabolite",
        source_extracted_definition="NA",
        source_generated_definition="Butyrate is a microbial short-chain fatty acid.",
        relationship="is associated with",
        relationship_label="[Association / Interaction / Binding]",
        target="Crohn’s disease",
        target_identifier="NA",
        target_type="inflammatory bowel disease",
        target_category="Disease",
        target_extracted_definition="NA",
        target_generated_definition="Crohn’s disease is a chronic inflammatory bowel disease.",
        species="Homo sapiens",
        basis="16S rRNA sequencing",
        experimental_context="in vivo::human_cohort (Homo sapiens)",
        extracted_associated_biological_pathway_or_mechanism="NA",
        generated_associated_biological_pathway_or_mechanism="immune response",
    )
    return ValidatedTriplet(triplet_id="tri_1", evidence_id="ev_1", pmid="123", triplet=triplet)


def test_normalizer_creates_stable_nodes_and_edge():
    normalizer = LocalNormalizer()
    result = normalizer.normalize(
        [validated_triplet()],
        [ReviewDecision(triplet_id="tri_1", status=ReviewStatus.AUTO_ACCEPTED, flags=[])],
    )

    assert len(result.nodes) == 2
    assert len(result.edges) == 1
    edge = result.edges[0]
    assert edge.edge_id.startswith("edge_")
    assert edge.review_status == ReviewStatus.AUTO_ACCEPTED
    assert edge.pathway_or_mechanism == "immune response"
    assert edge.confidence_flags == []
    assert result.nodes[0].node_id.startswith("node_")


def test_normalizer_reuses_same_node_for_same_name_category():
    normalizer = LocalNormalizer()
    first = validated_triplet()
    second = validated_triplet().model_copy(update={"triplet_id": "tri_2", "evidence_id": "ev_2"})

    result = normalizer.normalize(
        [first, second],
        [
            ReviewDecision(triplet_id="tri_1", status=ReviewStatus.AUTO_ACCEPTED, flags=[]),
            ReviewDecision(triplet_id="tri_2", status=ReviewStatus.AUTO_ACCEPTED, flags=[]),
        ],
    )

    node_ids = {node.node_id for node in result.nodes}
    assert len(node_ids) == 2
    assert len(result.edges) == 2
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_normalization.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.normalization'`.

- [ ] **Step 3: Implement normalizer**

Create `src/autokg/normalization.py` with this content:

```python
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from autokg.models import DefinitionSource, KGEdge, KGNode, NormalizationStatus, ValidatedTriplet
from autokg.review import ReviewDecision


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.blake2b("|".join(parts).encode(), digest_size=10).hexdigest()
    return f"{prefix}_{digest}"


def _canonical_key(name: str, category: str) -> str:
    return f"{name.strip().casefold()}|{category.strip().casefold()}"


def _definition(extracted: str, generated: str) -> tuple[str, DefinitionSource]:
    if extracted != "NA":
        return extracted, DefinitionSource.EXTRACTED
    if generated != "NA":
        return generated, DefinitionSource.GENERATED
    return "NA", DefinitionSource.NA


def _pathway(extracted: str, generated: str) -> str:
    return extracted if extracted != "NA" else generated


@dataclass
class NormalizationResult:
    nodes: list[KGNode] = field(default_factory=list)
    edges: list[KGEdge] = field(default_factory=list)


class LocalNormalizer:
    def normalize(
        self,
        triplets: list[ValidatedTriplet],
        decisions: list[ReviewDecision],
    ) -> NormalizationResult:
        decision_by_id = {decision.triplet_id: decision for decision in decisions}
        nodes_by_key: dict[str, KGNode] = {}
        edges: list[KGEdge] = []
        for validated in triplets:
            triplet = validated.triplet
            source_node = self._node(
                nodes_by_key,
                name=triplet.source,
                category=triplet.source_category,
                entity_type=triplet.source_type,
                identifier=triplet.source_identifier,
                extracted_definition=triplet.source_extracted_definition,
                generated_definition=triplet.source_generated_definition,
            )
            target_node = self._node(
                nodes_by_key,
                name=triplet.target,
                category=triplet.target_category,
                entity_type=triplet.target_type,
                identifier=triplet.target_identifier,
                extracted_definition=triplet.target_extracted_definition,
                generated_definition=triplet.target_generated_definition,
            )
            decision = decision_by_id[validated.triplet_id]
            edges.append(
                KGEdge(
                    edge_id=_stable_id(
                        "edge",
                        validated.evidence_id,
                        source_node.node_id,
                        triplet.relationship,
                        target_node.node_id,
                    ),
                    subject_id=source_node.node_id,
                    predicate_label=triplet.relationship_label,
                    predicate_text=triplet.relationship,
                    object_id=target_node.node_id,
                    evidence_id=validated.evidence_id,
                    pmid=validated.pmid,
                    species=triplet.species,
                    basis=triplet.basis,
                    experimental_context=triplet.experimental_context,
                    pathway_or_mechanism=_pathway(
                        triplet.extracted_associated_biological_pathway_or_mechanism,
                        triplet.generated_associated_biological_pathway_or_mechanism,
                    ),
                    review_status=decision.status,
                    confidence_flags=decision.flags,
                )
            )
        return NormalizationResult(nodes=list(nodes_by_key.values()), edges=edges)

    def _node(
        self,
        nodes_by_key: dict[str, KGNode],
        *,
        name: str,
        category: str,
        entity_type: str,
        identifier: str,
        extracted_definition: str,
        generated_definition: str,
    ) -> KGNode:
        key = _canonical_key(name, category)
        if key in nodes_by_key:
            return nodes_by_key[key]
        definition, definition_source = _definition(extracted_definition, generated_definition)
        node = KGNode(
            node_id=_stable_id("node", key),
            canonical_name=name,
            category=category,
            entity_type=entity_type,
            identifier=identifier,
            definition=definition,
            definition_source=definition_source,
            normalization_status=NormalizationStatus.LOCAL_EXACT,
        )
        nodes_by_key[key] = node
        return node
```

- [ ] **Step 4: Run normalization tests**

Run:

```bash
pytest tests/test_normalization.py -q
```

Expected: `2 passed`.

- [ ] **Step 5: Commit normalization**

Run:

```bash
git add src/autokg/normalization.py tests/test_normalization.py
git commit -m "feat: normalize extracted triples into KG records"
```

Expected: commit succeeds.

---

## Task 10: Local Chroma evidence index

**Files:**
- Create: `src/autokg/indexing.py`
- Create: `tests/test_indexing.py`

- [ ] **Step 1: Write failing indexing tests**

Create `tests/test_indexing.py` with this content:

```python
from autokg.indexing import ChromaEvidenceIndex, HashEmbedder
from autokg.models import EvidenceChunk


def test_hash_embedder_is_deterministic():
    embedder = HashEmbedder(dimensions=16)

    assert embedder.embed("butyrate inflammation") == embedder.embed("butyrate inflammation")
    assert len(embedder.embed("butyrate inflammation")) == 16


def test_chroma_index_returns_relevant_chunk(tmp_path):
    index = ChromaEvidenceIndex(path=tmp_path / "chroma", collection_name="test_chunks")
    chunks = [
        EvidenceChunk(
            evidence_id="ev_butyrate",
            pmid="1",
            chunk_index=0,
            text="Butyrate is associated with Crohn’s disease.",
            section="abstract",
            char_start=0,
            char_end=45,
        ),
        EvidenceChunk(
            evidence_id="ev_other",
            pmid="2",
            chunk_index=0,
            text="Sequencing depth affects rare taxa detection.",
            section="abstract",
            char_start=0,
            char_end=44,
        ),
    ]

    index.add_chunks(chunks)
    hits = index.search("butyrate Crohn", top_k=1)

    assert hits[0].evidence_id == "ev_butyrate"
    assert hits[0].pmid == "1"
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_indexing.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.indexing'`.

- [ ] **Step 3: Implement deterministic embeddings and Chroma index**

Create `src/autokg/indexing.py` with this content:

```python
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import chromadb
import numpy as np

from autokg.models import EvidenceChunk, RetrievalHit

_TOKEN_RE = re.compile(r"[A-Za-z0-9κβα\-]+")


class HashEmbedder:
    def __init__(self, dimensions: int = 64) -> None:
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        tokens = [token.casefold() for token in _TOKEN_RE.findall(text)]
        for token in tokens:
            digest = hashlib.blake2b(token.encode(), digest_size=4).digest()
            index = int.from_bytes(digest, "big") % self.dimensions
            vector[index] += 1.0
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector.astype(float).tolist()


class ChromaEvidenceIndex:
    def __init__(
        self,
        path: Path,
        collection_name: str = "evidence_chunks",
        embedder: HashEmbedder | None = None,
    ) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or HashEmbedder()
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(collection_name)

    def add_chunks(self, chunks: list[EvidenceChunk]) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[chunk.evidence_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=[self.embedder.embed(chunk.text) for chunk in chunks],
            metadatas=[
                {"pmid": chunk.pmid, "section": chunk.section, "chunk_index": chunk.chunk_index}
                for chunk in chunks
            ],
        )

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        result = self.collection.query(
            query_embeddings=[self.embedder.embed(query)],
            n_results=top_k,
        )
        hits: list[RetrievalHit] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        distances = result.get("distances", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        for evidence_id, text, distance, metadata in zip(ids, docs, distances, metadatas, strict=False):
            metadata = metadata or {}
            hits.append(
                RetrievalHit(
                    evidence_id=evidence_id,
                    pmid=str(metadata.get("pmid", "")),
                    text=text,
                    score=1.0 / (1.0 + float(distance)),
                    metadata=dict(metadata),
                )
            )
        return hits
```

- [ ] **Step 4: Run indexing tests**

Run:

```bash
pytest tests/test_indexing.py -q
```

Expected: `2 passed`.

- [ ] **Step 5: Commit indexing**

Run:

```bash
git add src/autokg/indexing.py tests/test_indexing.py
git commit -m "feat: add local evidence vector index"
```

Expected: commit succeeds.

---

## Task 11: Graph-aware retrieval and cited answer generation

**Files:**
- Create: `src/autokg/retrieval.py`
- Create: `src/autokg/answering.py`
- Create: `tests/test_retrieval_answering.py`

- [ ] **Step 1: Write failing retrieval and answering tests**

Create `tests/test_retrieval_answering.py` with this content:

```python
from autokg.answering import TemplateAnswerer
from autokg.indexing import ChromaEvidenceIndex
from autokg.models import EvidenceChunk, RetrievalHit
from autokg.retrieval import GraphRAGRetriever
from autokg.storage import DuckDBRepository


def test_answerer_cites_pmids_and_review_notes():
    answerer = TemplateAnswerer()
    answer = answerer.answer(
        question="What is linked to Crohn’s disease?",
        hits=[
            RetrievalHit(
                evidence_id="ev_1",
                pmid="123",
                text="Butyrate is associated with Crohn’s disease.",
                score=0.9,
                metadata={"review_status": "auto_accepted"},
            )
        ],
    )

    assert "Butyrate is associated with Crohn’s disease" in answer.direct_answer
    assert "PMID 123" in answer.direct_answer
    assert answer.evidence[0].evidence_id == "ev_1"


def test_retriever_combines_vector_hits_with_stored_evidence(tmp_path):
    repo = DuckDBRepository(tmp_path / "test.duckdb")
    repo.initialize()
    index = ChromaEvidenceIndex(path=tmp_path / "chroma", collection_name="retrieval_test")
    chunk = EvidenceChunk(
        evidence_id="ev_1",
        pmid="123",
        chunk_index=0,
        text="Butyrate is associated with Crohn’s disease.",
        section="abstract",
        char_start=0,
        char_end=44,
    )
    repo.upsert_evidence_chunks([chunk])
    index.add_chunks([chunk])

    retriever = GraphRAGRetriever(repo=repo, evidence_index=index)
    hits = retriever.retrieve("butyrate Crohn", top_k=1)

    assert hits[0].evidence_id == "ev_1"
    assert hits[0].pmid == "123"
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_retrieval_answering.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.answering'`.

- [ ] **Step 3: Implement retriever**

Create `src/autokg/retrieval.py` with this content:

```python
from __future__ import annotations

from autokg.indexing import ChromaEvidenceIndex
from autokg.models import RetrievalHit
from autokg.storage import DuckDBRepository


class GraphRAGRetriever:
    def __init__(self, repo: DuckDBRepository, evidence_index: ChromaEvidenceIndex) -> None:
        self.repo = repo
        self.evidence_index = evidence_index

    def retrieve(self, question: str, top_k: int = 5) -> list[RetrievalHit]:
        hits = self.evidence_index.search(question, top_k=top_k)
        enriched: list[RetrievalHit] = []
        with self.repo.connect() as con:
            for hit in hits:
                edge_rows = con.execute(
                    """
                    SELECT review_status, predicate_text, predicate_label
                    FROM kg_edges
                    WHERE evidence_id = ?
                    ORDER BY review_status
                    LIMIT 3
                    """,
                    [hit.evidence_id],
                ).fetchall()
                metadata = dict(hit.metadata)
                if edge_rows:
                    metadata["review_status"] = edge_rows[0][0]
                    metadata["kg_predicates"] = [row[1] for row in edge_rows]
                    metadata["kg_labels"] = [row[2] for row in edge_rows]
                enriched.append(hit.model_copy(update={"metadata": metadata}))
        return enriched
```

- [ ] **Step 4: Implement template answerer**

Create `src/autokg/answering.py` with this content:

```python
from __future__ import annotations

from autokg.models import Answer, RetrievalHit


class TemplateAnswerer:
    def answer(self, question: str, hits: list[RetrievalHit]) -> Answer:
        if not hits:
            return Answer(
                question=question,
                direct_answer="I did not find enough evidence in the local abstract index to answer this question.",
                evidence=[],
                review_notes=["insufficient_evidence"],
            )
        evidence_lines = []
        review_notes = []
        for hit in hits:
            status = hit.metadata.get("review_status")
            status_text = f"; review_status={status}" if status else ""
            evidence_lines.append(f"PMID {hit.pmid}: {hit.text}{status_text}")
            if status and status != "auto_accepted":
                review_notes.append(f"{hit.evidence_id}: {status}")
        return Answer(
            question=question,
            direct_answer="\n".join(evidence_lines),
            evidence=hits,
            review_notes=review_notes,
        )
```

- [ ] **Step 5: Run retrieval and answering tests**

Run:

```bash
pytest tests/test_retrieval_answering.py -q
```

Expected: `2 passed`.

- [ ] **Step 6: Commit retrieval and answerer**

Run:

```bash
git add src/autokg/retrieval.py src/autokg/answering.py tests/test_retrieval_answering.py
git commit -m "feat: add graph-aware retrieval and cited answers"
```

Expected: commit succeeds.

---

## Task 12: Audit report builder

**Files:**
- Create: `src/autokg/audit.py`
- Create: `tests/test_audit.py`

- [ ] **Step 1: Write failing audit tests**

Create `tests/test_audit.py` with this content:

```python
from autokg.audit import build_audit_report
from autokg.storage import DuckDBRepository


def test_build_audit_report_counts_tables(tmp_path):
    repo = DuckDBRepository(tmp_path / "audit.duckdb")
    repo.initialize()

    report = build_audit_report(repo)

    assert report["papers"] == 0
    assert report["evidence_chunks"] == 0
    assert report["raw_extractions"] == 0
    assert report["kg_nodes"] == 0
    assert report["kg_edges"] == 0
    assert report["edge_provenance"] == 0
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_audit.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.audit'`.

- [ ] **Step 3: Implement audit report**

Create `src/autokg/audit.py` with this content:

```python
from __future__ import annotations

from autokg.storage import DuckDBRepository


def build_audit_report(repo: DuckDBRepository) -> dict[str, int]:
    tables = [
        "papers",
        "evidence_chunks",
        "raw_extractions",
        "kg_nodes",
        "kg_edges",
        "edge_provenance",
    ]
    return {table: repo.count(table) for table in tables}
```

- [ ] **Step 4: Run audit tests**

Run:

```bash
pytest tests/test_audit.py -q
```

Expected: `1 passed`.

- [ ] **Step 5: Commit audit report**

Run:

```bash
git add src/autokg/audit.py tests/test_audit.py
git commit -m "feat: add run audit report"
```

Expected: commit succeeds.

---

## Task 13: LangGraph workflow orchestration

**Files:**
- Create: `src/autokg/workflow.py`
- Create: `tests/test_workflow.py`

- [ ] **Step 1: Write failing workflow test**

Create `tests/test_workflow.py` with this content:

```python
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
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_workflow.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.workflow'`.

- [ ] **Step 3: Implement LangGraph workflow**

Create `src/autokg/workflow.py` with this content:

```python
from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel

from autokg.answering import TemplateAnswerer
from autokg.audit import build_audit_report
from autokg.evidence import build_evidence_chunks
from autokg.extraction import ExtractionRunner
from autokg.indexing import ChromaEvidenceIndex
from autokg.llm import LLMClient
from autokg.models import Answer, EdgeProvenance, EvidenceChunk, Paper, RawExtraction, ValidatedTriplet
from autokg.normalization import LocalNormalizer
from autokg.retrieval import GraphRAGRetriever
from autokg.review import ReviewDecision, classify_review_status
from autokg.storage import DuckDBRepository
from autokg.validation import validate_raw_extraction


class WorkflowInputs(BaseModel):
    query: str
    question: str
    papers: list[Paper]


class WorkflowResult(BaseModel):
    answer: Answer | None
    audit_report: dict[str, int]


class WorkflowState(TypedDict, total=False):
    query: str
    question: str
    papers: list[Paper]
    evidence_chunks: list[EvidenceChunk]
    raw_extractions: list[RawExtraction]
    validated_triplets: list[ValidatedTriplet]
    review_decisions: list[ReviewDecision]
    answer: Answer
    audit_report: dict[str, int]


class GraphRAGWorkflow:
    def __init__(self, data_dir: Path, prompt_path: Path, llm: LLMClient) -> None:
        self.repo = DuckDBRepository(data_dir / "autokg.duckdb")
        self.repo.initialize()
        self.index = ChromaEvidenceIndex(data_dir / "chroma")
        self.extractor = ExtractionRunner(prompt_path=prompt_path, llm=llm, prompt_version="local-file")
        self.normalizer = LocalNormalizer()
        self.answerer = TemplateAnswerer()
        self.graph = self._build_graph()

    def run(self, inputs: WorkflowInputs) -> WorkflowResult:
        state = self.graph.invoke(
            {"query": inputs.query, "question": inputs.question, "papers": inputs.papers}
        )
        return WorkflowResult(answer=state.get("answer"), audit_report=state.get("audit_report", {}))

    def _build_graph(self):
        graph = StateGraph(WorkflowState)
        graph.add_node("store_papers", self._store_papers)
        graph.add_node("build_evidence_chunks", self._build_evidence_chunks)
        graph.add_node("extract_triples", self._extract_triples)
        graph.add_node("validate_extractions", self._validate_extractions)
        graph.add_node("classify_review_status", self._classify_review_status)
        graph.add_node("normalize_entities", self._normalize_entities)
        graph.add_node("build_or_update_indexes", self._build_or_update_indexes)
        graph.add_node("retrieve_and_answer", self._retrieve_and_answer)
        graph.add_node("audit_run", self._audit_run)
        graph.set_entry_point("store_papers")
        graph.add_edge("store_papers", "build_evidence_chunks")
        graph.add_edge("build_evidence_chunks", "extract_triples")
        graph.add_edge("extract_triples", "validate_extractions")
        graph.add_edge("validate_extractions", "classify_review_status")
        graph.add_edge("classify_review_status", "normalize_entities")
        graph.add_edge("normalize_entities", "build_or_update_indexes")
        graph.add_edge("build_or_update_indexes", "retrieve_and_answer")
        graph.add_edge("retrieve_and_answer", "audit_run")
        graph.add_edge("audit_run", END)
        return graph.compile()

    def _store_papers(self, state: WorkflowState) -> WorkflowState:
        self.repo.upsert_papers(state["papers"])
        return {}

    def _build_evidence_chunks(self, state: WorkflowState) -> WorkflowState:
        chunks = [chunk for paper in state["papers"] for chunk in build_evidence_chunks(paper)]
        self.repo.upsert_evidence_chunks(chunks)
        return {"evidence_chunks": chunks}

    def _extract_triples(self, state: WorkflowState) -> WorkflowState:
        raw = [self.extractor.extract(chunk) for chunk in state["evidence_chunks"]]
        self.repo.insert_raw_extractions(raw)
        return {"raw_extractions": raw}

    def _validate_extractions(self, state: WorkflowState) -> WorkflowState:
        validated: list[ValidatedTriplet] = []
        for raw in state["raw_extractions"]:
            result = validate_raw_extraction(raw)
            validated.extend(result.validated)
        return {"validated_triplets": validated}

    def _classify_review_status(self, state: WorkflowState) -> WorkflowState:
        decisions = [classify_review_status(triplet) for triplet in state["validated_triplets"]]
        return {"review_decisions": decisions}

    def _normalize_entities(self, state: WorkflowState) -> WorkflowState:
        result = self.normalizer.normalize(state["validated_triplets"], state["review_decisions"])
        self.repo.upsert_nodes(result.nodes)
        self.repo.upsert_edges(result.edges)
        evidence_by_id = {chunk.evidence_id: chunk for chunk in state["evidence_chunks"]}
        provenance = [
            EdgeProvenance(
                edge_id=edge.edge_id,
                evidence_id=edge.evidence_id,
                source_text=evidence_by_id[edge.evidence_id].text,
                extraction_span_or_sentence=evidence_by_id[edge.evidence_id].text,
            )
            for edge in result.edges
            if edge.evidence_id in evidence_by_id
        ]
        self.repo.upsert_edge_provenance(provenance)
        return {}

    def _build_or_update_indexes(self, state: WorkflowState) -> WorkflowState:
        self.index.add_chunks(state["evidence_chunks"])
        return {}

    def _retrieve_and_answer(self, state: WorkflowState) -> WorkflowState:
        retriever = GraphRAGRetriever(repo=self.repo, evidence_index=self.index)
        hits = retriever.retrieve(state["question"], top_k=5)
        return {"answer": self.answerer.answer(state["question"], hits)}

    def _audit_run(self, state: WorkflowState) -> WorkflowState:
        return {"audit_report": build_audit_report(self.repo)}
```

- [ ] **Step 4: Run workflow test**

Run:

```bash
pytest tests/test_workflow.py -q
```

Expected: `1 passed`.

- [ ] **Step 5: Commit workflow**

Run:

```bash
git add src/autokg/workflow.py tests/test_workflow.py
git commit -m "feat: orchestrate GraphRAG MVP with LangGraph"
```

Expected: commit succeeds.

---

## Task 14: CLI for local MVP runs

**Files:**
- Create: `src/autokg/cli.py`
- Create: `tests/test_cli.py`

- [ ] **Step 1: Write failing CLI test**

Create `tests/test_cli.py` with this content:

```python
from typer.testing import CliRunner

from autokg.cli import app


def test_cli_version_command():
    runner = CliRunner()

    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert "autokg" in result.output
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_cli.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'autokg.cli'`.

- [ ] **Step 3: Implement CLI**

Create `src/autokg/cli.py` with this content:

```python
from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console

from autokg import __version__
from autokg.config import Settings
from autokg.llm import StaticLLMClient
from autokg.models import Paper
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
```

- [ ] **Step 4: Run CLI tests**

Run:

```bash
pytest tests/test_cli.py -q
```

Expected: `1 passed`.

- [ ] **Step 5: Commit CLI**

Run:

```bash
git add src/autokg/cli.py tests/test_cli.py
git commit -m "feat: add local GraphRAG CLI"
```

Expected: commit succeeds.

---

## Task 15: End-to-end verification and README update

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Run the full test suite**

Run:

```bash
pytest -q
```

Expected: all tests pass.

- [ ] **Step 2: Create a local demo extraction response**

Run:

```bash
mkdir -p data/demo
python - <<'PY'
from pathlib import Path
Path('data/demo/demo_extraction.json').write_text('''[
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
    "generated_associated_biological_pathway_or_mechanism": "immune response"
  }
]\n''', encoding='utf-8')
PY
```

Expected: `data/demo/demo_extraction.json` exists.

- [ ] **Step 3: Update README with MVP usage**

Replace `README.md` with this content:

```markdown
# Automatic Construction of Knowledge Graph Using Agentic Framework

This repository contains a local-first MVP for building a gut microbiome evidence-first GraphRAG system from PubMed abstracts.

## MVP workflow

1. Search PubMed for a gut microbiome query.
2. Fetch article metadata and abstracts.
3. Split abstracts into evidence chunks.
4. Run `extraction_prompt.md` against each chunk.
5. Validate extracted biomedical triples.
6. Classify triples as `auto_accepted`, `needs_review`, or `rejected`.
7. Normalize entities into local KG nodes.
8. Store KG edges with PMID and evidence provenance.
9. Build a local Chroma evidence index.
10. Answer questions with cited snippets.

## Install

```bash
python -m pip install -e '.[dev]'
```

## Test

```bash
pytest -q
```

## Demo run

The CLI currently accepts deterministic demo extraction output through `--demo-response-json`. This keeps tests and local demos independent from any external LLM provider.

```bash
autokg run \
  --query "gut microbiome Crohn butyrate" \
  --question "What is associated with Crohn's disease?" \
  --max-results 3 \
  --pubmed-email "you@example.org" \
  --demo-response-json data/demo/demo_extraction.json
```

The command prints a cited answer and an audit report.
```

- [ ] **Step 4: Run final verification**

Run:

```bash
pytest -q
python -m autokg.cli version
```

Expected: tests pass and the version command prints `autokg 0.1.0`.

- [ ] **Step 5: Check git status**

Run:

```bash
git status --short
```

Expected: only intended changes are listed: `README.md` and `data/demo/demo_extraction.json`.

- [ ] **Step 6: Commit README and demo fixture**

Run:

```bash
git add README.md data/demo/demo_extraction.json
git commit -m "docs: document local GraphRAG MVP usage"
```

Expected: commit succeeds.

---

## Final verification checklist

- [ ] Run `pytest -q`; expected all tests pass.
- [ ] Run `autokg version`; expected `autokg 0.1.0`.
- [ ] Run the CLI demo with a real PubMed email and `data/demo/demo_extraction.json`; expected a cited answer and nonzero counts for papers, evidence chunks, raw extractions, KG nodes, and KG edges when PubMed returns abstracts.
- [ ] Confirm DuckDB tables exist in `data/local/autokg.duckdb` after a demo run.
- [ ] Confirm Chroma files exist in `data/local/chroma` after a demo run.
- [ ] Confirm `git status --short` is clean after the final commit.

## Self-review against spec

Spec coverage:

- PubMed search and metadata ingestion: Task 3 and Task 14.
- Abstract evidence chunks: Task 4.
- Prompt-based extraction using `extraction_prompt.md`: Task 6.
- Strict schema validation: Task 1 and Task 7.
- Hybrid review status: Task 8.
- Local entity normalization: Task 9.
- Local KG tables and provenance: Task 5, Task 9, and Task 13.
- Vector index over evidence chunks: Task 10.
- Graph-aware retrieval and cited RAG answer: Task 11 and Task 13.
- Audit reporting: Task 12 and Task 13.
- LangGraph orchestration: Task 13.
- CLI MVP path: Task 14 and Task 15.

Placeholder scan result: no unresolved implementation markers are intentionally present in this plan.

Type consistency check:

- `ReviewStatus`, `DefinitionSource`, and `NormalizationStatus` values are defined in `models.py` and reused consistently.
- `EvidenceChunk.evidence_id`, `ValidatedTriplet.triplet_id`, `KGNode.node_id`, and `KGEdge.edge_id` are stable string IDs across modules.
- `GraphRAGWorkflow.run()` accepts `WorkflowInputs` and returns `WorkflowResult` consistently with CLI and tests.
