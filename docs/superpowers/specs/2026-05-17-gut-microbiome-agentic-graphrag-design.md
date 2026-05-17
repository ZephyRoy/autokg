# Gut Microbiome Agentic GraphRAG MVP Design

Date: 2026-05-17

## Goal

Build a local-first MVP for an agentic framework that searches gut microbiome literature, ingests PubMed abstracts, extracts structured biomedical relationships, constructs a provenance-rich knowledge graph, and answers user questions with retrieval-augmented generation over both graph facts and source evidence.

The MVP optimizes for source-backed RAG Q&A rather than graph visualization or large-scale production ingestion. The existing `extraction_prompt.md` is the extraction contract. The existing KG construction notes are reference material, not the final system architecture.

## Approved product scope

### In scope

- Search PubMed for a user-provided gut microbiome query.
- Fetch metadata and abstracts for the top configured papers.
- Store paper metadata and abstract evidence chunks locally.
- Run `extraction_prompt.md` against each abstract or abstract chunk.
- Validate extracted JSON triples against strict schema and biomedical constraints.
- Apply hybrid review status classification.
- Normalize entities to stable local node IDs.
- Build local KG tables with evidence provenance.
- Build a vector index over evidence chunks.
- Answer natural-language questions using graph-aware retrieval plus evidence retrieval.
- Cite PMIDs and snippets in generated answers.
- Produce an audit report for each run.

### Out of scope for the MVP

- Full-text PDF parsing.
- Automated subscription paper access.
- Large ontology grounding across UMLS, MeSH, ChEBI, NCBI Taxonomy, HGNC, or UniProt.
- Distributed pipeline execution.
- Web UI.
- Multi-user review interface.
- Automated biological truth adjudication.
- Production graph database deployment.

## Architecture principle

Use an evidence-first GraphRAG architecture. Every extracted KG edge remains tied to retrievable source evidence from the abstract. The KG is a structured retrieval and reasoning layer, not a replacement for the original evidence.

The RAG answerer retrieves from two complementary stores:

1. Evidence store: PubMed metadata, abstracts, abstract chunks, sentence/snippet provenance, embeddings.
2. Knowledge graph store: normalized entities, relationships, predicates, review status, and provenance links.

High-level flow:

```text
User topic/query
  -> PubMed search agent
  -> Abstract ingestion + metadata store
  -> Chunking / sentence evidence store
  -> LLM extraction using extraction_prompt.md
  -> Schema validation + confidence/status classification
  -> Hybrid review gate
  -> Local KG + vector index
  -> Graph-aware retriever
  -> RAG answer agent with citations to abstracts/snippets
```

## Core components

### 1. Search & Ingestion Agent

- Accepts a search topic such as `gut microbiome Crohn's disease butyrate`.
- Searches PubMed through NCBI Entrez or an equivalent PubMed client.
- Fetches PMID, title, abstract, journal, year, authors, DOI, MeSH terms when available, and source query.
- Stores the raw metadata locally.
- Keeps an extension point for PMC full text later, but the MVP uses abstracts first.

### 2. Evidence Builder

- Splits abstracts into sentence-level or short semantic chunks.
- Assigns each chunk a stable `evidence_id`.
- Stores provenance: PMID, title, section, chunk index, character offsets, and raw text.
- Produces the retrieval units used by vector search and extraction.

### 3. Extraction Agent

- Loads `extraction_prompt.md` and supplies the current evidence text as `{TEXT}`.
- Runs per abstract or per chunk depending on token size.
- Produces raw JSON triplets using the prompt's fields and constraints.
- Records model name, prompt version, evidence ID, and raw output.

### 4. Validation & Repair Agent

- Validates JSON parsing, required fields, allowed entity categories, allowed relationship labels, definition/pathway mutual exclusivity, identifier rules, species/context consistency, and provenance attachment.
- Performs one limited repair attempt for formatting or schema-shape errors.
- Does not silently repair biological meaning.
- Marks unrecoverable or biologically unsupported output as review-needed or rejected according to explicit rules.

### 5. Hybrid Review Classifier

- Auto-accepts well-formed, directly supported, low-risk triples.
- Marks triples for review when they include disease/treatment causality, speculation, ambiguous entities, unresolved normalization, conflicting evidence, or repaired malformed JSON.
- Preserves uncertain triples with status rather than deleting them.
- Allows the RAG layer to include, exclude, or explicitly label review-needed claims.

### 6. Entity Normalization Agent

- Creates stable local node IDs.
- Normalizes by exact canonical name plus category first.
- Uses identifier matching and conservative local synonym matching when available.
- Leaves ambiguous entities unresolved instead of forcing external grounding.
- Keeps optional fields for future external CURIEs from NCBI Taxonomy, MeSH, UMLS, ChEBI, HGNC, UniProt, or related resources.

### 7. KG Builder

- Writes nodes, edges, and edge provenance tables.
- Stores subject/object IDs, predicate labels, predicate text, biological context, review status, confidence flags, PMID, and evidence ID.
- Uses local inspectable storage first: DuckDB tables or Parquet files.
- Can optionally create a NetworkX projection for graph algorithms.
- Defers Neo4j or other graph databases until later scaling.

### 8. Index Builder

- Builds a vector index over `evidence_chunks`.
- Builds graph lookup indexes over canonical names, categories, identifiers, predicates, PMIDs, and review status.
- Supports hybrid retrieval by linking evidence chunks to triples and triples to normalized nodes.

### 9. GraphRAG Query Agent

- Parses user questions into candidate entities, categories, predicates, and intent.
- Retrieves semantically similar evidence chunks.
- Retrieves graph neighborhoods around matched entities.
- Expands graph matches back to PMID-linked evidence.
- Reranks candidate triples and snippets.
- Generates cautious source-backed answers with citations.

### 10. QA / Audit Reporter

- Reports paper count, abstract count, chunk count, extraction count, JSON failures, schema failures, review-needed triples, rejected triples, accepted triples, unresolved entities, duplicate candidates, and answer citation coverage.
- Produces a run-level summary that can be inspected before trusting downstream answers.

## Data model

The MVP uses local tables or Parquet files as stable contracts.

### `papers`

```text
pmid
title
abstract
journal
publication_year
authors
doi
mesh_terms
source_query
ingested_at
```

### `evidence_chunks`

```text
evidence_id
pmid
chunk_index
text
section
char_start
char_end
embedding_id
```

For the MVP, `section` is usually `abstract`.

### `raw_extractions`

```text
raw_extraction_id
evidence_id
pmid
model
prompt_version
raw_json
parse_status
schema_status
created_at
```

### `kg_nodes`

```text
node_id
canonical_name
category
entity_type
identifier
definition
definition_source
normalization_status
external_curie
created_at
```

Allowed `definition_source` values are `extracted`, `generated`, and `NA`.

Allowed MVP `normalization_status` values are `local_exact`, `local_synonym`, and `unresolved`.

### `kg_edges`

```text
edge_id
subject_id
predicate_label
predicate_text
object_id
evidence_id
pmid
species
basis
experimental_context
pathway_or_mechanism
review_status
confidence_flags
created_at
```

Allowed `review_status` values are `auto_accepted`, `needs_review`, and `rejected`.

### `edge_provenance`

```text
edge_id
evidence_id
source_text
extraction_span_or_sentence
review_notes
```

## LangGraph workflow

The MVP is one main LangGraph state machine with resumable checkpoints and typed state.

### Graph state

```text
query
search_config
papers[]
evidence_chunks[]
raw_extractions[]
validated_triples[]
review_decisions[]
normalized_nodes[]
kg_edges[]
retrieval_context
answer
run_report
```

### Workflow nodes

```text
plan_search
search_pubmed
fetch_pubmed_metadata
build_evidence_chunks
extract_triples
validate_extractions
classify_review_status
normalize_entities
build_or_update_kg
build_or_update_indexes
retrieve_for_question
generate_answer
audit_run
```

### Main control flow

```text
plan_search
  -> search_pubmed
  -> fetch_pubmed_metadata
  -> build_evidence_chunks
  -> extract_triples
  -> validate_extractions
  -> classify_review_status
  -> normalize_entities
  -> build_or_update_kg
  -> build_or_update_indexes
  -> retrieve_for_question
  -> generate_answer
  -> audit_run
```

### Error and retry branches

- `extract_triples`: invalid JSON receives one limited repair attempt. If repair fails, mark `extraction_failed` and continue with other chunks.
- `validate_extractions`: schema-invalid triples become `needs_review` or `rejected`; they are not silently accepted.
- `normalize_entities`: ambiguous entities become unresolved local nodes and receive a review flag.
- `generate_answer`: if retrieved evidence is insufficient, the answer states that the system did not find enough evidence.

Extraction, validation, normalization, retrieval, and answer generation remain separate graph nodes so each stage is auditable and replaceable.

## GraphRAG retrieval design

The query path combines semantic retrieval with graph-constrained retrieval.

```text
User question
  -> Question parser
     - identify diseases, microbes, metabolites, treatments, pathways, and methods
     - identify intent: association, mechanism, evidence, comparison, intervention, or definition
  -> Hybrid retriever
     - vector search over evidence_chunks
     - entity search over kg_nodes
     - neighborhood search over kg_edges
     - PMID/evidence expansion from matched triples
  -> Reranker
     - prioritize auto_accepted triples and direct evidence snippets
     - include needs_review triples only when useful and clearly labeled
     - penalize unsupported or rejected claims
  -> Answer generator
     - synthesize an answer
     - cite PMIDs and evidence snippets
     - distinguish accepted, uncertain, speculative, and review-needed claims
```

Answer format:

```text
1. Direct answer
2. Key entities and relationships
3. Evidence table with PMID, title, and snippet
4. Confidence and review notes
5. Insufficient-evidence statement when retrieval is weak
```

The answer generator must distinguish association, mechanism, treatment effect, hypothesis, null relationship, and method-derived detection rather than flattening all relations into confident causal facts.

## Quality control and biomedical caution

### JSON validity

- Output must parse as JSON.
- Invalid JSON receives one limited repair attempt.
- Failed repair is recorded and excluded from accepted KG facts.

### Schema validation

Validation enforces:

- Required fields from `extraction_prompt.md`.
- Allowed entity categories.
- Allowed relationship labels.
- Extracted/generated definition mutual exclusivity.
- Extracted/generated pathway mutual exclusivity.
- Identifier rules for Gene / Protein only.
- Species and experimental context consistency.
- Evidence ID attachment for each triple.

### Evidence grounding

- Every triple must link to an evidence chunk.
- Directly supported triples can be auto-accepted when they meet the low-risk criteria.
- Weakly supported or indirect claims are marked `needs_review`.

### Review status rules

`auto_accepted` applies when all conditions hold:

- Schema is valid.
- Evidence support is direct.
- Relationship is descriptive, classificatory, compositional, detection-based, or association-level.
- Entity normalization is unambiguous.
- No malformed JSON repair was needed.

`needs_review` applies when any condition holds:

- Disease/treatment causality.
- Speculative or hedged claim.
- Ambiguous source or target.
- Unresolved entity normalization.
- Potential conflict with existing KG evidence.
- Output required repair from malformed JSON.
- Evidence support is plausible but not direct enough for automatic acceptance.

`rejected` applies when any condition holds:

- Relationship is unsupported by the evidence chunk.
- Required biological fields are invalid beyond repair.
- JSON cannot be parsed after the repair attempt.
- A reviewed claim is determined to be invalid.

Uncertain triples are preserved with status and provenance by default. RAG decides whether to filter or label them at query time.

## Recommended local technology stack

- Orchestration: LangGraph.
- Language: Python.
- PubMed access: NCBI Entrez or a Python PubMed client.
- Storage: DuckDB tables with optional Parquet export.
- Validation: Pydantic models.
- Vector index: Chroma or FAISS.
- KG projection: DuckDB tables plus optional NetworkX.
- Extraction model: configurable LLM provider and model.
- RAG model: configurable LLM provider and model.
- Prompt source: `extraction_prompt.md` with explicit prompt versioning.

## Future extension points

- Add PMC full-text retrieval and section-aware chunking.
- Add PDF parsing for manually supplied articles.
- Add external ontology normalization for microbes, diseases, genes/proteins, metabolites, treatments, and pathways.
- Add a local review UI.
- Add Neo4j, Kuzu, RDF, or another graph backend.
- Add contradiction and temporal trend analysis across papers.
- Add batch scheduling and incremental update runs.
- Add evaluation datasets for extraction precision, retrieval quality, and answer faithfulness.

## MVP success criteria

The MVP is successful when it can:

1. Search PubMed for a gut microbiome query and ingest abstracts locally.
2. Extract valid relationship triples using `extraction_prompt.md`.
3. Store every accepted or review-needed triple with PMID and evidence provenance.
4. Build a local KG and vector index from the same evidence base.
5. Answer natural-language microbiome questions with cited snippets.
6. Distinguish accepted evidence from review-needed or speculative claims.
7. Produce an audit report that makes extraction and retrieval failures visible.
