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

## Stage 2 real-run workflow

Stage 2 adds real LLM extraction while preserving the deterministic demo path above.
Secrets are read from environment variables only; API keys are not accepted as CLI options.

### Provider readiness

```bash
autokg providers
```

The command reports the selected provider, model, and whether required secret values are present without printing the secret values.

### Environment variables

```bash
export AUTOKG_LLM_PROVIDER=anthropic
export AUTOKG_LLM_MODEL=claude-opus-4-7
export AUTOKG_LLM_API_KEY=...
export AUTOKG_PUBMED_EMAIL=researcher@example.org
```

Supported providers:

- `anthropic`: requires `AUTOKG_LLM_API_KEY` and `AUTOKG_LLM_MODEL`.
- `openai-compatible`: requires `AUTOKG_LLM_BASE_URL`, `AUTOKG_LLM_API_KEY`, and `AUTOKG_LLM_MODEL`.
- `ollama`: requires `AUTOKG_LLM_BASE_URL` and `AUTOKG_LLM_MODEL`; no API key is required.
- `static`: used for tests and deterministic demos.

Optional controls:

```bash
export AUTOKG_LLM_TIMEOUT_SECONDS=60
export AUTOKG_LLM_MAX_RETRIES=2
export AUTOKG_NCBI_API_KEY=...
export AUTOKG_SAVE_RAW_LLM=false
export AUTOKG_MAX_CONCURRENCY=1
```

### Dry run

```bash
autokg dry-run \
  --query "gut microbiome obesity diabetes short-chain fatty acids insulin resistance" \
  --max-results 20
```

The dry run searches/fetches/chunks PubMed abstracts and reports the extraction workload without calling an LLM.

### Real run

```bash
autokg run-real \
  --query "gut microbiome obesity diabetes short-chain fatty acids insulin resistance" \
  --question "What gut microbes, microbial metabolites, or microbiome-derived mechanisms are associated with obesity, diabetes, or insulin resistance?" \
  --max-results 20 \
  --data-dir data/runs/obesity-diabetes
```

A successful run writes:

```text
data/runs/obesity-diabetes/
  autokg.duckdb
  chroma/
  run_manifest.json
  answer.md
  audit.json
  kg_exports/
    kg_nodes.csv
    kg_edges.csv
    edge_provenance.csv
  pubmed/
    search.json
    papers.jsonl
  extraction/
    extraction_summary.json
```

Raw prompts and responses are written under `extraction/raw_llm/` only when `AUTOKG_SAVE_RAW_LLM=true` or `--save-raw-llm` is used.
