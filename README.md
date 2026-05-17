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
