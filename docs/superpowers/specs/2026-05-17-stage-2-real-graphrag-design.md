# Stage 2 Real GraphRAG Workflow Design

Date: 2026-05-17

## Goal

Stage 2 turns the current local fake-extraction demo into a real local workflow that searches PubMed, fetches abstracts, calls real LLM providers for extraction, builds a provenance-rich KG and vector index, exports KG artifacts, and answers a benchmark question with PMID/snippet citations.

The current Stage 1 implementation already supports local PubMed search/fetch, abstract chunking, static/demo extraction, validation, review classification, local normalization, DuckDB storage, Chroma indexing, LangGraph orchestration, template answering, CLI demo mode, and tests. Stage 2 keeps that architecture and replaces fake extraction with configurable real providers plus run artifacts and stronger operational controls.

## Benchmark topic

Default Stage 2 benchmark topic:

```text
gut microbiome obesity diabetes short-chain fatty acids insulin resistance
```

Default PubMed run size:

```text
20 abstracts
```

Default benchmark question:

```text
What gut microbes, microbial metabolites, or microbiome-derived mechanisms are associated with obesity, diabetes, or insulin resistance?
```

A successful Stage 2 benchmark produces:

1. A real Q&A answer with PMID/snippet citations.
2. An audit report covering ingestion, extraction, validation, review, KG, retrieval, and cost/token metadata where available.
3. KG exports from the real run, at minimum CSV files for nodes, edges, and edge provenance.

## Recommended approach

Implement a real-run MVP with provider-neutral LLM adapters.

This approach adds enough production-like behavior to run meaningful real cases while avoiding premature large-scale infrastructure. It should support multiple real provider paths from the start:

- Anthropic-hosted API.
- OpenAI-compatible custom endpoint using user-provided base URL, API key, and model name.
- Local Ollama endpoint using user-provided base URL and model name.
- Existing static provider for tests and deterministic demos.

The CLI should keep the current deterministic demo path, but real runs should no longer require `--demo-response-json`.

## Stage 2 command shape

Add a real workflow command such as:

```bash
autokg run-real \
  --query "gut microbiome obesity diabetes short-chain fatty acids insulin resistance" \
  --question "What gut microbes, microbial metabolites, or microbiome-derived mechanisms are associated with obesity, diabetes, or insulin resistance?" \
  --max-results 20 \
  --data-dir data/runs/obesity-diabetes
```

The command should:

1. Load and validate runtime config.
2. Validate PubMed settings.
3. Search PubMed.
4. Fetch abstracts.
5. Build abstract evidence chunks.
6. Call the configured real LLM provider for extraction.
7. Validate extracted JSON triples.
8. Classify review status.
9. Normalize entities and build the KG.
10. Build or update the evidence vector index.
11. Retrieve graph-aware evidence for the benchmark question.
12. Generate a cited markdown answer.
13. Export KG tables.
14. Write audit and run-manifest artifacts.

Add a dry-run path such as:

```bash
autokg dry-run \
  --query "gut microbiome obesity diabetes short-chain fatty acids insulin resistance" \
  --max-results 20
```

The dry run should search/fetch/chunk and estimate workload without calling an LLM.

Add a provider-inspection command such as:

```bash
autokg providers
```

It should report which provider is selected and whether required config values are present, without printing secret values.

## Runtime configuration

Stage 2 should add environment-based settings. `.env` loading is allowed for local convenience, but secrets must never be committed and must not be printed.

Required/optional settings:

```text
AUTOKG_LLM_PROVIDER=anthropic | openai-compatible | ollama | static
AUTOKG_LLM_MODEL=...
AUTOKG_LLM_API_KEY=...
AUTOKG_LLM_BASE_URL=...
AUTOKG_LLM_TIMEOUT_SECONDS=...
AUTOKG_LLM_MAX_RETRIES=...
AUTOKG_PUBMED_EMAIL=...
AUTOKG_PUBMED_TOOL=autokg
AUTOKG_NCBI_API_KEY=...
AUTOKG_SAVE_RAW_LLM=false
AUTOKG_MAX_CONCURRENCY=1
```

Provider-specific rules:

- `anthropic`: requires `AUTOKG_LLM_API_KEY` and model. Base URL is optional only if supported by the SDK adapter.
- `openai-compatible`: requires `AUTOKG_LLM_BASE_URL`, `AUTOKG_LLM_API_KEY`, and model.
- `ollama`: requires base URL and model. API key is not required.
- `static`: used only for tests and deterministic local demos.

PubMed rules:

- Real PubMed runs require a non-placeholder email.
- `you@example.org`, empty values, and obvious placeholders should fail validation.
- `AUTOKG_NCBI_API_KEY` is optional but should be passed to Entrez when present.
- The CLI should not accept API keys as normal command-line options because shell history can leak them.

## LLM provider layer

Current state:

```text
LLMClient protocol
StaticLLMClient
```

Stage 2 should add:

```text
LLMResponse
AnthropicLLMClient
OpenAICompatibleLLMClient
OllamaLLMClient
build_llm_client(settings)
```

`LLMResponse` should include:

```text
text
provider
model
input_tokens
output_tokens
latency_ms
```

`LLMClient.complete(prompt)` may continue to be the high-level interface, but extraction needs access to metadata. Either update the protocol to return `LLMResponse`, or add a separate method while keeping compatibility with `StaticLLMClient`.

Provider behavior:

- All adapters should implement timeout handling.
- Retry only transient failures such as rate limits and 5xx errors.
- Do not retry authentication/configuration errors.
- Keep provider-specific code isolated in `llm.py` or a small provider package if the file becomes too large.
- Tests must use fake clients and must not require real API keys.

## PubMed and Entrez behavior

Current state:

```text
PubMedClient can search and fetch by PMID.
CLI accepts pubmed_email.
```

Stage 2 should add:

- Entrez API key support.
- Email validation before real runs.
- Conservative rate limiting.
- Retry behavior for transient PubMed/NCBI failures.
- Search artifact serialization.

Rate-limit defaults:

- Without NCBI API key: use conservative request spacing.
- With NCBI API key: allow higher request rate, still bounded.

The system should record PubMed search/fetch failures in the audit report and continue when partial paper results are usable.

## Run artifact layout

Real runs should write explicit run directories. If the user passes `data/runs/obesity-diabetes`, the system may create or use that directory. If the user passes a parent directory, the CLI may create timestamped child directories.

Recommended layout:

```text
data/runs/obesity-diabetes-20260517-153000/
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

Optional, disabled by default:

```text
  extraction/raw_llm/
    ev_xxx.prompt.txt
    ev_xxx.response.json
```

Raw prompts/responses are useful for debugging but can become large and may contain full source text. They should only be saved when `AUTOKG_SAVE_RAW_LLM=true` or an explicit CLI flag is set.

## Run manifest

Each real run should write `run_manifest.json`:

```json
{
  "topic": "obesity-diabetes",
  "query": "gut microbiome obesity diabetes short-chain fatty acids insulin resistance",
  "question": "What gut microbes, microbial metabolites, or microbiome-derived mechanisms are associated with obesity, diabetes, or insulin resistance?",
  "max_results": 20,
  "llm_provider": "anthropic",
  "llm_model": "claude-opus-4-7",
  "pubmed_email_set": true,
  "ncbi_api_key_set": false,
  "created_at": "2026-05-17T15:30:00Z"
}
```

The manifest records whether secrets were configured, but never records secret values.

## Storage and exports

Extend `raw_extractions` with real-run metadata:

```text
provider
input_tokens
output_tokens
latency_ms
error_summary
```

Continue storing:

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

Add export helpers:

```text
export_kg_csv()
export_audit_json()
export_answer_markdown()
```

CSV KG exports are required for Stage 2. Parquet export is optional unless a dependency such as pyarrow, pandas, or polars is intentionally added.

## Workflow changes

The LangGraph workflow should support real-run controls:

```text
dry_run
max_chunks
run_manifest
artifact writing
export step
```

Extraction remains chunk-level. If one chunk fails, the run continues and records the failure.

Recommended chunk failure behavior:

```text
failed chunk -> raw_extractions row with error_summary and failed status
successful chunk -> validation, review, normalization, storage, retrieval continue
```

The workflow should expose enough state to write:

- paper count
- evidence chunk count
- raw extraction count
- parse/schema failures
- validated triple count
- review status counts
- node/edge counts
- retrieval evidence count
- provider/model metadata
- token totals when available
- latency summaries when available

## Reliability controls

Real API behavior requires explicit handling for:

- request timeout
- retryable rate-limit errors
- retryable 5xx errors
- non-retryable auth/config errors
- malformed JSON
- schema-invalid JSON
- partial PubMed failures

Add CLI/config controls:

```text
--max-results
--max-chunks
--max-concurrency
--dry-run
```

Stage 2 can default to sequential extraction with `max_concurrency=1`. The interface should make later concurrency safe, but implementing high concurrency is not required for the first real run.

## Biomedical quality controls

The audit report should include:

```text
accepted triples
needs_review triples
rejected triples
parse failures
schema failures
disease/treatment causality flags
speculative/hypothesis flags
unresolved entities
top predicates
top entity categories
```

The final answer should prefer `auto_accepted` triples but may include `needs_review` evidence if clearly labeled. It should not flatten association, treatment effect, mechanism, hypothesis, and null relationships into confident causal statements.

## Answer output

Write `answer.md` in a stable format:

```text
# Answer

## Direct answer
...

## Key extracted relationships
...

## Evidence table
| PMID | Review status | Snippet |
| --- | --- | --- |
...

## Review notes and limitations
...
```

The answer can initially use the template answerer, but Stage 2 should make it possible to use the same configured real LLM provider for synthesis after retrieval if desired. Extraction is the required real LLM use; real LLM answer synthesis can be enabled after extraction is stable.

## Testing strategy

No automated test should require network access or real API keys.

Tests should use:

- Fake Anthropic/OpenAI-compatible/Ollama HTTP responses.
- Fake PubMed search/fetch responses.
- Temporary run directories.
- Static LLM responses for deterministic extraction.
- Existing validation and workflow tests as regression coverage.

Add tests for:

- provider config validation
- no secret values in manifest/audit/provider output
- custom base URL provider construction
- Ollama provider construction without API key
- PubMed placeholder email rejection
- NCBI API key passed to Entrez when present
- dry-run does not call LLM
- real-run artifacts are written
- KG CSV exports exist and contain rows after a successful fake-backed real workflow
- failed chunk extraction records error and does not stop the whole run

## Acceptance criteria

Stage 2 is complete when:

1. `autokg providers` reports selected provider readiness without printing secrets.
2. `autokg dry-run` searches/fetches/chunks the obesity/diabetes benchmark without LLM calls.
3. `autokg run-real` can run with at least one configured real provider.
4. The real run fetches up to 20 PubMed abstracts for the benchmark query.
5. LLM extraction completes for most chunks, with failures recorded rather than hidden.
6. The KG has nonzero nodes and edges from real LLM output.
7. `answer.md` cites PMIDs/snippets.
8. `audit.json` records counts, failures, review statuses, and token/cost metadata where available.
9. KG CSV exports are written.
10. No API key or secret is written to disk, logs, manifests, audit files, or normal CLI output.
11. The existing fake demo still works.
12. The full automated test suite passes without network or real secrets.
