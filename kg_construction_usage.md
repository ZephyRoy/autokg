# KG Construction Usage

This folder is the final recall-focused Step 11 KG export for run `step4b_20260414T210805Z_haiku45`.

Use these four Parquet files as the graph-construction product:

- `kg_nodes.parquet`
- `kg_edges_full.parquet`
- `kg_edges_full_provenance.parquet`
- `kg_entity_index.parquet`

The export preserves all Step 8 assertions. When an endpoint has a canonical node, the edge uses that canonical `node_id`; when an endpoint is still unresolved, the edge uses a stable fallback node. This means the package is ready for high-recall KG construction without dropping unresolved-but-traceable evidence.

## Validation Snapshot

The Step 11 summary at `../review/step11_kg_export_summary.json` reports `status=pass`.

Observed metadata check on the four files:

| File | Rows | Required schema | Role |
| --- | ---: | --- | --- |
| `kg_nodes.parquet` | 8,276,373 | pass | Unified node table covering every edge endpoint |
| `kg_edges_full.parquet` | 16,247,640 | pass | Simple traceable edge table for direct KG loading |
| `kg_edges_full_provenance.parquet` | 16,247,640 | pass | Wider edge table with extraction and review provenance columns |
| `kg_entity_index.parquet` | 8,276,372 | pass | Mapping from entity keys to final KG node ids |

The recorded quality gates pass:

- Edge rows equal input assertion rows.
- Edge IDs are unique.
- Subject and object IDs are non-null.
- Every edge endpoint exists in `kg_nodes.parquet`.
- Provenance edge rows equal input assertion rows.
- Provenance edge IDs are unique.
- Provenance edges have full evidence coverage.
- Entity-index canonical mapping conflicts are zero.

## Which Files To Load

For most KG construction, load:

- `kg_nodes.parquet`
- `kg_edges_full.parquet`

Use `kg_edges_full.parquet` when you want a direct graph edge list with final names and categories already attached. It includes `edge_id`, `evidence_id`, `pmid`, paper/section trace-back fields, endpoint ids, endpoint display fields, predicate fields, and context fields.

Use `kg_edges_full_provenance.parquet` instead of `kg_edges_full.parquet` when you want one edge file that also carries the reviewed extraction-side columns, including raw source/relation/target text, identifiers, category-resolution fields, review fields, quarantine flags, row hashes, and ingestion provenance.

Use `kg_entity_index.parquet` when you need to audit how source/target entity keys became KG node ids, or when you want to inspect fallback vs canonical resolution behavior.

## Core Fields

`kg_nodes.parquet`:

- `node_id`: primary key for KG nodes
- `display_name`: best display label for graph construction
- `display_category`: resolved node category
- `node_origin`: canonical, fallback, or stub origin
- `canonical_node_id`: canonical Phase 6 node id when available
- `external_curie`: external ontology/database CURIE when available
- `normalization_status`, `review_status`, `ontology_source`: normalization audit fields
- `supporting_endpoint_rows`, `supporting_pmid_count`: support summaries

`kg_edges_full.parquet`:

- `edge_id`: primary key for exported edge rows
- `subject_id`: join key to `kg_nodes.node_id`
- `predicate_id`: normalized predicate id
- `object_id`: join key to `kg_nodes.node_id`
- `subject_name`, `subject_category`: final subject display fields
- `predicate_name`, `predicate_family`, `raw_relation_text`: relation fields
- `object_name`, `object_category`: final object display fields
- `evidence_id`, `pmid`, `title`, `section`, `section_base`, `chunk_suffix`: evidence trace-back
- `species`, `basis`, `experimental_context`, `pathway_label`: biological context

`kg_edges_full_provenance.parquet`:

- all columns from `kg_edges_full.parquet`
- additional reviewed internal evidence columns for deeper audit and provenance workflows

`kg_entity_index.parquet`:

- `entity_key`: stable entity key from the assertion layer
- `kg_node_id`: final node id used by Step 11 exports
- `canonical_node_id`: canonical node id when resolved
- `node_origin`: canonical or fallback origin
- `display_name`, `display_category`: final entity display fields
- `mention_roles`: whether the entity appeared as source, target, or both
- `supporting_endpoint_rows`, `supporting_pmid_count`: support summaries

## Minimal Python Load

```python
from pathlib import Path
import polars as pl

exports = Path("postprocessing/step11/step4b_20260414T210805Z_haiku45/exports")

nodes = pl.scan_parquet(exports / "kg_nodes.parquet")
edges = pl.scan_parquet(exports / "kg_edges_full.parquet")

node_lookup = nodes.select(
    "node_id",
    "display_name",
    "display_category",
    "node_origin",
    "external_curie",
)

kg = (
    edges
    .join(
        node_lookup.rename({
            "node_id": "subject_id",
            "display_name": "subject_display_name_from_nodes",
            "display_category": "subject_display_category_from_nodes",
            "node_origin": "subject_node_origin",
            "external_curie": "subject_external_curie",
        }),
        on="subject_id",
        how="left",
    )
    .join(
        node_lookup.rename({
            "node_id": "object_id",
            "display_name": "object_display_name_from_nodes",
            "display_category": "object_display_category_from_nodes",
            "node_origin": "object_node_origin",
            "external_curie": "object_external_curie",
        }),
        on="object_id",
        how="left",
    )
)

# Example: materialize only a small slice for inspection.
print(kg.select(
    "edge_id",
    "subject_id",
    "subject_name",
    "predicate_name",
    "object_id",
    "object_name",
    "pmid",
).limit(10).collect())
```

The edge file already includes `subject_name`, `subject_category`, `object_name`, and `object_category`, so joining to nodes is optional for many graph loaders. Join to `kg_nodes.parquet` when you need node metadata such as `node_origin`, `canonical_node_id`, `external_curie`, or support counts.

## Minimal DuckDB Load

```sql
INSTALL parquet;
LOAD parquet;

CREATE VIEW kg_nodes AS
SELECT *
FROM read_parquet('postprocessing/step11/step4b_20260414T210805Z_haiku45/exports/kg_nodes.parquet');

CREATE VIEW kg_edges AS
SELECT *
FROM read_parquet('postprocessing/step11/step4b_20260414T210805Z_haiku45/exports/kg_edges_full.parquet');

SELECT
  e.edge_id,
  e.subject_id,
  s.display_name AS subject_name,
  e.predicate_name,
  e.object_id,
  o.display_name AS object_name,
  e.pmid
FROM kg_edges e
LEFT JOIN kg_nodes s ON e.subject_id = s.node_id
LEFT JOIN kg_nodes o ON e.object_id = o.node_id
LIMIT 10;
```

If DuckDB already has Parquet support available, the `INSTALL parquet` line is not needed.

## Recommended KG Loading Rules

1. Treat `kg_nodes.node_id` as the node primary key.
2. Treat `kg_edges_full.edge_id` as the edge primary key.
3. Connect edges with `subject_id -> node_id` and `object_id -> node_id`.
4. Store `predicate_id`, `predicate_name`, `predicate_family`, polarity, direction, and modality as edge properties.
5. Keep `evidence_id`, `pmid`, `section`, `section_base`, `chunk_suffix`, and `title` as provenance properties.
6. Keep `species`, `basis`, `experimental_context`, and `pathway_label` as biological context properties.
7. Keep `node_origin` and `external_curie` on nodes so downstream users can distinguish externally grounded canonical nodes from fallback nodes.

## Choosing Recall-Focused vs Very-Safe

This folder is the recall-focused full export. It keeps all 16,247,640 assertion-level edges by using fallback nodes when canonical normalization is not yet available.

For a smaller, precision-first graph that keeps only externally grounded canonical endpoints on both sides, use the separate Tier 0 export under:

```text
postprocessing/step11_tier0/step4b_20260414T210805Z_haiku45/exports/
```

## Quick Sanity Queries

Count edges and nodes:

```python
import polars as pl
from pathlib import Path

exports = Path("postprocessing/step11/step4b_20260414T210805Z_haiku45/exports")
print(pl.scan_parquet(exports / "kg_nodes.parquet").select(pl.len()).collect())
print(pl.scan_parquet(exports / "kg_edges_full.parquet").select(pl.len()).collect())
```

Check that all edge endpoints are represented in the node table:

```python
import polars as pl
from pathlib import Path

exports = Path("postprocessing/step11/step4b_20260414T210805Z_haiku45/exports")
nodes = pl.scan_parquet(exports / "kg_nodes.parquet").select("node_id").unique()
edges = pl.scan_parquet(exports / "kg_edges_full.parquet")

subject_missing = (
    edges.select(pl.col("subject_id").alias("node_id"))
    .join(nodes, on="node_id", how="anti")
    .select(pl.len())
    .collect()
)
object_missing = (
    edges.select(pl.col("object_id").alias("node_id"))
    .join(nodes, on="node_id", how="anti")
    .select(pl.len())
    .collect()
)

print(subject_missing)
print(object_missing)
```

Both values should be `0`; this is already recorded as passing in the Step 11 summary.
