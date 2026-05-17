from __future__ import annotations

from autokg.storage import DuckDBRepository


def build_audit_report(repo: DuckDBRepository) -> dict:
    tables = [
        "papers",
        "evidence_chunks",
        "raw_extractions",
        "kg_nodes",
        "kg_edges",
        "edge_provenance",
    ]
    extraction_summary = repo.raw_extraction_summary()
    review_status_counts = repo.count_by_value("kg_edges", "review_status")
    node_status_counts = repo.count_by_value("kg_nodes", "normalization_status")
    top_predicates = repo.count_by_value("kg_edges", "predicate_label")
    top_entity_categories = repo.count_by_value("kg_nodes", "category")
    return {
        **{table: repo.count(table) for table in tables},
        "parse_status_counts": extraction_summary["parse_status_counts"],
        "schema_status_counts": extraction_summary["schema_status_counts"],
        "review_status_counts": review_status_counts,
        "normalization_status_counts": node_status_counts,
        "failed_extractions": extraction_summary["failed_extractions"],
        "token_usage": {
            "input_tokens": extraction_summary["input_tokens"],
            "output_tokens": extraction_summary["output_tokens"],
        },
        "latency_ms_total": extraction_summary["latency_ms"],
        "top_predicates": dict(list(top_predicates.items())[:10]),
        "top_entity_categories": dict(list(top_entity_categories.items())[:10]),
    }
