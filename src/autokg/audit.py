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
