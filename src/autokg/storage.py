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
                    provider TEXT,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    latency_ms INTEGER,
                    error_summary TEXT,
                    created_at TIMESTAMP
                )
                """
            )
            for column_name, ddl in {
                "provider": "TEXT",
                "input_tokens": "INTEGER",
                "output_tokens": "INTEGER",
                "latency_ms": "INTEGER",
                "error_summary": "TEXT",
            }.items():
                con.execute(f"ALTER TABLE raw_extractions ADD COLUMN IF NOT EXISTS {column_name} {ddl}")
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
        if not rows:
            return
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
        if not rows:
            return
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
                e.provider,
                e.input_tokens,
                e.output_tokens,
                e.latency_ms,
                e.error_summary,
                e.created_at,
            )
            for e in extractions
        ]
        if not rows:
            return
        with self.connect() as con:
            con.executemany(
                """
                INSERT OR REPLACE INTO raw_extractions (
                    raw_extraction_id,
                    evidence_id,
                    pmid,
                    model,
                    prompt_version,
                    raw_json,
                    parse_status,
                    schema_status,
                    provider,
                    input_tokens,
                    output_tokens,
                    latency_ms,
                    error_summary,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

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
        if not rows:
            return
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
        if not rows:
            return
        with self.connect() as con:
            con.executemany("INSERT OR REPLACE INTO kg_edges VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def upsert_edge_provenance(self, provenance: Iterable[EdgeProvenance]) -> None:
        rows = [
            (p.edge_id, p.evidence_id, p.source_text, p.extraction_span_or_sentence, p.review_notes)
            for p in provenance
        ]
        if not rows:
            return
        with self.connect() as con:
            con.executemany("INSERT OR REPLACE INTO edge_provenance VALUES (?, ?, ?, ?, ?)", rows)

    def get_evidence_text(self, evidence_id: str) -> str | None:
        with self.connect() as con:
            row = con.execute(
                "SELECT text FROM evidence_chunks WHERE evidence_id = ?",
                [evidence_id],
            ).fetchone()
        return str(row[0]) if row else None

    def raw_extraction_rows(self) -> list[dict]:
        with self.connect() as con:
            columns = [column[0] for column in con.execute("DESCRIBE raw_extractions").fetchall()]
            rows = con.execute("SELECT * FROM raw_extractions ORDER BY raw_extraction_id").fetchall()
        return [dict(zip(columns, row, strict=False)) for row in rows]

    def count_by_value(self, table: str, column: str) -> dict[str, int]:
        allowed = {
            "raw_extractions": {"parse_status", "schema_status", "provider", "model"},
            "kg_edges": {"review_status", "predicate_label"},
            "kg_nodes": {"category", "normalization_status"},
        }
        if table not in allowed or column not in allowed[table]:
            raise ValueError(f"unsupported count: {table}.{column}")
        with self.connect() as con:
            rows = con.execute(
                f"SELECT {column}, COUNT(*) FROM {table} GROUP BY {column} ORDER BY COUNT(*) DESC, {column}"
            ).fetchall()
        return {str(value): int(count) for value, count in rows if value is not None}

    def raw_extraction_summary(self) -> dict[str, int | dict[str, int]]:
        rows = self.raw_extraction_rows()
        return {
            "raw_extractions": len(rows),
            "parse_status_counts": self.count_by_value("raw_extractions", "parse_status"),
            "schema_status_counts": self.count_by_value("raw_extractions", "schema_status"),
            "input_tokens": sum(int(row["input_tokens"] or 0) for row in rows),
            "output_tokens": sum(int(row["output_tokens"] or 0) for row in rows),
            "latency_ms": sum(int(row["latency_ms"] or 0) for row in rows),
            "failed_extractions": sum(1 for row in rows if row.get("error_summary")),
        }

    def export_kg_csv(self, output_dir: Path) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        table_to_file = {
            "kg_nodes": output_dir / "kg_nodes.csv",
            "kg_edges": output_dir / "kg_edges.csv",
            "edge_provenance": output_dir / "edge_provenance.csv",
        }
        with self.connect() as con:
            for table, path in table_to_file.items():
                escaped = str(path).replace("'", "''")
                con.execute(f"COPY (SELECT * FROM {table}) TO '{escaped}' (HEADER, DELIMITER ',')")
        return list(table_to_file.values())
