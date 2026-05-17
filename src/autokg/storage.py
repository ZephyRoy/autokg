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
