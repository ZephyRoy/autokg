from datetime import datetime

from autokg.models import EvidenceChunk, Paper, RawExtraction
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


def test_repository_stores_real_extraction_metadata(tmp_path):
    repo = DuckDBRepository(tmp_path / "test.duckdb")
    repo.initialize()
    raw = RawExtraction(
        raw_extraction_id="raw_1",
        evidence_id="ev_1",
        pmid="123",
        model="claude-opus-4-7",
        prompt_version="local-file",
        raw_json="[]",
        parse_status="parsed",
        schema_status="valid",
        provider="anthropic",
        input_tokens=11,
        output_tokens=3,
        latency_ms=250,
    )

    repo.insert_raw_extractions([raw])
    rows = repo.raw_extraction_rows()

    assert rows[0]["provider"] == "anthropic"
    assert rows[0]["input_tokens"] == 11
    assert rows[0]["output_tokens"] == 3
    assert rows[0]["latency_ms"] == 250


def test_repository_migrates_legacy_raw_extractions_insert_order(tmp_path):
    repo = DuckDBRepository(tmp_path / "legacy.duckdb")
    with repo.connect() as con:
        con.execute(
            """
            CREATE TABLE raw_extractions (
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

    repo.initialize()
    raw = RawExtraction(
        raw_extraction_id="raw_legacy",
        evidence_id="ev_legacy",
        pmid="456",
        model="claude-opus-4-7",
        prompt_version="local-file",
        raw_json="[]",
        parse_status="parsed",
        schema_status="valid",
        provider="anthropic",
        input_tokens=11,
        output_tokens=3,
        latency_ms=250,
    )

    repo.insert_raw_extractions([raw])
    rows = repo.raw_extraction_rows()

    assert rows[0]["provider"] == "anthropic"
    assert rows[0]["input_tokens"] == 11
    assert rows[0]["output_tokens"] == 3
    assert rows[0]["latency_ms"] == 250
    assert rows[0]["created_at"] is not None
    assert isinstance(rows[0]["created_at"], datetime)


def test_repository_exports_kg_csv_files(tmp_path):
    repo = DuckDBRepository(tmp_path / "test.duckdb")
    repo.initialize()
    output_dir = tmp_path / "kg_exports"

    paths = repo.export_kg_csv(output_dir)

    assert sorted(path.name for path in paths) == ["edge_provenance.csv", "kg_edges.csv", "kg_nodes.csv"]
    assert all(path.exists() for path in paths)
    assert "node_id" in (output_dir / "kg_nodes.csv").read_text(encoding="utf-8")


def test_repository_batch_upserts_are_empty_safe(tmp_path):
    repo = DuckDBRepository(tmp_path / "empty_safe.duckdb")
    repo.initialize()

    # All six batch methods must return without raising when given an empty list
    repo.upsert_papers([])
    repo.upsert_evidence_chunks([])
    repo.insert_raw_extractions([])
    repo.upsert_nodes([])
    repo.upsert_edges([])
    repo.upsert_edge_provenance([])

    assert repo.count("papers") == 0
    assert repo.count("evidence_chunks") == 0
    assert repo.count("raw_extractions") == 0
    assert repo.count("kg_nodes") == 0
    assert repo.count("kg_edges") == 0
    assert repo.count("edge_provenance") == 0

