from autokg.audit import build_audit_report
from autokg.models import RawExtraction
from autokg.storage import DuckDBRepository


def test_build_audit_report_counts_tables(tmp_path):
    repo = DuckDBRepository(tmp_path / "audit.duckdb")
    repo.initialize()

    report = build_audit_report(repo)

    assert report["papers"] == 0
    assert report["evidence_chunks"] == 0
    assert report["raw_extractions"] == 0
    assert report["kg_nodes"] == 0
    assert report["kg_edges"] == 0
    assert report["edge_provenance"] == 0


def test_build_audit_report_includes_extraction_metadata(tmp_path):
    repo = DuckDBRepository(tmp_path / "audit.duckdb")
    repo.initialize()
    repo.insert_raw_extractions(
        [
            RawExtraction(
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
            ),
            RawExtraction(
                raw_extraction_id="raw_2",
                evidence_id="ev_2",
                pmid="124",
                model="claude-opus-4-7",
                prompt_version="local-file",
                raw_json="",
                parse_status="llm_failed",
                schema_status="not_validated",
                provider="anthropic",
                error_summary="provider unavailable",
            ),
        ]
    )

    report = build_audit_report(repo)

    assert report["parse_status_counts"] == {"llm_failed": 1, "parsed": 1}
    assert report["schema_status_counts"] == {"not_validated": 1, "valid": 1}
    assert report["token_usage"] == {"input_tokens": 11, "output_tokens": 3}
    assert report["failed_extractions"] == 1
