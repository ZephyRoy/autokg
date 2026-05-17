from autokg.audit import build_audit_report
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
