from autokg.models import EvidenceChunk, Paper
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
