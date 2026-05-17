from autokg.answering import TemplateAnswerer
from autokg.indexing import ChromaEvidenceIndex
from autokg.models import EvidenceChunk, RetrievalHit
from autokg.retrieval import GraphRAGRetriever
from autokg.storage import DuckDBRepository


def test_answerer_cites_pmids_and_review_notes():
    answerer = TemplateAnswerer()
    answer = answerer.answer(
        question="What is linked to Crohn’s disease?",
        hits=[
            RetrievalHit(
                evidence_id="ev_1",
                pmid="123",
                text="Butyrate is associated with Crohn’s disease.",
                score=0.9,
                metadata={"review_status": "auto_accepted"},
            )
        ],
    )

    assert "Butyrate is associated with Crohn’s disease" in answer.direct_answer
    assert "PMID 123" in answer.direct_answer
    assert answer.evidence[0].evidence_id == "ev_1"


def test_retriever_combines_vector_hits_with_stored_evidence(tmp_path):
    repo = DuckDBRepository(tmp_path / "test.duckdb")
    repo.initialize()
    index = ChromaEvidenceIndex(path=tmp_path / "chroma", collection_name="retrieval_test")
    chunk = EvidenceChunk(
        evidence_id="ev_1",
        pmid="123",
        chunk_index=0,
        text="Butyrate is associated with Crohn’s disease.",
        section="abstract",
        char_start=0,
        char_end=44,
    )
    repo.upsert_evidence_chunks([chunk])
    index.add_chunks([chunk])

    retriever = GraphRAGRetriever(repo=repo, evidence_index=index)
    hits = retriever.retrieve("butyrate Crohn", top_k=1)

    assert hits[0].evidence_id == "ev_1"
    assert hits[0].pmid == "123"
