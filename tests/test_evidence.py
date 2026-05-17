from autokg.evidence import build_evidence_chunks
from autokg.models import Paper


def test_build_evidence_chunks_splits_abstract_sentences():
    paper = Paper(
        pmid="123",
        title="Butyrate study",
        abstract="Butyrate inhibits NF-κB signaling. Lactobacillus abundance increased.",
        source_query="gut microbiome",
    )

    chunks = build_evidence_chunks(paper)

    assert len(chunks) == 2
    assert chunks[0].pmid == "123"
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == "Butyrate inhibits NF-κB signaling."
    assert chunks[0].section == "abstract"
    assert chunks[0].evidence_id.startswith("ev_")
    assert chunks[1].text == "Lactobacillus abundance increased."


def test_build_evidence_chunks_is_stable_for_same_text():
    paper = Paper(pmid="123", title="Title", abstract="One sentence.", source_query="query")

    first = build_evidence_chunks(paper)[0]
    second = build_evidence_chunks(paper)[0]

    assert first.evidence_id == second.evidence_id
