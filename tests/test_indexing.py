from autokg.indexing import ChromaEvidenceIndex, HashEmbedder
from autokg.models import EvidenceChunk


def test_hash_embedder_is_deterministic():
    embedder = HashEmbedder(dimensions=16)

    assert embedder.embed("butyrate inflammation") == embedder.embed("butyrate inflammation")
    assert len(embedder.embed("butyrate inflammation")) == 16


def test_chroma_index_returns_relevant_chunk(tmp_path):
    index = ChromaEvidenceIndex(path=tmp_path / "chroma", collection_name="test_chunks")
    chunks = [
        EvidenceChunk(
            evidence_id="ev_butyrate",
            pmid="1",
            chunk_index=0,
            text="Butyrate is associated with Crohn’s disease.",
            section="abstract",
            char_start=0,
            char_end=45,
        ),
        EvidenceChunk(
            evidence_id="ev_other",
            pmid="2",
            chunk_index=0,
            text="Sequencing depth affects rare taxa detection.",
            section="abstract",
            char_start=0,
            char_end=44,
        ),
    ]

    index.add_chunks(chunks)
    hits = index.search("butyrate Crohn", top_k=1)

    assert hits[0].evidence_id == "ev_butyrate"
    assert hits[0].pmid == "1"
