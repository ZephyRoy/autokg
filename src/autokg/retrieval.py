from __future__ import annotations

from autokg.indexing import ChromaEvidenceIndex
from autokg.models import RetrievalHit
from autokg.storage import DuckDBRepository


class GraphRAGRetriever:
    def __init__(self, repo: DuckDBRepository, evidence_index: ChromaEvidenceIndex) -> None:
        self.repo = repo
        self.evidence_index = evidence_index

    def retrieve(self, question: str, top_k: int = 5) -> list[RetrievalHit]:
        hits = self.evidence_index.search(question, top_k=top_k)
        enriched: list[RetrievalHit] = []
        with self.repo.connect() as con:
            for hit in hits:
                edge_rows = con.execute(
                    """
                    SELECT review_status, predicate_text, predicate_label
                    FROM kg_edges
                    WHERE evidence_id = ?
                    ORDER BY review_status
                    LIMIT 3
                    """,
                    [hit.evidence_id],
                ).fetchall()
                metadata = dict(hit.metadata)
                if edge_rows:
                    metadata["review_status"] = edge_rows[0][0]
                    metadata["kg_predicates"] = [row[1] for row in edge_rows]
                    metadata["kg_labels"] = [row[2] for row in edge_rows]
                enriched.append(hit.model_copy(update={"metadata": metadata}))
        return enriched
