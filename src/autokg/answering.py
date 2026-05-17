from __future__ import annotations

from autokg.models import Answer, RetrievalHit


class TemplateAnswerer:
    def answer(self, question: str, hits: list[RetrievalHit]) -> Answer:
        if not hits:
            return Answer(
                question=question,
                direct_answer="I did not find enough evidence in the local abstract index to answer this question.",
                evidence=[],
                review_notes=["insufficient_evidence"],
            )
        evidence_lines = []
        review_notes = []
        for hit in hits:
            status = hit.metadata.get("review_status")
            status_text = f"; review_status={status}" if status else ""
            evidence_lines.append(f"PMID {hit.pmid}: {hit.text}{status_text}")
            if status and status != "auto_accepted":
                review_notes.append(f"{hit.evidence_id}: {status}")
        return Answer(
            question=question,
            direct_answer="\n".join(evidence_lines),
            evidence=hits,
            review_notes=review_notes,
        )
