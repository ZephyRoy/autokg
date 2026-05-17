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


def _escape_table_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def format_answer_markdown(answer: Answer) -> str:
    relationship_lines: list[str] = []
    evidence_rows = ["| PMID | Review status | Snippet |", "| --- | --- | --- |"]
    for hit in answer.evidence:
        status = str(hit.metadata.get("review_status", "not_classified"))
        predicates = hit.metadata.get("kg_predicates") or []
        for predicate in predicates:
            relationship_lines.append(f"- PMID {hit.pmid}: `{predicate}` ({status})")
        evidence_rows.append(
            "| "
            + " | ".join(
                [
                    _escape_table_cell(hit.pmid),
                    _escape_table_cell(status),
                    _escape_table_cell(hit.text),
                ]
            )
            + " |"
        )
    if not relationship_lines:
        relationship_lines.append("- No extracted KG relationships were attached to the retrieved snippets.")
    review_notes = answer.review_notes or ["No additional review notes."]
    return "\n".join(
        [
            "# Answer",
            "",
            "## Direct answer",
            answer.direct_answer,
            "",
            "## Key extracted relationships",
            *relationship_lines,
            "",
            "## Evidence table",
            *evidence_rows,
            "",
            "## Review notes and limitations",
            *[f"- {note}" for note in review_notes],
            "",
        ]
    )
