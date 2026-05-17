from __future__ import annotations

import hashlib
import re

from autokg.models import EvidenceChunk, Paper

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?](?:\s+|$)|[^.!?]+$")


def _stable_evidence_id(pmid: str, chunk_index: int, text: str) -> str:
    digest = hashlib.blake2b(f"{pmid}|{chunk_index}|{text}".encode(), digest_size=10).hexdigest()
    return f"ev_{digest}"


def _sentence_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for match in _SENTENCE_RE.finditer(text):
        sentence = match.group(0).strip()
        if sentence:
            spans.append((match.start(), match.end(), sentence))
    return spans


def build_evidence_chunks(paper: Paper) -> list[EvidenceChunk]:
    chunks: list[EvidenceChunk] = []
    for index, (start, end, sentence) in enumerate(_sentence_spans(paper.abstract)):
        chunks.append(
            EvidenceChunk(
                evidence_id=_stable_evidence_id(paper.pmid, index, sentence),
                pmid=paper.pmid,
                chunk_index=index,
                text=sentence,
                section="abstract",
                char_start=start,
                char_end=end,
            )
        )
    return chunks
