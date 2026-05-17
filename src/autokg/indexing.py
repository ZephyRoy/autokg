from __future__ import annotations

import hashlib
import re
from pathlib import Path

import chromadb
import numpy as np

from autokg.models import EvidenceChunk, RetrievalHit

_TOKEN_RE = re.compile(r"[A-Za-z0-9κβα\-]+")


class HashEmbedder:
    def __init__(self, dimensions: int = 64) -> None:
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        tokens = [token.casefold() for token in _TOKEN_RE.findall(text)]
        for token in tokens:
            digest = hashlib.blake2b(token.encode(), digest_size=4).digest()
            index = int.from_bytes(digest, "big") % self.dimensions
            vector[index] += 1.0
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector.astype(float).tolist()


class ChromaEvidenceIndex:
    def __init__(
        self,
        path: Path,
        collection_name: str = "evidence_chunks",
        embedder: HashEmbedder | None = None,
    ) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or HashEmbedder()
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(collection_name)

    def add_chunks(self, chunks: list[EvidenceChunk]) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[chunk.evidence_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=[self.embedder.embed(chunk.text) for chunk in chunks],
            metadatas=[
                {"pmid": chunk.pmid, "section": chunk.section, "chunk_index": chunk.chunk_index}
                for chunk in chunks
            ],
        )

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        result = self.collection.query(
            query_embeddings=[self.embedder.embed(query)],
            n_results=top_k,
        )
        hits: list[RetrievalHit] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        distances = result.get("distances", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        for evidence_id, text, distance, metadata in zip(ids, docs, distances, metadatas, strict=False):
            metadata = metadata or {}
            hits.append(
                RetrievalHit(
                    evidence_id=evidence_id,
                    pmid=str(metadata.get("pmid", "")),
                    text=text,
                    score=1.0 / (1.0 + float(distance)),
                    metadata=dict(metadata),
                )
            )
        return hits
