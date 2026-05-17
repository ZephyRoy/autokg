from __future__ import annotations

import hashlib
from pathlib import Path

from autokg.llm import LLMClient
from autokg.models import EvidenceChunk, RawExtraction


def load_prompt_template(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _raw_extraction_id(evidence_id: str, model: str, prompt_version: str) -> str:
    digest = hashlib.blake2b(f"{evidence_id}|{model}|{prompt_version}".encode(), digest_size=10).hexdigest()
    return f"raw_{digest}"


class ExtractionRunner:
    def __init__(self, prompt_path: Path, llm: LLMClient, prompt_version: str) -> None:
        self.prompt_path = prompt_path
        self.llm = llm
        self.prompt_version = prompt_version
        self.prompt_template = load_prompt_template(prompt_path)

    def extract(self, chunk: EvidenceChunk) -> RawExtraction:
        prompt = self.prompt_template.replace("{TEXT}", chunk.text)
        raw_json = self.llm.complete(prompt)
        return RawExtraction(
            raw_extraction_id=_raw_extraction_id(chunk.evidence_id, self.llm.model, self.prompt_version),
            evidence_id=chunk.evidence_id,
            pmid=chunk.pmid,
            model=self.llm.model,
            prompt_version=self.prompt_version,
            raw_json=raw_json,
            parse_status="not_parsed",
            schema_status="not_validated",
        )
