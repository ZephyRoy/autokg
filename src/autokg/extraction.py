from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from autokg.llm import LLMClient, LLMResponse
from autokg.models import EvidenceChunk, RawExtraction


def load_prompt_template(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _raw_extraction_id(evidence_id: str, model: str, prompt_version: str) -> str:
    digest = hashlib.blake2b(f"{evidence_id}|{model}|{prompt_version}".encode(), digest_size=10).hexdigest()
    return f"raw_{digest}"


@dataclass
class ExtractionCall:
    raw_extraction: RawExtraction
    prompt: str
    response: LLMResponse | None = None


class ExtractionRunner:
    def __init__(self, prompt_path: Path, llm: LLMClient, prompt_version: str) -> None:
        self.prompt_path = prompt_path
        self.llm = llm
        self.prompt_version = prompt_version
        self.prompt_template = load_prompt_template(prompt_path)

    def build_prompt(self, chunk: EvidenceChunk) -> str:
        return self.prompt_template.replace("{TEXT}", chunk.text)

    def extract(self, chunk: EvidenceChunk) -> RawExtraction:
        return self.extract_call(chunk).raw_extraction

    def extract_call(self, chunk: EvidenceChunk) -> ExtractionCall:
        prompt = self.build_prompt(chunk)
        if hasattr(self.llm, "complete_with_metadata"):
            response = self.llm.complete_with_metadata(prompt)
        else:
            response = LLMResponse(text=self.llm.complete(prompt), provider="unknown", model=self.llm.model)
        raw = RawExtraction(
            raw_extraction_id=_raw_extraction_id(chunk.evidence_id, response.model, self.prompt_version),
            evidence_id=chunk.evidence_id,
            pmid=chunk.pmid,
            model=response.model,
            prompt_version=self.prompt_version,
            raw_json=response.text,
            parse_status="not_parsed",
            schema_status="not_validated",
            provider=response.provider,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=response.latency_ms,
        )
        return ExtractionCall(raw_extraction=raw, prompt=prompt, response=response)

    def extract_safe(self, chunk: EvidenceChunk) -> ExtractionCall:
        prompt = self.build_prompt(chunk)
        try:
            return self.extract_call(chunk)
        except Exception as exc:
            return ExtractionCall(
                raw_extraction=RawExtraction(
                    raw_extraction_id=_raw_extraction_id(chunk.evidence_id, self.llm.model, self.prompt_version),
                    evidence_id=chunk.evidence_id,
                    pmid=chunk.pmid,
                    model=self.llm.model,
                    prompt_version=self.prompt_version,
                    raw_json="",
                    parse_status="llm_failed",
                    schema_status="not_validated",
                    provider=None,
                    error_summary=str(exc)[:500],
                ),
                prompt=prompt,
                response=None,
            )
