from pathlib import Path

from autokg.evidence import build_evidence_chunks
from autokg.extraction import ExtractionRunner, load_prompt_template
from autokg.llm import LLMProviderError, LLMResponse, StaticLLMClient
from autokg.models import Paper


def test_load_prompt_template_contains_text_placeholder():
    prompt = load_prompt_template(Path("extraction_prompt.md"))

    assert "{TEXT}" in prompt
    assert "Return **only valid JSON**" in prompt


def test_extraction_runner_records_raw_json():
    paper = Paper(
        pmid="123",
        title="Title",
        abstract="Butyrate inhibits NF-κB signaling.",
        source_query="query",
    )
    chunk = build_evidence_chunks(paper)[0]
    llm = StaticLLMClient('[{"source":"butyrate"}]', model="fake-extractor")
    runner = ExtractionRunner(prompt_path=Path("extraction_prompt.md"), llm=llm, prompt_version="test")

    raw = runner.extract(chunk)

    assert raw.evidence_id == chunk.evidence_id
    assert raw.pmid == "123"
    assert raw.model == "fake-extractor"
    assert raw.prompt_version == "test"
    assert raw.raw_json == '[{"source":"butyrate"}]'
    assert raw.parse_status == "not_parsed"
    assert "Butyrate inhibits NF-κB signaling." in llm.prompts[0]


class MetadataLLMClient:
    model = "metadata-model"

    def complete(self, prompt: str) -> str:
        return self.complete_with_metadata(prompt).text

    def complete_with_metadata(self, prompt: str) -> LLMResponse:
        return LLMResponse(
            text="[]",
            provider="anthropic",
            model=self.model,
            input_tokens=9,
            output_tokens=2,
            latency_ms=333,
        )


class FailingLLMClient:
    model = "failing-model"

    def complete(self, prompt: str) -> str:
        raise LLMProviderError("provider unavailable")

    def complete_with_metadata(self, prompt: str) -> LLMResponse:
        raise LLMProviderError("provider unavailable")


def test_extraction_runner_records_provider_metadata():
    paper = Paper(pmid="123", title="Title", abstract="Butyrate increased.", source_query="query")
    chunk = build_evidence_chunks(paper)[0]
    runner = ExtractionRunner(Path("extraction_prompt.md"), MetadataLLMClient(), prompt_version="test")

    call = runner.extract_call(chunk)

    assert call.raw_extraction.raw_json == "[]"
    assert call.raw_extraction.provider == "anthropic"
    assert call.raw_extraction.input_tokens == 9
    assert call.raw_extraction.output_tokens == 2
    assert call.raw_extraction.latency_ms == 333
    assert "Butyrate increased." in call.prompt


def test_extraction_runner_converts_failure_to_raw_extraction():
    paper = Paper(pmid="123", title="Title", abstract="Butyrate increased.", source_query="query")
    chunk = build_evidence_chunks(paper)[0]
    runner = ExtractionRunner(Path("extraction_prompt.md"), FailingLLMClient(), prompt_version="test")

    call = runner.extract_safe(chunk)

    assert call.raw_extraction.raw_json == ""
    assert call.raw_extraction.parse_status == "llm_failed"
    assert call.raw_extraction.schema_status == "not_validated"
    assert call.raw_extraction.error_summary == "provider unavailable"
    assert call.response is None
