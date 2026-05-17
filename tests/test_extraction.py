from pathlib import Path

from autokg.evidence import build_evidence_chunks
from autokg.extraction import ExtractionRunner, load_prompt_template
from autokg.llm import StaticLLMClient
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
