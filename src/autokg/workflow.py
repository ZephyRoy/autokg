from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, field_validator

from autokg.answering import TemplateAnswerer
from autokg.artifacts import write_raw_llm_call
from autokg.audit import build_audit_report
from autokg.evidence import build_evidence_chunks
from autokg.extraction import ExtractionRunner
from autokg.indexing import ChromaEvidenceIndex
from autokg.llm import LLMClient
from autokg.models import Answer, EdgeProvenance, EvidenceChunk, Paper, RawExtraction, ValidatedTriplet
from autokg.normalization import LocalNormalizer
from autokg.retrieval import GraphRAGRetriever
from autokg.review import ReviewDecision, classify_review_status
from autokg.storage import DuckDBRepository
from autokg.validation import validate_raw_extraction


class WorkflowInputs(BaseModel):
    query: str
    question: str
    papers: list[Paper]
    dry_run: bool = False
    max_chunks: int | None = None

    @field_validator("max_chunks")
    @classmethod
    def _validate_max_chunks(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError("max_chunks must be non-negative")
        return value


class WorkflowResult(BaseModel):
    answer: Answer | None
    audit_report: dict


class WorkflowState(TypedDict, total=False):
    query: str
    question: str
    papers: list[Paper]
    dry_run: bool
    max_chunks: int | None
    evidence_chunks: list[EvidenceChunk]
    raw_extractions: list[RawExtraction]
    validated_triplets: list[ValidatedTriplet]
    review_decisions: list[ReviewDecision]
    answer: Answer
    audit_report: dict


class GraphRAGWorkflow:
    def __init__(
        self,
        data_dir: Path,
        prompt_path: Path,
        llm: LLMClient,
        *,
        save_raw_llm: bool = False,
    ) -> None:
        self.data_dir = data_dir
        self.repo = DuckDBRepository(data_dir / "autokg.duckdb")
        self.repo.initialize()
        self.index = ChromaEvidenceIndex(data_dir / "chroma")
        self.extractor = ExtractionRunner(prompt_path=prompt_path, llm=llm, prompt_version="local-file")
        self.normalizer = LocalNormalizer()
        self.answerer = TemplateAnswerer()
        self.save_raw_llm = save_raw_llm
        self.graph = self._build_graph()

    def run(self, inputs: WorkflowInputs) -> WorkflowResult:
        state = self.graph.invoke(
            {
                "query": inputs.query,
                "question": inputs.question,
                "papers": inputs.papers,
                "dry_run": inputs.dry_run,
                "max_chunks": inputs.max_chunks,
            }
        )
        return WorkflowResult(answer=state.get("answer"), audit_report=state.get("audit_report", {}))

    def _build_graph(self):
        graph = StateGraph(WorkflowState)
        graph.add_node("store_papers", self._store_papers)
        graph.add_node("build_evidence_chunks", self._build_evidence_chunks)
        graph.add_node("extract_triples", self._extract_triples)
        graph.add_node("validate_extractions", self._validate_extractions)
        graph.add_node("classify_review_status", self._classify_review_status)
        graph.add_node("normalize_entities", self._normalize_entities)
        graph.add_node("build_or_update_indexes", self._build_or_update_indexes)
        graph.add_node("retrieve_and_answer", self._retrieve_and_answer)
        graph.add_node("audit_run", self._audit_run)
        graph.set_entry_point("store_papers")
        graph.add_edge("store_papers", "build_evidence_chunks")
        graph.add_edge("build_evidence_chunks", "extract_triples")
        graph.add_edge("extract_triples", "validate_extractions")
        graph.add_edge("validate_extractions", "classify_review_status")
        graph.add_edge("classify_review_status", "normalize_entities")
        graph.add_edge("normalize_entities", "build_or_update_indexes")
        graph.add_edge("build_or_update_indexes", "retrieve_and_answer")
        graph.add_edge("retrieve_and_answer", "audit_run")
        graph.add_edge("audit_run", END)
        return graph.compile()

    def _store_papers(self, state: WorkflowState) -> WorkflowState:
        self.repo.upsert_papers(state["papers"])
        return {}

    def _build_evidence_chunks(self, state: WorkflowState) -> WorkflowState:
        chunks = [chunk for paper in state["papers"] for chunk in build_evidence_chunks(paper)]
        max_chunks = state.get("max_chunks")
        if max_chunks is not None:
            chunks = chunks[:max_chunks]
        if chunks:
            self.repo.upsert_evidence_chunks(chunks)
        return {"evidence_chunks": chunks}

    def _extract_triples(self, state: WorkflowState) -> WorkflowState:
        if state.get("dry_run", False):
            return {"raw_extractions": []}
        calls = [self.extractor.extract_safe(chunk) for chunk in state["evidence_chunks"]]
        if self.save_raw_llm:
            raw_dir = self.data_dir / "extraction" / "raw_llm"
            for call in calls:
                write_raw_llm_call(
                    raw_dir,
                    raw=call.raw_extraction,
                    prompt=call.prompt,
                    response=call.response,
                )
        return {"raw_extractions": [call.raw_extraction for call in calls]}

    def _validate_extractions(self, state: WorkflowState) -> WorkflowState:
        validated: list[ValidatedTriplet] = []
        updated_raws: list[RawExtraction] = []
        for raw in state["raw_extractions"]:
            if raw.parse_status == "llm_failed":
                updated_raws.append(raw)
                continue
            result = validate_raw_extraction(raw)
            validated.extend(result.validated)
            updated_raws.append(
                raw.model_copy(
                    update={
                        "parse_status": result.parse_status,
                        "schema_status": result.schema_status,
                    }
                )
            )
        if updated_raws:
            self.repo.insert_raw_extractions(updated_raws)
        return {"raw_extractions": updated_raws, "validated_triplets": validated}

    def _classify_review_status(self, state: WorkflowState) -> WorkflowState:
        decisions = [classify_review_status(triplet) for triplet in state["validated_triplets"]]
        return {"review_decisions": decisions}

    def _normalize_entities(self, state: WorkflowState) -> WorkflowState:
        result = self.normalizer.normalize(state["validated_triplets"], state["review_decisions"])
        if result.nodes:
            self.repo.upsert_nodes(result.nodes)
        if result.edges:
            self.repo.upsert_edges(result.edges)
        evidence_by_id = {chunk.evidence_id: chunk for chunk in state["evidence_chunks"]}
        provenance = [
            EdgeProvenance(
                edge_id=edge.edge_id,
                evidence_id=edge.evidence_id,
                source_text=evidence_by_id[edge.evidence_id].text,
                extraction_span_or_sentence=evidence_by_id[edge.evidence_id].text,
            )
            for edge in result.edges
            if edge.evidence_id in evidence_by_id
        ]
        if provenance:
            self.repo.upsert_edge_provenance(provenance)
        return {}

    def _build_or_update_indexes(self, state: WorkflowState) -> WorkflowState:
        self.index.add_chunks(state["evidence_chunks"])
        return {}

    def _retrieve_and_answer(self, state: WorkflowState) -> WorkflowState:
        retriever = GraphRAGRetriever(repo=self.repo, evidence_index=self.index)
        hits = retriever.retrieve(state["question"], top_k=5)
        return {"answer": self.answerer.answer(state["question"], hits)}

    def _audit_run(self, state: WorkflowState) -> WorkflowState:
        return {"audit_report": build_audit_report(self.repo)}
