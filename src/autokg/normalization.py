from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from autokg.models import DefinitionSource, KGEdge, KGNode, NormalizationStatus, ValidatedTriplet
from autokg.review import ReviewDecision


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.blake2b("|".join(parts).encode(), digest_size=10).hexdigest()
    return f"{prefix}_{digest}"


def _canonical_key(name: str, category: str) -> str:
    return f"{name.strip().casefold()}|{category.strip().casefold()}"


def _definition(extracted: str, generated: str) -> tuple[str, DefinitionSource]:
    if extracted != "NA":
        return extracted, DefinitionSource.EXTRACTED
    if generated != "NA":
        return generated, DefinitionSource.GENERATED
    return "NA", DefinitionSource.NA


def _pathway(extracted: str, generated: str) -> str:
    return extracted if extracted != "NA" else generated


@dataclass
class NormalizationResult:
    nodes: list[KGNode] = field(default_factory=list)
    edges: list[KGEdge] = field(default_factory=list)


class LocalNormalizer:
    def normalize(
        self,
        triplets: list[ValidatedTriplet],
        decisions: list[ReviewDecision],
    ) -> NormalizationResult:
        decision_by_id = {decision.triplet_id: decision for decision in decisions}
        nodes_by_key: dict[str, KGNode] = {}
        edges: list[KGEdge] = []
        for validated in triplets:
            triplet = validated.triplet
            source_node = self._node(
                nodes_by_key,
                name=triplet.source,
                category=triplet.source_category,
                entity_type=triplet.source_type,
                identifier=triplet.source_identifier,
                extracted_definition=triplet.source_extracted_definition,
                generated_definition=triplet.source_generated_definition,
            )
            target_node = self._node(
                nodes_by_key,
                name=triplet.target,
                category=triplet.target_category,
                entity_type=triplet.target_type,
                identifier=triplet.target_identifier,
                extracted_definition=triplet.target_extracted_definition,
                generated_definition=triplet.target_generated_definition,
            )
            decision = decision_by_id[validated.triplet_id]
            edges.append(
                KGEdge(
                    edge_id=_stable_id(
                        "edge",
                        validated.evidence_id,
                        source_node.node_id,
                        triplet.relationship,
                        target_node.node_id,
                    ),
                    subject_id=source_node.node_id,
                    predicate_label=triplet.relationship_label,
                    predicate_text=triplet.relationship,
                    object_id=target_node.node_id,
                    evidence_id=validated.evidence_id,
                    pmid=validated.pmid,
                    species=triplet.species,
                    basis=triplet.basis,
                    experimental_context=triplet.experimental_context,
                    pathway_or_mechanism=_pathway(
                        triplet.extracted_associated_biological_pathway_or_mechanism,
                        triplet.generated_associated_biological_pathway_or_mechanism,
                    ),
                    review_status=decision.status,
                    confidence_flags=decision.flags,
                )
            )
        return NormalizationResult(nodes=list(nodes_by_key.values()), edges=edges)

    def _node(
        self,
        nodes_by_key: dict[str, KGNode],
        *,
        name: str,
        category: str,
        entity_type: str,
        identifier: str,
        extracted_definition: str,
        generated_definition: str,
    ) -> KGNode:
        key = _canonical_key(name, category)
        if key in nodes_by_key:
            return nodes_by_key[key]
        definition, definition_source = _definition(extracted_definition, generated_definition)
        node = KGNode(
            node_id=_stable_id("node", key),
            canonical_name=name,
            category=category,
            entity_type=entity_type,
            identifier=identifier,
            definition=definition,
            definition_source=definition_source,
            normalization_status=NormalizationStatus.LOCAL_EXACT,
        )
        nodes_by_key[key] = node
        return node
