from autokg.models import ExtractedTriplet, ReviewStatus, ValidatedTriplet
from autokg.normalization import LocalNormalizer
from autokg.review import ReviewDecision


def validated_triplet() -> ValidatedTriplet:
    triplet = ExtractedTriplet(
        source="butyrate",
        source_identifier="NA",
        source_type="short-chain fatty acid",
        source_category="Metabolite",
        source_extracted_definition="NA",
        source_generated_definition="Butyrate is a microbial short-chain fatty acid.",
        relationship="is associated with",
        relationship_label="[Association / Interaction / Binding]",
        target="Crohn’s disease",
        target_identifier="NA",
        target_type="inflammatory bowel disease",
        target_category="Disease",
        target_extracted_definition="NA",
        target_generated_definition="Crohn’s disease is a chronic inflammatory bowel disease.",
        species="Homo sapiens",
        basis="16S rRNA sequencing",
        experimental_context="in vivo::human_cohort (Homo sapiens)",
        extracted_associated_biological_pathway_or_mechanism="NA",
        generated_associated_biological_pathway_or_mechanism="immune response",
    )
    return ValidatedTriplet(triplet_id="tri_1", evidence_id="ev_1", pmid="123", triplet=triplet)


def test_normalizer_creates_stable_nodes_and_edge():
    normalizer = LocalNormalizer()
    result = normalizer.normalize(
        [validated_triplet()],
        [ReviewDecision(triplet_id="tri_1", status=ReviewStatus.AUTO_ACCEPTED, flags=[])],
    )

    assert len(result.nodes) == 2
    assert len(result.edges) == 1
    edge = result.edges[0]
    assert edge.edge_id.startswith("edge_")
    assert edge.review_status == ReviewStatus.AUTO_ACCEPTED
    assert edge.pathway_or_mechanism == "immune response"
    assert edge.confidence_flags == []
    assert result.nodes[0].node_id.startswith("node_")


def test_normalizer_reuses_same_node_for_same_name_category():
    normalizer = LocalNormalizer()
    first = validated_triplet()
    second = validated_triplet().model_copy(update={"triplet_id": "tri_2", "evidence_id": "ev_2"})

    result = normalizer.normalize(
        [first, second],
        [
            ReviewDecision(triplet_id="tri_1", status=ReviewStatus.AUTO_ACCEPTED, flags=[]),
            ReviewDecision(triplet_id="tri_2", status=ReviewStatus.AUTO_ACCEPTED, flags=[]),
        ],
    )

    node_ids = {node.node_id for node in result.nodes}
    assert len(node_ids) == 2
    assert len(result.edges) == 2
