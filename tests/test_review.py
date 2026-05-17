from autokg.models import ExtractedTriplet, ReviewStatus, ValidatedTriplet
from autokg.review import classify_review_status


def make_triplet(**overrides: str) -> ValidatedTriplet:
    payload = {
        "source": "butyrate",
        "source_identifier": "NA",
        "source_type": "short-chain fatty acid",
        "source_category": "Metabolite",
        "source_extracted_definition": "NA",
        "source_generated_definition": "Butyrate is a microbial short-chain fatty acid.",
        "relationship": "is associated with",
        "relationship_label": "[Association / Interaction / Binding]",
        "target": "Crohn’s disease",
        "target_identifier": "NA",
        "target_type": "inflammatory bowel disease",
        "target_category": "Disease",
        "target_extracted_definition": "NA",
        "target_generated_definition": "Crohn’s disease is a chronic inflammatory bowel disease.",
        "species": "Homo sapiens",
        "basis": "16S rRNA sequencing",
        "experimental_context": "in vivo::human_cohort (Homo sapiens)",
        "extracted_associated_biological_pathway_or_mechanism": "NA",
        "generated_associated_biological_pathway_or_mechanism": "immune response",
    }
    payload.update(overrides)
    return ValidatedTriplet(
        triplet_id="tri_1",
        evidence_id="ev_1",
        pmid="123",
        triplet=ExtractedTriplet(**payload),
    )


def test_association_triplet_is_auto_accepted():
    decision = classify_review_status(make_triplet())

    assert decision.status == ReviewStatus.AUTO_ACCEPTED
    assert decision.flags == []


def test_treatment_causality_needs_review():
    decision = classify_review_status(
        make_triplet(
            relationship="treatment reduces",
            relationship_label="[Treatment / Exposure / Perturbation / Administration]",
        )
    )

    assert decision.status == ReviewStatus.NEEDS_REVIEW
    assert "disease_or_treatment_causality" in decision.flags


def test_hypothesis_needs_review():
    decision = classify_review_status(
        make_triplet(
            relationship="may reduce",
            relationship_label="[Hypothesis / Assumption / Proposal]",
        )
    )

    assert decision.status == ReviewStatus.NEEDS_REVIEW
    assert "speculative_or_hedged" in decision.flags
