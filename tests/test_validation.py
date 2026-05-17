import json

from autokg.models import RawExtraction
from autokg.validation import validate_raw_extraction


def raw_extraction(raw_json: str) -> RawExtraction:
    return RawExtraction(
        raw_extraction_id="raw_1",
        evidence_id="ev_1",
        pmid="123",
        model="fake",
        prompt_version="v1",
        raw_json=raw_json,
        parse_status="not_parsed",
        schema_status="not_validated",
    )


def valid_payload() -> list[dict[str, str]]:
    return [
        {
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
    ]


def test_validate_raw_extraction_accepts_valid_triplet_array():
    result = validate_raw_extraction(raw_extraction(json.dumps(valid_payload())))

    assert len(result.validated) == 1
    assert result.parse_status == "parsed"
    assert result.schema_status == "valid"
    assert result.errors == []


def test_validate_raw_extraction_rejects_invalid_json():
    result = validate_raw_extraction(raw_extraction("not json"))

    assert result.validated == []
    assert result.parse_status == "parse_failed"
    assert result.schema_status == "not_validated"
    assert result.errors


def test_validate_raw_extraction_records_schema_errors():
    payload = valid_payload()
    payload[0]["relationship_label"] = "Association"

    result = validate_raw_extraction(raw_extraction(json.dumps(payload)))

    assert result.validated == []
    assert result.parse_status == "parsed"
    assert result.schema_status == "invalid"
    assert "relationship_label" in result.errors[0]
