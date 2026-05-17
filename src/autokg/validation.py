from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import orjson
from pydantic import ValidationError

from autokg.models import ExtractedTriplet, RawExtraction, ValidatedTriplet


@dataclass
class ValidationResult:
    raw_extraction: RawExtraction
    validated: list[ValidatedTriplet] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    parse_status: str = "not_parsed"
    schema_status: str = "not_validated"
    repaired: bool = False


def _triplet_id(evidence_id: str, index: int, triplet: ExtractedTriplet) -> str:
    payload = f"{evidence_id}|{index}|{triplet.source}|{triplet.relationship}|{triplet.target}"
    digest = hashlib.blake2b(payload.encode(), digest_size=10).hexdigest()
    return f"tri_{digest}"


def _loads_json_array(raw_json: str) -> list[Any]:
    loaded = orjson.loads(raw_json)
    if not isinstance(loaded, list):
        raise ValueError("extraction output must be a JSON array")
    return loaded


def validate_raw_extraction(raw: RawExtraction) -> ValidationResult:
    result = ValidationResult(raw_extraction=raw)
    try:
        items = _loads_json_array(raw.raw_json)
    except Exception as exc:
        result.parse_status = "parse_failed"
        result.schema_status = "not_validated"
        result.errors.append(str(exc))
        return result

    result.parse_status = "parsed"
    for index, item in enumerate(items):
        try:
            triplet = ExtractedTriplet.model_validate(item)
        except ValidationError as exc:
            result.errors.append(str(exc))
            continue
        result.validated.append(
            ValidatedTriplet(
                triplet_id=_triplet_id(raw.evidence_id, index, triplet),
                evidence_id=raw.evidence_id,
                pmid=raw.pmid,
                triplet=triplet,
                repaired=False,
            )
        )
    result.schema_status = "valid" if result.validated and not result.errors else "invalid"
    return result
