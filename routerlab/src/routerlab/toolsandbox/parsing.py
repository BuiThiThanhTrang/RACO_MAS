from __future__ import annotations

import json
import re

from .contracts import Artifact


STATUSES = {"useful", "needs_input", "complete", "infeasible", "unverified", "no_progress"}
OBSERVATION_LIMIT = 3
ARTIFACT_PROPERTIES = {
    "artifact_type": {"type": "string", "enum": ["capability_report"]},
    "status": {"type": "string", "enum": sorted(STATUSES)},
    "observations": {"type": "array", "items": {"type": "string"}, "maxItems": OBSERVATION_LIMIT},
    "resolved_requirements": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
    "unresolved_requirements": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
    "message_to_user": {"type": ["string", "null"]},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
}
ARTIFACT_SCHEMA = {
    "type": "object",
    "properties": ARTIFACT_PROPERTIES,
    "required": list(ARTIFACT_PROPERTIES),
    "additionalProperties": False,
}


def _object(text: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError("Executor output contains no JSON object")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("Executor output must be a JSON object")
    return value


def _strings(value, *, limit: int = 8) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(dict.fromkeys(
        item.strip()[:600] for item in value if isinstance(item, str) and item.strip()
    ))[:limit]


def parse_artifact(text: str, role: str, *, artifact_id: str,
                   evidence_refs: tuple[str, ...], strict: bool = False) -> Artifact:
    if strict:
        from jsonschema import ValidationError, validate

        value = json.loads(text)
        try:
            validate(value, ARTIFACT_SCHEMA)
        except ValidationError as exc:
            raise ValueError(f"Executor artifact schema: {exc.message}") from exc
    else:
        value = _object(text)
    status = value.get("status")
    if not isinstance(status, str) or status not in STATUSES:
        raise ValueError(f"Artifact status must be one of {sorted(STATUSES)}")
    message = value.get("message_to_user")
    confidence = value.get("confidence", 0.0)
    confidence = max(0.0, min(1.0, float(confidence))) if isinstance(confidence, (int, float)) else 0.0
    return Artifact(
        artifact_id=artifact_id,
        artifact_type=str(value.get("artifact_type") or "capability_report")[:80],
        producer=role,
        status=status,
        observations=_strings(value.get("observations"), limit=OBSERVATION_LIMIT),
        resolved_requirements=_strings(value.get("resolved_requirements")),
        unresolved_requirements=_strings(value.get("unresolved_requirements")),
        evidence_refs=evidence_refs,
        message_to_user=message.strip()[:1000] if isinstance(message, str) and message.strip() else None,
        confidence=confidence,
    )
