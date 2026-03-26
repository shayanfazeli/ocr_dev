import json
import re
from typing import Any

from .schema import PrescriptionData

_FLORENCE_OCR_MARKER = "__FLORENCE_OCR__"


def parse_model_output(raw_output: str) -> PrescriptionData:
    """Parse VLM output into a validated PrescriptionData object."""
    if raw_output.startswith(_FLORENCE_OCR_MARKER):
        return _parse_florence_ocr(raw_output)
    return _parse_json_output(raw_output)


def _parse_json_output(raw: str) -> PrescriptionData:
    """Extract JSON from model output, handling markdown code fences."""
    json_str = _extract_json_string(raw)
    try:
        data = json.loads(json_str)
        return PrescriptionData(**data)
    except (json.JSONDecodeError, TypeError):
        return PrescriptionData(
            confidence_notes=f"Failed to parse model output as JSON. Raw length: {len(raw)}"
        )


def _extract_json_string(raw: str) -> str:
    """Find the JSON object in model output, stripping fences/preamble."""
    # Try markdown code fences first
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if match:
        return match.group(1)
    # Try bare JSON object
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        return match.group(0)
    return raw


# ---------------------------------------------------------------------------
# Florence-2 heuristic parser
# ---------------------------------------------------------------------------

# Patterns map field names to regexes that capture the value.
# These target common prescription label formats.
_FIELD_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("rx_number", re.compile(
        r"(?:rx\s*#?|rx\s*number|prescription\s*(?:no|number|#))\s*[:\-]?\s*(\d{6,12})",
        re.IGNORECASE,
    )),
    ("patient_name", re.compile(
        r"(?:patient|pt|name)\s*[:\-]?\s*([A-Z][a-zA-Z\-']+(?:\s+[A-Z][a-zA-Z\-']+){1,3})",
        re.IGNORECASE,
    )),
    ("patient_dob", re.compile(
        r"(?:d\.?o\.?b\.?|date\s*of\s*birth|birth\s*date)\s*[:\-]?\s*(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})",
        re.IGNORECASE,
    )),
    ("prescriber_name", re.compile(
        r"(?:dr\.?|doctor|prescriber|physician|provider)\s*[:\-]?\s*([A-Z][a-zA-Z\-']+(?:\s+[A-Z][a-zA-Z\-']+){1,3})",
        re.IGNORECASE,
    )),
    ("prescriber_npi", re.compile(
        r"(?:npi)\s*[:\-#]?\s*(\d{10})",
        re.IGNORECASE,
    )),
    ("prescriber_dea", re.compile(
        r"(?:dea)\s*[:\-#]?\s*([A-Z]{2}\d{7})",
        re.IGNORECASE,
    )),
    ("prescription_date", re.compile(
        r"(?:date|written|prescribed)\s*[:\-]?\s*(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})",
        re.IGNORECASE,
    )),
    ("medication_name", re.compile(
        r"(?:medication|drug|med|rx)\s*[:\-]?\s*([A-Za-z][A-Za-z\-]+(?:\s+[A-Za-z\-]+){0,3})",
        re.IGNORECASE,
    )),
    ("medication_strength", re.compile(
        r"(\d+(?:\.\d+)?\s*(?:mg|mcg|ml|g|units?|iu))",
        re.IGNORECASE,
    )),
    ("medication_quantity", re.compile(
        r"(?:qty|quantity|disp|dispense)\s*[:\-#]?\s*(\d+)",
        re.IGNORECASE,
    )),
    ("refills", re.compile(
        r"(?:refill|ref)\s*[:\-#]?\s*(\d+)",
        re.IGNORECASE,
    )),
    ("directions", re.compile(
        r"(?:sig|directions?|instructions?)\s*[:\-]?\s*(.+?)(?:\n|$)",
        re.IGNORECASE,
    )),
    ("daw_code", re.compile(
        r"(?:daw)\s*[:\-#]?\s*(\d)",
        re.IGNORECASE,
    )),
]


def _parse_florence_ocr(raw: str) -> PrescriptionData:
    """Extract fields from raw OCR text using regex heuristics."""
    text = raw.replace(f"{_FLORENCE_OCR_MARKER}\n", "", 1)
    fields: dict[str, Any] = {}
    for field_name, pattern in _FIELD_PATTERNS:
        match = pattern.search(text)
        if match:
            fields[field_name] = match.group(1).strip()
    fields["confidence_notes"] = (
        "Extracted via Florence-2 OCR with heuristic parsing. "
        "Results may be less accurate than VLM-based JSON extraction."
    )
    return PrescriptionData(**fields)
