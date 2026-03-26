"""npa_ocr - Extract structured data from scanned prescription documents."""

import json

from .config import NpaOcrConfig
from .schema import ExtractionResult, PrescriptionData

__all__ = [
    "extract",
    "extract_to_json",
    "NpaOcrConfig",
    "ExtractionResult",
    "PrescriptionData",
]


def extract(
    file_path: str,
    config: NpaOcrConfig | None = None,
) -> list[ExtractionResult]:
    """Extract prescription data from a PDF or image file.

    Returns one ExtractionResult per page.
    """
    from .backends import get_backend
    from .parser import parse_model_output
    from .pdf import load_images
    from .prompt import EXTRACTION_PROMPT

    config = config or NpaOcrConfig()
    images = load_images(file_path, dpi=config.pdf_dpi)

    backend = get_backend(config)
    backend.load_model()

    results: list[ExtractionResult] = []
    try:
        for page_num, image in enumerate(images, start=1):
            raw_output = backend.extract(image, EXTRACTION_PROMPT)
            parsed = parse_model_output(raw_output)
            results.append(
                ExtractionResult(
                    source_file=str(file_path),
                    page_number=page_num,
                    data=parsed,
                    raw_model_output=raw_output,
                )
            )
    finally:
        backend.unload()

    return results


def extract_to_json(
    file_path: str,
    config: NpaOcrConfig | None = None,
) -> str:
    """Same as extract() but returns a JSON string."""
    results = extract(file_path, config)
    return json.dumps([r.model_dump() for r in results], indent=2)
