from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}


def load_images(file_path: str | Path, dpi: int = 300) -> list[Image.Image]:
    """Load a PDF or image file and return a list of PIL Images (one per page)."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_to_images(path, dpi)
    elif suffix in SUPPORTED_IMAGE_EXTENSIONS:
        return [Image.open(path).convert("RGB")]
    else:
        raise ValueError(
            f"Unsupported file format '{suffix}'. "
            f"Supported: .pdf, {', '.join(sorted(SUPPORTED_IMAGE_EXTENSIONS))}"
        )


def _pdf_to_images(pdf_path: Path, dpi: int) -> list[Image.Image]:
    doc = fitz.open(str(pdf_path))
    images: list[Image.Image] = []
    zoom = dpi / 72  # fitz default resolution is 72 DPI
    matrix = fitz.Matrix(zoom, zoom)
    for page in doc:
        pix = page.get_pixmap(matrix=matrix)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    doc.close()
    return images
