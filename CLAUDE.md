# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`npa_ocr` is a Python package that extracts structured data from scanned prescription documents (PDFs and PNGs) using open-source Vision Language Models. It supports three VLM backends — Qwen2.5-VL-7B (primary), Florence-2, and Phi-3-vision — all commercially free and designed to run on V100 32GB GPUs.

## Commands

```bash
# Install in development mode
pip install -e .
pip install -e ".[all]"          # includes Florence deps + bitsandbytes

# Run on a file
npa-ocr prescription.pdf                        # default: Qwen2.5-VL-7B
npa-ocr prescription.png --model florence        # lightweight Florence-2
npa-ocr prescription.pdf --model phi3 -o out.json
python -m npa_ocr prescription.pdf

# With 4-bit quantization (for limited VRAM)
npa-ocr prescription.pdf --quantize
```

## Architecture

The pipeline is: **input file → image conversion → VLM inference → output parsing → structured JSON**.

- **`schema.py`** — Pydantic models (`PrescriptionData`, `ExtractionResult`). All 15 extraction fields are `Optional[str]` because scanned prescriptions are messy.
- **`config.py`** — `NpaOcrConfig` dataclass + `MODEL_REGISTRY` mapping short names (`qwen`, `florence`, `phi3`) to HuggingFace model IDs. Auto-detects dtype (float16 for V100, bfloat16 for Ampere+).
- **`pdf.py`** — Converts PDFs to PIL Images via PyMuPDF at 300 DPI. Also handles PNG/JPG input directly.
- **`prompt.py`** — Single extraction prompt template asking VLMs to return a JSON object with all prescription fields.
- **`backends/`** — Each backend implements `BaseBackend` with `load_model()` and `extract()` methods:
  - `qwen.py` — Qwen2.5-VL-7B via `Qwen2_5_VLForConditionalGeneration` + `qwen_vl_utils`. Uses `device_map="auto"`.
  - `florence.py` — Florence-2 uses `<OCR>` task token (not the shared prompt). Returns raw OCR text with a `__FLORENCE_OCR__` marker for heuristic parsing.
  - `phi3.py` — Phi-3-vision uses `<|image_1|>` placeholder in the chat template.
  - `__init__.py` — `get_backend()` factory using `MODEL_REGISTRY`.
- **`parser.py`** — Two parsing paths: JSON extraction (Qwen/Phi3) and regex heuristic extraction (Florence). JSON parser handles markdown code fences.
- **`__init__.py`** — Public API: `extract()` returns `list[ExtractionResult]`, `extract_to_json()` returns a JSON string.
- **`cli.py`** — argparse CLI entry point registered as `npa-ocr`.

## Key Design Decisions

- V100 (Volta) does not support bfloat16 natively — dtype defaults to float16 based on `torch.cuda.get_device_capability()`.
- Florence-2 cannot follow free-form prompts; it uses task tokens. Its output goes through a separate regex-based field extraction path in `parser.py`.
- Each PDF page is processed independently (prescriptions are typically 1-2 pages).
- Model is loaded once, reused across all pages, then unloaded.
