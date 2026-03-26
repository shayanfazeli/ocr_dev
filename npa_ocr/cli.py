import argparse
import sys
from pathlib import Path

from .config import MODEL_REGISTRY, NpaOcrConfig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="npa-ocr",
        description="Extract structured data from scanned prescription documents.",
    )
    parser.add_argument("file", help="Path to PDF or image file")
    parser.add_argument(
        "--model",
        choices=list(MODEL_REGISTRY),
        default="qwen",
        help="VLM backend to use (default: qwen)",
    )
    parser.add_argument("--device", default="cuda", help="Device (default: cuda)")
    parser.add_argument("--dtype", default="", help="Torch dtype (auto-detected if omitted)")
    parser.add_argument("--dpi", type=int, default=300, help="PDF rasterization DPI (default: 300)")
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Enable 4-bit quantization (for large models on limited VRAM)",
    )
    parser.add_argument(
        "-o", "--output",
        help="Output JSON file path (default: stdout)",
    )
    args = parser.parse_args(argv)

    if not Path(args.file).exists():
        print(f"Error: file not found: {args.file}", file=sys.stderr)
        sys.exit(1)

    config = NpaOcrConfig(
        model_name=args.model,
        device=args.device,
        dtype=args.dtype,
        pdf_dpi=args.dpi,
        quantize_4bit=args.quantize,
    )

    from . import extract_to_json

    result_json = extract_to_json(args.file, config)

    if args.output:
        Path(args.output).write_text(result_json)
        print(f"Results written to {args.output}", file=sys.stderr)
    else:
        print(result_json)


if __name__ == "__main__":
    main()
