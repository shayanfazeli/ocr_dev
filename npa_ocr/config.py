from dataclasses import dataclass, field


MODEL_REGISTRY: dict[str, dict] = {
    "qwen": {
        "hf_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "backend_module": "npa_ocr.backends.qwen",
        "class_name": "QwenBackend",
    },
    "florence": {
        "hf_id": "microsoft/Florence-2-large",
        "backend_module": "npa_ocr.backends.florence",
        "class_name": "FlorenceBackend",
    },
    "phi3": {
        "hf_id": "microsoft/Phi-3-vision-128k-instruct",
        "backend_module": "npa_ocr.backends.phi3",
        "class_name": "Phi3Backend",
    },
}


def _default_dtype() -> str:
    """Return float16 for V100 (no native bfloat16), bfloat16 otherwise."""
    try:
        import torch
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability()
            if major < 8:  # Volta (7.x) and older
                return "float16"
        return "bfloat16"
    except ImportError:
        return "float32"


@dataclass
class NpaOcrConfig:
    model_name: str = "qwen"
    device: str = "cuda"
    dtype: str = ""
    pdf_dpi: int = 300
    max_new_tokens: int = 2048
    temperature: float = 0.1
    quantize_4bit: bool = False

    def __post_init__(self):
        if not self.dtype:
            self.dtype = _default_dtype()
        if self.model_name not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model '{self.model_name}'. "
                f"Choose from: {', '.join(MODEL_REGISTRY)}"
            )
