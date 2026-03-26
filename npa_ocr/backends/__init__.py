import importlib

from ..config import MODEL_REGISTRY, NpaOcrConfig
from .base import BaseBackend


def get_backend(config: NpaOcrConfig) -> BaseBackend:
    """Instantiate the model backend specified in config."""
    info = MODEL_REGISTRY[config.model_name]
    module = importlib.import_module(info["backend_module"])
    cls = getattr(module, info["class_name"])
    return cls(
        model_id=info["hf_id"],
        device=config.device,
        dtype=config.dtype,
        max_new_tokens=config.max_new_tokens,
        temperature=config.temperature,
        quantize_4bit=config.quantize_4bit,
    )
