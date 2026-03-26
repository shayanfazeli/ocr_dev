from abc import ABC, abstractmethod

import torch
from PIL import Image


class BaseBackend(ABC):
    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        dtype: str = "float16",
        max_new_tokens: int = 2048,
        temperature: float = 0.1,
        quantize_4bit: bool = False,
    ):
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.quantize_4bit = quantize_4bit
        self._torch_dtype = getattr(torch, dtype, torch.float16)
        self.model = None
        self.processor = None

    @abstractmethod
    def load_model(self) -> None:
        """Load model and processor into GPU memory."""
        ...

    @abstractmethod
    def extract(self, image: Image.Image, prompt: str) -> str:
        """Run inference on a single image. Return raw text output."""
        ...

    def unload(self) -> None:
        """Free GPU memory."""
        import gc
        self.model = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
