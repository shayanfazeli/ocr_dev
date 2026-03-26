import torch
from PIL import Image

from .base import BaseBackend

# Marker prefix so the parser knows to use heuristic extraction
_FLORENCE_OCR_MARKER = "__FLORENCE_OCR__"


class FlorenceBackend(BaseBackend):
    def load_model(self) -> None:
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=self._torch_dtype,
            trust_remote_code=True,
        ).to(self.device)
        self.processor = AutoProcessor.from_pretrained(
            self.model_id, trust_remote_code=True
        )

    @torch.inference_mode()
    def extract(self, image: Image.Image, prompt: str) -> str:
        """Florence-2 uses task tokens, not free-form prompts.

        Strategy: run <OCR> to get all text, return with marker for
        heuristic parsing downstream.
        """
        task = "<OCR>"
        inputs = self.processor(
            text=task, images=image, return_tensors="pt"
        ).to(self.device)

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
        )
        raw_text = self.processor.batch_decode(
            output_ids, skip_special_tokens=False
        )[0]
        result = self.processor.post_process_generation(
            raw_text, task=task, image_size=(image.width, image.height)
        )
        ocr_text = result.get(task, "")
        return f"{_FLORENCE_OCR_MARKER}\n{ocr_text}"
