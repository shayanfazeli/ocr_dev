import torch
from PIL import Image

from .base import BaseBackend


class Phi3Backend(BaseBackend):
    def load_model(self) -> None:
        from transformers import AutoModelForCausalLM, AutoProcessor

        load_kwargs: dict = {
            "torch_dtype": self._torch_dtype,
            "trust_remote_code": True,
            "device_map": "auto",
        }
        if self.quantize_4bit:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self._torch_dtype,
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, **load_kwargs
        )
        self.processor = AutoProcessor.from_pretrained(
            self.model_id, trust_remote_code=True
        )

    @torch.inference_mode()
    def extract(self, image: Image.Image, prompt: str) -> str:
        # Phi-3-vision uses <|image_1|> placeholder in text
        messages = [
            {"role": "user", "content": f"<|image_1|>\n{prompt}"},
        ]
        text = self.processor.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text, images=[image], return_tensors="pt"
        ).to(self.model.device)

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
        )
        trimmed = output_ids[0][inputs.input_ids.shape[1]:]
        return self.processor.decode(trimmed, skip_special_tokens=True)
