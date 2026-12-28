import os
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from routing.types import DIFFICULTIES, Prediction


MODEL_NAME = "Bert-Tiny-Task-Classification-Model"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "train" / "model" / MODEL_NAME
MAX_LENGTH = 256  # Matches the fine-tuning tokenizer settings.


class BertClassifier:
    def __init__(self, temperature: float | None = None):
        model_path = Path(os.environ.get("CORTEX_MODEL_PATH", DEFAULT_MODEL_PATH)).resolve()
        if not model_path.is_dir():
            raise RuntimeError(f"Model directory not found at {model_path}. Set CORTEX_MODEL_PATH to the local export.")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path, local_files_only=True, use_safetensors=True
        ).eval()
        if self.model.config.id2label != dict(enumerate(DIFFICULTIES)):
            raise RuntimeError(f"Expected a model with easy, medium, and hard labels at {model_path}.")
        self.temperature = temperature

    def predict(self, prompt: str) -> Prediction:
        inputs = self.tokenizer(prompt, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0]
            if self.temperature is not None:
                logits = (logits.double() - logits.max().double()) / self.temperature
            scores = torch.softmax(logits, dim=-1).tolist()

        label_id = max(range(len(scores)), key=scores.__getitem__)
        return Prediction(
            label_id=label_id,
            label=DIFFICULTIES[label_id],
            confidence=scores[label_id],
            probabilities=dict(zip(DIFFICULTIES, scores, strict=True)),
        )
