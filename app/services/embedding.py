from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from app.core.config import settings


class TextEmbedder:
    def __init__(self):
        model_ref = settings.embedding_model_path or settings.embedding_model_name
        local_only = bool(settings.embedding_model_path) and Path(settings.embedding_model_path).exists()

        self.model_name = model_ref
        self.device = (
            settings.embedding_device
            if settings.embedding_device.startswith("cuda") and torch.cuda.is_available()
            else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_ref,
            trust_remote_code=True,
            local_files_only=local_only,
        )
        self.model = AutoModel.from_pretrained(
            model_ref,
            trust_remote_code=True,
            local_files_only=local_only,
        )
        self.model.to(self.device)
        self.model.eval()

        self.dim = settings.embedding_dim

    def _mean_pooling(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = torch.sum(last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    @torch.no_grad()
    def encode(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        texts = [t if (t and t.strip()) else " " for t in texts]

        if is_query:
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=settings.embedding_max_length,
            return_tensors="pt",
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model(**inputs)
        embeddings = self._mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
        embeddings = F.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().tolist()


@lru_cache
def get_embedder() -> TextEmbedder:
    return TextEmbedder()
