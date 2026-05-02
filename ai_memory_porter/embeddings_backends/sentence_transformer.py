"""Sentence-transformers embedding backend (optional dependency)."""

from __future__ import annotations

from typing import Iterable, List

from ..embedding import EmbeddingBackend


class SentenceTransformerBackend(EmbeddingBackend):
    name = "sentence-transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", **kwargs) -> None:
        super().__init__(model_name=model_name, **kwargs)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "sentence-transformers is not installed. Install with `pip install -e .[embeddings]`."
            ) from exc
        self._model = SentenceTransformer(model_name)
        self.dimension = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        embeddings = self._model.encode(list(texts), show_progress_bar=False)
        return [embedding.tolist() for embedding in embeddings]
