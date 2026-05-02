"""Embedding backends shipped with ai-memory-porter."""

from .default import HashEmbeddingBackend
from .sentence_transformer import SentenceTransformerBackend
from ..plugins import embedding_registry

embedding_registry.register(HashEmbeddingBackend.name, HashEmbeddingBackend)
embedding_registry.register(SentenceTransformerBackend.name, SentenceTransformerBackend)

__all__ = ["HashEmbeddingBackend", "SentenceTransformerBackend"]
