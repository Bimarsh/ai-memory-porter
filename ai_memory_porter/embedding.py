"""Embedding backend interfaces and helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, List


class EmbeddingBackend(ABC):
    name: str = "base"
    dimension: int = 0

    def __init__(self, **kwargs) -> None:
        self.config = kwargs

    @abstractmethod
    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        raise NotImplementedError
