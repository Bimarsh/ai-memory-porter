"""Default embedding backend using hashed bag-of-words vectors."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable, List

from ..embedding import EmbeddingBackend


class HashEmbeddingBackend(EmbeddingBackend):
    name = "hash"
    dimension = 128

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        return [self._embed_text(text) for text in texts]

    def _embed_text(self, text: str) -> List[float]:
        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        vector = [0.0 for _ in range(self.dimension)]
        for token in tokens:
            index, sign = self._hash_token(token)
            vector[index] += sign
        return self._normalize(vector)

    def _hash_token(self, token: str) -> tuple[int, float]:
        digest = hashlib.sha1(token.encode("utf-8")).digest()
        index = digest[0] % self.dimension
        sign = 1.0 if digest[1] % 2 == 0 else -1.0
        return index, sign

    def _normalize(self, vector: List[float]) -> List[float]:
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]
