"""Plugin registries for embedding backends and sync providers."""

from __future__ import annotations

from typing import Dict, Type, TYPE_CHECKING

from .embedding import EmbeddingBackend

if TYPE_CHECKING:
    from .providers.base import SyncProvider


class EmbeddingRegistry:
    def __init__(self) -> None:
        self._backends: Dict[str, Type[EmbeddingBackend]] = {}

    def register(self, name: str, backend: Type[EmbeddingBackend]) -> None:
        self._backends[name] = backend

    def get(self, name: str) -> Type[EmbeddingBackend]:
        if name not in self._backends:
            raise KeyError(f"Unknown embedding backend: {name}")
        return self._backends[name]

    def available(self) -> list[str]:
        return sorted(self._backends.keys())


class ProviderRegistry:
    def __init__(self) -> None:
        self._providers: Dict[str, Type[SyncProvider]] = {}

    def register(self, name: str, provider: Type["SyncProvider"]) -> None:
        self._providers[name] = provider

    def get(self, name: str) -> Type["SyncProvider"]:
        if name not in self._providers:
            raise KeyError(f"Unknown provider target: {name}")
        return self._providers[name]

    def available(self) -> list[str]:
        return sorted(self._providers.keys())


embedding_registry = EmbeddingRegistry()
provider_registry = ProviderRegistry()
