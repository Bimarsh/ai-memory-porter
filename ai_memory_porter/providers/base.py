"""Provider sync interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import MemoryPack


class SyncProvider(ABC):
    name: str = "base"

    def __init__(self, **kwargs) -> None:
        self.config = kwargs

    @abstractmethod
    def sync(self, memory_pack: MemoryPack) -> None:
        raise NotImplementedError
