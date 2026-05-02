"""Local sync provider (writes outputs to a directory)."""

from __future__ import annotations

from pathlib import Path

from ..models import MemoryPack
from .base import SyncProvider
from ..exporters import export_memory_json, export_system_prompt


class LocalProvider(SyncProvider):
    name = "local"

    def sync(self, memory_pack: MemoryPack) -> None:
        output_dir = Path(self.config.get("output_dir", "sync_output/local"))
        output_dir.mkdir(parents=True, exist_ok=True)
        export_memory_json(memory_pack, output_dir / "memory.json")
        export_system_prompt(memory_pack, output_dir / "system_prompt.txt")
