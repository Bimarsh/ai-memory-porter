"""Sync providers shipped with ai-memory-porter."""

from .base import SyncProvider
from .claude import ClaudeProvider
from .gemini import GeminiProvider
from .local import LocalProvider
from ..plugins import provider_registry

provider_registry.register(ClaudeProvider.name, ClaudeProvider)
provider_registry.register(GeminiProvider.name, GeminiProvider)
provider_registry.register(LocalProvider.name, LocalProvider)

__all__ = ["SyncProvider", "ClaudeProvider", "GeminiProvider", "LocalProvider"]
