"""Typer CLI for ai-memory-porter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from . import __init__  # noqa: F401
from .embeddings_backends import default as _default_backend  # noqa: F401
from .embeddings_backends import sentence_transformer as _st_backend  # noqa: F401
from .exporters import (
    export_embeddings,
    export_memory_json,
    export_memory_md,
    export_system_prompt,
)
from .models import Conversation, MemoryPack
from .parser import load_chatgpt_export
from .plugins import embedding_registry, provider_registry
from .processing import build_memory_pack, deduplicate_messages, group_conversations
from .utils import normalize_text
from .providers import claude as _claude_provider  # noqa: F401
from .providers import gemini as _gemini_provider  # noqa: F401
from .providers import local as _local_provider  # noqa: F401

app = typer.Typer(help="Export ChatGPT history into a vendor-neutral AI Memory Pack.")

STATE_DIR = Path(".ai-memory-porter")
CONVERSATIONS_FILE = STATE_DIR / "conversations.json"
MEMORY_PACK_FILE = STATE_DIR / "memory_pack.json"


def _ensure_state_dir() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)


def _save_conversations(conversations: list[Conversation]) -> None:
    payload = [convo.model_dump() for convo in conversations]
    CONVERSATIONS_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_conversations() -> list[Conversation]:
    if not CONVERSATIONS_FILE.exists():
        raise typer.BadParameter("No imported conversations found. Run `import` first.")
    payload = json.loads(CONVERSATIONS_FILE.read_text(encoding="utf-8"))
    return [Conversation.model_validate(item) for item in payload]


def _save_memory_pack(memory_pack: MemoryPack) -> None:
    MEMORY_PACK_FILE.write_text(memory_pack.model_dump_json(indent=2), encoding="utf-8")


def _load_memory_pack() -> MemoryPack:
    if not MEMORY_PACK_FILE.exists():
        raise typer.BadParameter("No memory pack found. Run `summarize` first.")
    return MemoryPack.model_validate_json(MEMORY_PACK_FILE.read_text(encoding="utf-8"))


def _get_embedder(name: str):
    backend_cls = embedding_registry.get(name)
    return backend_cls()


@app.command()
def import_(path: str = typer.Argument(..., help="ChatGPT export ZIP or conversations.json")) -> None:
    """Import conversations from ChatGPT export."""

    _ensure_state_dir()
    conversations = load_chatgpt_export(path)
    conversations = deduplicate_messages(conversations)
    _save_conversations(conversations)
    typer.echo(f"Imported {len(conversations)} conversations into {CONVERSATIONS_FILE}")


@app.command()
def summarize(
    embedding_backend: str = typer.Option("hash", help="Embedding backend to use."),
    similarity_threshold: Optional[float] = typer.Option(
        None, help="Override similarity threshold for grouping."
    ),
) -> None:
    """Summarize conversations into a memory pack."""

    _ensure_state_dir()
    conversations = _load_conversations()
    embedder = _get_embedder(embedding_backend)
    groups = group_conversations(conversations, embedder, similarity_threshold)
    memory_pack = build_memory_pack(conversations, groups)
    _save_memory_pack(memory_pack)
    typer.echo(f"Summarized {len(conversations)} conversations into {len(groups)} groups")


@app.command()
def export(
    format: str = typer.Option("md,json,prompt,embeddings", help="Comma-separated formats."),
    output_dir: str = typer.Option(".", help="Output directory."),
    embedding_backend: str = typer.Option("hash", help="Embedding backend for embeddings.json"),
) -> None:
    """Export memory pack to selected formats."""

    memory_pack = _load_memory_pack()
    formats = [normalize_text(item).lower() for item in format.split(",") if item]
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if "md" in formats:
        export_memory_md(memory_pack, output_path / "memory.md")
    if "json" in formats:
        export_memory_json(memory_pack, output_path / "memory.json")
    if "prompt" in formats:
        export_system_prompt(memory_pack, output_path / "system_prompt.txt")
    if "embeddings" in formats:
        embedder = _get_embedder(embedding_backend)
        export_embeddings(memory_pack, embedder, output_path / "embeddings.json")

    typer.echo(f"Exported formats: {', '.join(formats)} to {output_path}")


@app.command()
def sync(
    target: str = typer.Option(..., help="Sync target provider."),
    output_dir: str = typer.Option("sync_output", help="Base output directory."),
) -> None:
    """Sync memory pack to a target provider (scaffold)."""

    memory_pack = _load_memory_pack()
    provider_cls = provider_registry.get(target)
    provider = provider_cls(output_dir=Path(output_dir) / target)
    provider.sync(memory_pack)
    typer.echo(f"Synced memory pack to {target} in {output_dir}/{target}")


@app.command("list-backends")
def list_backends() -> None:
    """List available embedding backends."""

    typer.echo("Embeddings: " + ", ".join(embedding_registry.available()))


@app.command("list-providers")
def list_providers() -> None:
    """List available sync providers."""

    typer.echo("Providers: " + ", ".join(provider_registry.available()))


if __name__ == "__main__":
    app()
