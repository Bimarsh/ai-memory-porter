"""Export memory packs into various formats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List

from .embedding import EmbeddingBackend
from .models import EmbeddingRecord, MemoryPack
from .utils import compact_text


def export_memory_json(memory_pack: MemoryPack, path: Path) -> None:
    path.write_text(memory_pack.model_dump_json(indent=2), encoding="utf-8")


def export_memory_md(memory_pack: MemoryPack, path: Path) -> None:
    schema = memory_pack.schema
    lines = ["# AI Memory Pack", "", "## Schema", ""]

    lines.extend(_md_list("Identity", schema.identity))
    lines.extend(_md_list("Preferences", schema.preferences))
    lines.extend(_md_list("Projects", schema.projects))
    lines.extend(_md_list("Technical Stack", schema.technical_stack))
    lines.extend(_md_list("Goals", schema.goals))
    lines.extend(_md_list("Conversational Style", schema.conversational_style))

    if schema.last_updated:
        lines.append(f"Last Updated: {schema.last_updated.isoformat()}")

    lines.append("\n## Memory Units\n")
    for unit in memory_pack.units:
        lines.append(f"### {unit.topic}")
        lines.append(unit.summary)
        if unit.sources:
            lines.append(f"Sources: {', '.join(unit.sources)}")
        lines.append("")

    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def export_system_prompt(memory_pack: MemoryPack, path: Path) -> None:
    schema = memory_pack.schema
    lines = [
        "You are an assistant with access to the following user memory.",
        "Use it to personalize responses while respecting user privacy.",
        "",
        "Memory Summary:",
    ]

    lines.extend(_prompt_section("Identity", schema.identity))
    lines.extend(_prompt_section("Preferences", schema.preferences))
    lines.extend(_prompt_section("Projects", schema.projects))
    lines.extend(_prompt_section("Technical Stack", schema.technical_stack))
    lines.extend(_prompt_section("Goals", schema.goals))
    lines.extend(_prompt_section("Conversational Style", schema.conversational_style))

    for unit in memory_pack.units:
        lines.append(f"- {unit.topic}: {compact_text(unit.summary, 200)}")

    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def export_embeddings(
    memory_pack: MemoryPack,
    embedder: EmbeddingBackend,
    path: Path,
) -> None:
    records = create_embedding_records(memory_pack, embedder)
    payload = [record.model_dump() for record in records]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def create_embedding_records(
    memory_pack: MemoryPack,
    embedder: EmbeddingBackend,
) -> List[EmbeddingRecord]:
    texts = []
    ids = []
    for unit in memory_pack.units:
        ids.append(unit.topic)
        texts.append(unit.summary)
    embeddings = embedder.embed(texts)

    records = []
    for unit_id, text, vector in zip(ids, texts, embeddings):
        records.append(
            EmbeddingRecord(
                id=unit_id,
                text=text,
                embedding=vector,
                metadata={"source": "memory_unit"},
            )
        )
    return records


def _md_list(title: str, items: Iterable[str]) -> List[str]:
    lines = [f"### {title}"]
    if items:
        lines.extend([f"- {item}" for item in items])
    else:
        lines.append("- (none)")
    lines.append("")
    return lines


def _prompt_section(title: str, items: Iterable[str]) -> List[str]:
    if not items:
        return []
    lines = [f"{title}:"]
    for item in items:
        lines.append(f"- {item}")
    lines.append("")
    return lines
