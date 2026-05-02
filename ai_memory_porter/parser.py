"""Parse ChatGPT exports into conversation objects."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import Conversation, Message
from .utils import normalize_text, parse_timestamp


def load_chatgpt_export(path: str | Path) -> List[Conversation]:
    file_path = Path(path)
    if file_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(file_path) as archive:
            with archive.open("conversations.json") as handle:
                data = json.load(handle)
    else:
        data = json.loads(Path(file_path).read_text(encoding="utf-8"))

    if not isinstance(data, list):
        raise ValueError("Expected conversations.json to contain a list of conversations")

    conversations = []
    for entry in data:
        conversations.append(_parse_conversation(entry))
    return conversations


def _parse_conversation(entry: Dict[str, Any]) -> Conversation:
    conversation_id = str(entry.get("id") or entry.get("conversation_id") or "")
    title = entry.get("title")
    mapping = entry.get("mapping")

    messages: List[Message] = []
    if isinstance(mapping, dict):
        messages = _parse_mapping(mapping)
    elif isinstance(entry.get("messages"), list):
        for raw in entry.get("messages", []):
            parsed = _message_from_raw(raw)
            if parsed:
                messages.append(parsed)

    created_at = parse_timestamp(entry.get("create_time"))
    updated_at = parse_timestamp(entry.get("update_time"))

    return Conversation(
        id=conversation_id,
        title=title,
        messages=messages,
        created_at=created_at,
        updated_at=updated_at,
    )


def _parse_mapping(mapping: Dict[str, Any]) -> List[Message]:
    messages: List[Message] = []
    for node_id, node in mapping.items():
        message = node.get("message") if isinstance(node, dict) else None
        if not message:
            continue
        extracted = _message_from_raw(message, node_id=node_id)
        if extracted:
            messages.append(extracted)

    # Sort by timestamp if present; otherwise keep insertion order
    messages.sort(key=lambda msg: msg.timestamp or parse_timestamp(0))
    return messages


def _message_from_raw(raw: Dict[str, Any], node_id: str | None = None) -> Optional[Message]:
    author = raw.get("author") or {}
    role = author.get("role") or raw.get("role") or "unknown"
    content = raw.get("content") or {}
    parts = []
    if isinstance(content, dict):
        parts = content.get("parts") or []
        if content.get("text"):
            parts = [content.get("text")]
    elif isinstance(content, str):
        parts = [content]
    else:
        parts = []

    text = normalize_text(" ".join(str(part) for part in parts if part))
    if not text:
        return None

    timestamp = parse_timestamp(raw.get("create_time"))
    return Message(id=str(node_id or raw.get("id") or ""), role=str(role), content=text, timestamp=timestamp)
