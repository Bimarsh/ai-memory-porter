"""Processing pipeline: deduplication, grouping, extraction, and summarization."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Tuple

from .embedding import EmbeddingBackend
from .models import Conversation, MemoryPack, MemorySchema, MemoryUnit
from .utils import compact_text, dedupe_preserve_order, normalize_text


def deduplicate_messages(conversations: Iterable[Conversation]) -> List[Conversation]:
    deduped = []
    for convo in conversations:
        seen = set()
        messages = []
        for message in convo.messages:
            key = normalize_text(message.content).lower()
            if key in seen:
                continue
            seen.add(key)
            messages.append(message)
        convo_copy = convo.model_copy(update={"messages": messages})
        deduped.append(convo_copy)
    return deduped


def group_conversations(
    conversations: List[Conversation],
    embedder: EmbeddingBackend,
    similarity_threshold: float | None = None,
) -> Dict[str, List[Conversation]]:
    if not conversations:
        return {}

    texts = [_conversation_text(convo) for convo in conversations]
    embeddings = embedder.embed(texts)
    threshold = similarity_threshold or _default_threshold(embedder)

    clusters: List[Tuple[List[int], List[float]]] = []
    for index, embedding in enumerate(embeddings):
        placed = False
        for cluster_indices, centroid in clusters:
            similarity = _cosine_similarity(embedding, centroid)
            if similarity >= threshold:
                cluster_indices.append(index)
                centroid[:] = _average_vectors([embeddings[i] for i in cluster_indices])
                placed = True
                break
        if not placed:
            clusters.append(([index], embedding[:]))

    grouped: Dict[str, List[Conversation]] = {}
    for cluster_indices, _ in clusters:
        group_title = _cluster_title([conversations[i] for i in cluster_indices])
        grouped[group_title] = [conversations[i] for i in cluster_indices]
    return grouped


def extract_schema(conversations: Iterable[Conversation]) -> MemorySchema:
    identity = []
    preferences = []
    projects = []
    technical_stack = []
    goals = []
    conversational_style = []
    latest_timestamp = None

    for convo in conversations:
        for message in convo.messages:
            content = message.content
            identity.extend(_extract_identity(content))
            preferences.extend(_extract_preferences(content))
            projects.extend(_extract_projects(content))
            technical_stack.extend(_extract_stack(content))
            goals.extend(_extract_goals(content))
            conversational_style.extend(_extract_style(content))
            if message.timestamp and (latest_timestamp is None or message.timestamp > latest_timestamp):
                latest_timestamp = message.timestamp

    return MemorySchema(
        identity=dedupe_preserve_order(identity),
        preferences=dedupe_preserve_order(preferences),
        projects=dedupe_preserve_order(projects),
        technical_stack=dedupe_preserve_order(technical_stack),
        goals=dedupe_preserve_order(goals),
        conversational_style=dedupe_preserve_order(conversational_style),
        last_updated=latest_timestamp,
    )


def summarize_groups(groups: Dict[str, List[Conversation]]) -> List[MemoryUnit]:
    units = []
    for topic, convos in groups.items():
        combined = "\n".join(_conversation_text(convo) for convo in convos)
        summary = _summarize_text(combined)
        sources = [convo.id for convo in convos]
        units.append(MemoryUnit(topic=topic, summary=summary, sources=sources))
    return units


def build_memory_pack(
    conversations: List[Conversation],
    groups: Dict[str, List[Conversation]],
) -> MemoryPack:
    schema = extract_schema(conversations)
    units = summarize_groups(groups)
    metadata = {
        "conversation_count": len(conversations),
        "group_count": len(groups),
    }
    return MemoryPack(schema=schema, units=units, metadata=metadata)


def _conversation_text(convo: Conversation) -> str:
    chunks = []
    if convo.title:
        chunks.append(convo.title)
    for message in convo.messages:
        chunks.append(message.content)
    return normalize_text(" ".join(chunks))


def _cluster_title(conversations: List[Conversation]) -> str:
    titles = [convo.title for convo in conversations if convo.title]
    if titles:
        return titles[0]
    # fallback: use top keywords
    return " / ".join(_top_keywords(" ".join(_conversation_text(c) for c in conversations), 3))


def _default_threshold(embedder: EmbeddingBackend) -> float:
    if embedder.name == "sentence-transformers":
        return 0.75
    return 0.55


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _average_vectors(vectors: List[List[float]]) -> List[float]:
    if not vectors:
        return []
    length = len(vectors[0])
    totals = [0.0] * length
    for vector in vectors:
        for i, value in enumerate(vector):
            totals[i] += value
    return [value / len(vectors) for value in totals]


def _summarize_text(text: str, sentence_count: int = 3) -> str:
    sentences = _split_sentences(text)
    if not sentences:
        return ""
    scores = _sentence_scores(sentences)
    ranked = sorted(sentences, key=lambda s: scores.get(s, 0), reverse=True)
    selected = ranked[:sentence_count]
    return compact_text(" ".join(selected), limit=500)


def _split_sentences(text: str) -> List[str]:
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    return [sentence for sentence in raw if sentence]


def _sentence_scores(sentences: List[str]) -> Dict[str, float]:
    words = re.findall(r"[a-zA-Z0-9_]+", " ".join(sentences).lower())
    frequencies = Counter(words)
    scores = {}
    for sentence in sentences:
        score = 0.0
        tokens = re.findall(r"[a-zA-Z0-9_]+", sentence.lower())
        for token in tokens:
            score += frequencies.get(token, 0)
        scores[sentence] = score / (len(tokens) or 1)
    return scores


def _extract_identity(text: str) -> List[str]:
    patterns = [
        r"\bi am ([^.]+)",
        r"\bi'm ([^.]+)",
        r"\bmy name is ([^.]+)",
    ]
    return _extract_patterns(text, patterns, prefix="Identity: ")


def _extract_preferences(text: str) -> List[str]:
    patterns = [
        r"\bi prefer ([^.]+)",
        r"\bi like ([^.]+)",
        r"\bplease ([^.]+)",
    ]
    return _extract_patterns(text, patterns, prefix="Preference: ")


def _extract_projects(text: str) -> List[str]:
    patterns = [
        r"\bworking on ([^.]+)",
        r"\bbuilding ([^.]+)",
        r"\bmy project ([^.]+)",
    ]
    return _extract_patterns(text, patterns, prefix="Project: ")


def _extract_stack(text: str) -> List[str]:
    keywords = ["python", "javascript", "typescript", "rust", "go", "react", "docker", "kubernetes"]
    found = [word for word in keywords if re.search(rf"\b{word}\b", text.lower())]
    return [f"Stack: {word}" for word in found]


def _extract_goals(text: str) -> List[str]:
    patterns = [
        r"\bmy goal is ([^.]+)",
        r"\bi want to ([^.]+)",
        r"\bi need to ([^.]+)",
    ]
    return _extract_patterns(text, patterns, prefix="Goal: ")


def _extract_style(text: str) -> List[str]:
    patterns = [
        r"\bplease be ([^.]+)",
        r"\bkeep it ([^.]+)",
        r"\bi like responses that are ([^.]+)",
    ]
    return _extract_patterns(text, patterns, prefix="Style: ")


def _extract_patterns(text: str, patterns: List[str], prefix: str) -> List[str]:
    extracted = []
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            phrase = normalize_text(match.group(1))
            extracted.append(f"{prefix}{phrase}")
    return extracted


def _top_keywords(text: str, count: int) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    frequencies = Counter(tokens)
    common = [word for word, _ in frequencies.most_common(count)]
    return common
