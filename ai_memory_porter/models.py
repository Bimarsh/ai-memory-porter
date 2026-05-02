"""Pydantic models for the vendor-neutral memory schema."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Message(BaseModel):
    id: str
    role: str
    content: str
    timestamp: Optional[datetime] = None


class Conversation(BaseModel):
    id: str
    title: Optional[str] = None
    messages: List[Message]
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class MemoryUnit(BaseModel):
    topic: str
    summary: str
    sources: List[str] = Field(default_factory=list)


class MemorySchema(BaseModel):
    identity: List[str] = Field(default_factory=list)
    preferences: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    technical_stack: List[str] = Field(default_factory=list)
    goals: List[str] = Field(default_factory=list)
    conversational_style: List[str] = Field(default_factory=list)
    last_updated: Optional[datetime] = None


class MemoryPack(BaseModel):
    schema: MemorySchema
    units: List[MemoryUnit]
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EmbeddingRecord(BaseModel):
    id: str
    text: str
    embedding: List[float]
    metadata: Dict[str, Any] = Field(default_factory=dict)
