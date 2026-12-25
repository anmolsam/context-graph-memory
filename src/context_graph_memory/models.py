"""Records returned by the graph. Each carries its citation for independent use."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Provenance:
    id: int
    source: str
    excerpt: str | None
    agent_id: str | None
    recorded_at: str
    refreshes_edge_id: int | None


@dataclass(frozen=True, slots=True)
class _Record:
    id: int
    recorded_at: str
    content_hash: str
    provenance_id: int
    source: str
    excerpt: str | None
    agent_id: str | None


@dataclass(frozen=True, slots=True)
class Entity(_Record):
    key: str
    name: str
    type: str | None
    attributes: dict[str, object]
    created_at: str


@dataclass(frozen=True, slots=True)
class _Temporal(_Record):
    confidence: float
    valid_from: str
    valid_to: str | None
    superseded_by: int | None


@dataclass(frozen=True, slots=True)
class Edge(_Temporal):
    subject: str
    relation: str
    target: str
    functional: bool


@dataclass(frozen=True, slots=True)
class Observation(_Temporal):
    entity_key: str | None
    edge_id: int | None
    predicate: str
    value: str
