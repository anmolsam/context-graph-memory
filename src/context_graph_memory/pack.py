"""Citation-backed context packs with deterministic ranking and an exact character cap."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from .graph import Direction, reached_records
from .models import Edge, Entity, Observation
from .store import GraphStore
from .validation import Time, age_days, timestamp

DEFAULT_BUDGET = 512
DEFAULT_HOPS = 2
DEFAULT_DECAY = 0.7


@dataclass(frozen=True, slots=True)
class PackItem:
    kind: str
    id: int
    hops: int
    score: float
    provenance_id: int
    source: str
    line: str


@dataclass(frozen=True, slots=True)
class ContextPack:
    text: str
    items: list[PackItem]
    items_included: int
    items_dropped: int
    estimated_tokens: int
    budget: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def estimate_tokens(rendered: str) -> int:
    """Ceiling of Unicode character count divided by four, including line separators."""
    return (len(rendered) + 3) // 4


def _quote(value: object) -> str:
    # JSON escapes controls. Escape the remaining Unicode line boundaries too.
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return (
        encoded.replace("\u0085", "\\u0085")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _item(record: Entity | Edge | Observation, hops: int, at: str, decay: float) -> PackItem:
    if isinstance(record, Entity):
        kind = "entity"
        confidence = 1.0
        start = record.recorded_at
        body = _quote(record.key)
        if record.name != record.key:
            body += " " + _quote(record.name)
        if record.type:
            body += " type=" + _quote(record.type)
        if record.attributes:
            body += " " + _quote(record.attributes)
    else:
        confidence = record.confidence
        start = record.valid_from
        if isinstance(record, Edge):
            kind = "edge"
            body = f"{_quote(record.subject)} -[{_quote(record.relation)}]-> {_quote(record.target)}"
        else:
            kind = "observation"
            subject = (
                _quote(record.entity_key) if record.entity_key else f"edge:{record.edge_id}"
            )
            body = f"{subject} {_quote(record.predicate)} = {_quote(record.value)}"
    recency = 1 / (1 + age_days(start, at) / 30)
    score = recency * confidence * decay**hops
    citation = f"[provenance:{record.provenance_id} {_quote(record.source)}]"
    line = f"[{kind}:{record.id}] {body} {citation}"
    return PackItem(kind, record.id, hops, score, record.provenance_id, record.source, line)


def build_pack(
    store: GraphStore,
    seeds: Sequence[str],
    *,
    budget: int = DEFAULT_BUDGET,
    hops: int = DEFAULT_HOPS,
    direction: Direction = "both",
    decay: float = DEFAULT_DECAY,
    as_of: Time | None = None,
) -> ContextPack:
    """Greedily admit whole lines, skipping overlong candidates without truncation."""
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a non-negative integer")
    if isinstance(decay, bool) or not isinstance(decay, (float, int)) or not 0 < decay <= 1:
        raise ValueError("decay must be in (0, 1]")
    at = timestamp(as_of)
    candidates: list[PackItem] = []
    total = 0
    with store._snapshot() as db:
        for depth, record in reached_records(db, seeds, hops, at, direction=direction):
            total += 1
            if budget:
                item = _item(record, depth, at, decay)
                if len(item.line) <= 4 * budget:
                    candidates.append(item)

    candidates.sort(
        key=lambda item: (
            not (item.kind == "entity" and item.hops == 0),
            -item.score,
            item.kind,
            item.id,
        )
    )
    chosen: list[PackItem] = []
    chars = 0
    for item in candidates:
        size = len(item.line) + int(bool(chosen))
        if chars + size <= 4 * budget:
            chosen.append(item)
            chars += size
    rendered = "\n".join(item.line for item in chosen)
    return ContextPack(
        rendered,
        chosen,
        len(chosen),
        total - len(chosen),
        estimate_tokens(rendered),
        budget,
    )
