"""Batched breadth-first traversal within a single read snapshot."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from .models import Edge, Entity, Observation
from .storage import active
from .validation import canonical, text

MAX_HOPS = 4
Direction = Literal["both", "outgoing", "incoming"]
_EDGE_FIELDS: dict[Direction, tuple[str, ...]] = {
    "both": ("subject", "target"),
    "outgoing": ("subject",),
    "incoming": ("target",),
}
DIRECTIONS = tuple(_EDGE_FIELDS)
_BATCH_SIZE = 400
_SEARCH_COLUMNS = {
    "entities": ("key", "name", "type", "attributes"),
    "edges": ("subject", "relation", "target"),
    "observations": ("entity_key", "predicate", "value"),
}


def check_hops(hops: int) -> None:
    if type(hops) is not int or not 0 <= hops <= MAX_HOPS:
        raise ValueError(f"hops must be between 0 and {MAX_HOPS}")


def select(table: str) -> str:
    return f"""SELECT r.*, p.source, p.excerpt, p.agent_id
               FROM {table} AS r JOIN provenance AS p ON r.provenance_id = p.id"""


def entity_from(row: sqlite3.Row) -> Entity:
    return Entity(**(dict(row) | {"attributes": json.loads(row["attributes"])}))


def edge_from(row: sqlite3.Row) -> Edge:
    fields = dict(row)
    fields["functional"] = bool(fields["functional"])
    return Edge(**fields)


@dataclass(slots=True)
class Neighborhood:
    depths: dict[str, int]
    entities: list[Entity]
    edges: list[Edge]
    observations: list[Observation]

    def query_result(self, key: str | None, search: str | None) -> dict[str, Any]:
        term = "" if search is None else text(search, "search").casefold()

        def matches(table: str, record: Entity | Edge | Observation) -> bool:
            if not term:
                return True
            for field in (*_SEARCH_COLUMNS[table], "source", "excerpt"):
                value = getattr(record, field)
                if field == "attributes":
                    value = canonical(value)
                if value and term in value.casefold():
                    return True
            return False

        return {
            "entity": next((asdict(e) for e in self.entities if e.key == key), None),
            "entities": [
                asdict(e) | {"hops": self.depths[e.key]}
                for e in self.entities
                if matches("entities", e)
            ],
            "edges": [asdict(e) for e in self.edges if matches("edges", e)],
            "observations": [
                asdict(o) for o in self.observations if matches("observations", o)
            ],
        }


def _matching(
    db: sqlite3.Connection,
    table: str,
    fields: tuple[str, ...],
    keys: Sequence[str | int],
    at: str,
    history: bool,
) -> Iterator[sqlite3.Row]:
    sql = select(table)
    condition = "1" if history or table == "entities" else active("r")
    for offset in range(0, len(keys), _BATCH_SIZE):
        params = {f"k{i}": key for i, key in enumerate(keys[offset : offset + _BATCH_SIZE])}
        slots = ", ".join(f":{name}" for name in params)
        match = " OR ".join(f"r.{field} IN ({slots})" for field in fields)
        yield from db.execute(f"{sql} WHERE ({match}) AND {condition}", params | {"at": at})


def reached_records(
    db: sqlite3.Connection,
    seeds: Sequence[str],
    hops: int,
    at: str,
    history: bool = False,
    *,
    direction: Direction = "both",
) -> Iterator[tuple[int, Entity | Edge | Observation]]:
    """Stream each reached record once. Only keys, IDs and distances must survive a batch."""
    check_hops(hops)
    if direction not in DIRECTIONS:
        raise ValueError("direction must be both, outgoing or incoming")
    fields = _EDGE_FIELDS[direction]
    if not seeds or isinstance(seeds, str):
        raise ValueError("seeds must be a non-empty sequence of keys")
    frontier = sorted({text(key, "key") for key in seeds})
    depths = dict.fromkeys(frontier, 0)
    edge_hops: dict[int, int] = {}
    for depth in range(1, hops + 1):
        reached: set[str] = set()
        for row in _matching(db, "edges", fields, frontier, at, history):
            if row["id"] in edge_hops:
                continue
            edge = edge_from(row)
            edge_hops[edge.id] = depth
            reached.update((edge.subject, edge.target))
            yield depth, edge
        frontier = sorted(reached.difference(depths))
        if not frontier:
            break
        depths.update(dict.fromkeys(frontier, depth))

    keys = list(depths)
    missing = set(keys)
    for row in _matching(db, "entities", ("key",), keys, at, history):
        entity = entity_from(row)
        missing.remove(entity.key)
        yield depths[entity.key], entity
    if missing:
        raise ValueError(f"entity not found: {min(missing)}")
    for row in _matching(db, "observations", ("entity_key",), keys, at, history):
        yield depths[row["entity_key"]], Observation(**row)
    for row in _matching(db, "observations", ("edge_id",), list(edge_hops), at, history):
        yield edge_hops[row["edge_id"]], Observation(**row)


def walk(
    db: sqlite3.Connection,
    seeds: Sequence[str],
    hops: int,
    at: str,
    history: bool,
    *,
    direction: Direction = "both",
) -> Neighborhood:
    result = Neighborhood({}, [], [], [])
    for depth, record in reached_records(db, seeds, hops, at, history, direction=direction):
        if isinstance(record, Entity):
            result.depths[record.key] = depth
            result.entities.append(record)
        elif isinstance(record, Edge):
            result.edges.append(record)
        else:
            result.observations.append(record)
    result.entities.sort(key=lambda e: (result.depths[e.key], e.key))
    result.edges.sort(key=lambda e: e.id)
    result.observations.sort(key=lambda o: o.id)
    return result


def search_all(db: sqlite3.Connection, search: str, at: str, history: bool) -> dict[str, Any]:
    """Filter inside SQLite so an unmatched search does not materialize the graph."""
    params = {"term": text(search, "search").casefold(), "at": at}

    def matching(table: str) -> sqlite3.Cursor:
        columns = [f"r.{field}" for field in _SEARCH_COLUMNS[table]] + ["p.source", "p.excerpt"]
        match = " OR ".join(f"instr(casefold(coalesce({c}, '')), :term)" for c in columns)
        where = "1"
        if not history and table != "entities":
            where = active("r")
            if table == "observations":
                where += f""" AND (r.edge_id IS NULL OR EXISTS (
                    SELECT 1 FROM edges e WHERE e.id = r.edge_id AND {active("e")}))"""
        return db.execute(select(table) + f" WHERE {where} AND ({match}) ORDER BY r.id", params)

    return {
        "entity": None,
        "entities": [asdict(entity_from(row)) | {"hops": 0} for row in matching("entities")],
        "edges": [asdict(edge_from(row)) for row in matching("edges")],
        "observations": [dict(row) for row in matching("observations")],
    }
