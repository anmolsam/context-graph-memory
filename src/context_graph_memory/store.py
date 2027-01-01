"""Transactional writes and snapshot reads for a temporal context graph."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import Any, NamedTuple

from . import graph
from .models import Edge, Entity, Observation, Provenance
from .storage import active, connect, transaction
from .validation import Time, canonical, digest, positive_id, text, timestamp
from .validation import confidence as check_confidence


class _Evidence(NamedTuple):
    source: str
    excerpt: str | None
    agent_id: str | None


def _evidence(source: str, excerpt: str | None, agent_id: str | None) -> _Evidence:
    return _Evidence(
        text(source, "source"),
        text(excerpt, "excerpt") if excerpt is not None else None,
        text(agent_id, "agent_id") if agent_id is not None else None,
    )


class GraphStore:
    """One connection per thread. Opening for writes initializes a new file if needed."""

    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        self._db = connect(path, read_only=read_only)

    def __enter__(self) -> GraphStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    def _record_source(self, evidence: _Evidence, at: str, refreshes: int | None = None) -> int:
        cursor = self._db.execute(
            """INSERT INTO provenance (source, excerpt, agent_id, recorded_at, refreshes_edge_id)
               VALUES (?, ?, ?, ?, ?)""",
            (*evidence, at, refreshes),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def get_entity(self, key: str) -> Entity | None:
        row = self._db.execute(
            graph.select("entities") + " WHERE r.key = ?", (text(key, "key"),)
        ).fetchone()
        return graph.entity_from(row) if row else None

    def get_edge(self, edge_id: int) -> Edge | None:
        row = self._db.execute(
            graph.select("edges") + " WHERE r.id = ?", (positive_id(edge_id, "edge_id"),)
        ).fetchone()
        return graph.edge_from(row) if row else None

    def get_observation(self, observation_id: int) -> Observation | None:
        row = self._db.execute(
            graph.select("observations") + " WHERE r.id = ?",
            (positive_id(observation_id, "observation_id"),),
        ).fetchone()
        return Observation(**row) if row else None

    def add_entity(
        self,
        key: str,
        name: str | None = None,
        *,
        entity_type: str | None = None,
        attributes: dict[str, object] | None = None,
        source: str | None = None,
        excerpt: str | None = None,
        agent_id: str | None = None,
        recorded_at: Time | None = None,
    ) -> Entity:
        """Upsert metadata by stable key. Omitted metadata retains its previous value."""
        key = text(key, "key")
        with transaction(self._db, write=True):
            old = self.get_entity(key)
            at = timestamp(recorded_at)
            if name is None:
                name = old.name if old else key
            name = text(name, "name")
            if entity_type is not None:
                entity_type = text(entity_type, "type")
            elif old:
                entity_type = old.type
            if attributes is None:
                attributes = old.attributes if old else {}
            if not isinstance(attributes, dict) or any(
                not isinstance(k, str) for k in attributes
            ):
                raise ValueError("attributes must be a JSON object")
            encoded = canonical(attributes)
            if old and source is None and excerpt is None and agent_id is None:
                evidence = _Evidence(old.source, old.excerpt, old.agent_id)
            else:
                evidence = _evidence(
                    source if source is not None else f"registry:{key}", excerpt, agent_id
                )
            content_hash = digest("entities", key, name, entity_type, attributes, evidence)
            if old and old.content_hash == content_hash:
                return old
            provenance_id = self._record_source(evidence, at)
            self._db.execute(
                """INSERT INTO entities
                   (key, name, type, attributes, created_at, recorded_at, provenance_id, content_hash)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(key) DO UPDATE SET
                       name = excluded.name, type = excluded.type,
                       attributes = excluded.attributes, recorded_at = excluded.recorded_at,
                       provenance_id = excluded.provenance_id, content_hash = excluded.content_hash""",
                (key, name, entity_type, encoded, at, at, provenance_id, content_hash),
            )
            entity = self.get_entity(key)
            assert entity is not None
            return entity

    def _require_entity(self, key: str) -> None:
        if not self._db.execute("SELECT 1 FROM entities WHERE key = ?", (key,)).fetchone():
            raise ValueError(f"entity not found: {key}")

    def _require_edge(self, edge_id: int) -> None:
        if self.get_edge(edge_id) is None:
            raise ValueError(f"edge not found: {edge_id}")

    def link(
        self,
        subject: str,
        relation: str,
        target: str,
        source: str,
        *,
        confidence: float = 1.0,
        valid_from: Time | None = None,
        valid_to: Time | None = None,
        excerpt: str | None = None,
        agent_id: str | None = None,
        supersedes: int | None = None,
        functional: bool = False,
        recorded_at: Time | None = None,
    ) -> Edge:
        subject = text(subject, "subject")
        target = text(target, "target")
        relation = text(relation, "relation")
        if type(functional) is not bool:
            raise ValueError("functional must be a boolean")
        with transaction(self._db, write=True):
            self._require_entity(subject)
            self._require_entity(target)
            row = self._append(
                "edges",
                {"subject": subject, "relation": relation},
                {"target": target, "functional": functional},
                _evidence(source, excerpt, agent_id),
                confidence,
                valid_from,
                valid_to,
                supersedes,
                recorded_at,
            )
            return graph.edge_from(row)

    def observe(
        self,
        entity_key: str | None,
        predicate: str,
        value: str,
        source: str,
        *,
        edge_id: int | None = None,
        confidence: float = 1.0,
        valid_from: Time | None = None,
        valid_to: Time | None = None,
        excerpt: str | None = None,
        agent_id: str | None = None,
        supersedes: int | None = None,
        recorded_at: Time | None = None,
    ) -> Observation:
        """Pass None for entity_key and supply edge_id to annotate an edge."""
        if (entity_key is None) == (edge_id is None):
            raise ValueError("provide exactly one entity key or edge id")
        predicate = text(predicate, "predicate")
        value = text(value, "value")
        with transaction(self._db, write=True):
            if entity_key is not None:
                entity_key = text(entity_key, "key")
                self._require_entity(entity_key)
            elif edge_id is not None:
                self._require_edge(edge_id)
            row = self._append(
                "observations",
                {"entity_key": entity_key, "edge_id": edge_id, "predicate": predicate},
                {"value": value},
                _evidence(source, excerpt, agent_id),
                confidence,
                valid_from,
                valid_to,
                supersedes,
                recorded_at,
            )
            return Observation(**row)

    def _append(
        self,
        table: str,
        identity: dict[str, object],
        payload: dict[str, object],
        evidence: _Evidence,
        confidence: float,
        valid_from: Time | None,
        valid_to: Time | None,
        supersedes: int | None,
        recorded_at: Time | None,
    ) -> sqlite3.Row:
        """Check duplicates and the predecessor under the same write lock as the insert."""
        at = timestamp(recorded_at)
        start = timestamp(valid_from) if valid_from is not None else None
        end = timestamp(valid_to) if valid_to is not None else None
        confidence = check_confidence(confidence)
        # The clock-generated start must not change the identity of a retried write.
        content_hash = digest(table, identity, payload, evidence, confidence, start, end)
        select = graph.select(table)
        duplicate: sqlite3.Row | None = self._db.execute(
            select
            + """ WHERE r.content_hash = ?
                AND (r.superseded_by IS NULL OR r.valid_from = ? OR r.valid_to > ?)
                ORDER BY r.id DESC LIMIT 1""",
            (content_hash, start, at),
        ).fetchone()
        if duplicate is not None and supersedes is None:
            return duplicate
        start = start or at
        if end is not None and end <= start:
            raise ValueError("valid_from must precede valid_to")
        if supersedes is not None:
            parent = self._db.execute(
                f"SELECT * FROM {table} WHERE id = ?", (positive_id(supersedes, "supersedes"),)
            ).fetchone()
            if not parent:
                raise ValueError("supersedes target not found")
            if any(parent[k] != v for k, v in identity.items()):
                raise ValueError(
                    "supersedes requires the same subject and relation or predicate"
                )
            if duplicate is not None and duplicate["id"] in (
                supersedes,
                parent["superseded_by"],
            ):
                return duplicate
            if parent["superseded_by"] is not None:
                raise ValueError("record already superseded")
            if duplicate is not None:
                raise ValueError("replacement already exists as a separate record")
            if start < parent["valid_from"] or (
                parent["valid_to"] and start > parent["valid_to"]
            ):
                raise ValueError(
                    "replacement start falls outside the original validity interval"
                )

        fields = (
            identity
            | payload
            | {
                "confidence": confidence,
                "valid_from": start,
                "valid_to": end,
                "recorded_at": at,
                "provenance_id": self._record_source(evidence, at),
                "content_hash": content_hash,
            }
        )
        columns = ", ".join(fields)
        values = ", ".join(f":{k}" for k in fields)
        inserted = self._db.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({values})", fields
        ).lastrowid
        if supersedes is not None:
            self._db.execute(
                f"UPDATE {table} SET valid_to = ?, superseded_by = ? WHERE id = ?",
                (start, inserted, supersedes),
            )
        row: sqlite3.Row | None = self._db.execute(
            select + " WHERE r.id = ?", (inserted,)
        ).fetchone()
        assert row is not None
        return row

    def refresh_edge(
        self,
        edge_id: int,
        source: str,
        *,
        excerpt: str | None = None,
        agent_id: str | None = None,
        recorded_at: Time | None = None,
    ) -> Provenance:
        """Attach a dated verification without changing the original edge or its citation."""
        evidence = _evidence(source, excerpt, agent_id)
        with transaction(self._db, write=True):
            self._require_edge(edge_id)
            at = timestamp(recorded_at)
            new_id = self._record_source(evidence, at, edge_id)
            return Provenance(new_id, *evidence, at, edge_id)

    @contextmanager
    def _snapshot(self) -> Iterator[sqlite3.Connection]:
        with transaction(self._db):
            yield self._db

    def neighborhood(
        self,
        seeds: Sequence[str],
        *,
        hops: int = 1,
        direction: graph.Direction = "both",
        as_of: Time | None = None,
        include_history: bool = False,
    ) -> graph.Neighborhood:
        with self._snapshot() as db:
            return graph.walk(
                db, seeds, hops, timestamp(as_of), include_history, direction=direction
            )

    def query(
        self,
        key: str | None = None,
        *,
        hops: int = 1,
        direction: graph.Direction = "both",
        search: str | None = None,
        as_of: Time | None = None,
        include_history: bool = False,
    ) -> dict[str, Any]:
        if key is not None:
            key = text(key, "key")
            result = self.neighborhood(
                [key],
                hops=hops,
                direction=direction,
                as_of=as_of,
                include_history=include_history,
            )
            return result.query_result(key, search)
        if search is None:
            raise ValueError("provide a key or search text")
        if direction != "both":
            raise ValueError("direction must be 'both' when searching without a key")
        graph.check_hops(hops)
        with self._snapshot() as db:
            return graph.search_all(db, search, timestamp(as_of), include_history)

    def export(self) -> dict[str, list[dict[str, Any]]]:
        """Export complete history in id order, with provenance stored separately."""
        with self._snapshot() as db:
            result = {
                table: [dict(row) for row in db.execute(f"SELECT * FROM {table} ORDER BY id")]
                for table in ("entities", "edges", "observations", "provenance")
            }
        for entity in result["entities"]:
            entity["attributes"] = json.loads(entity["attributes"])
        for edge in result["edges"]:
            edge["functional"] = bool(edge["functional"])
        return result

    def stats(self, *, as_of: Time | None = None) -> dict[str, int | str]:
        with self._snapshot() as db:
            counts: dict[str, int | str] = {
                table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                for table in ("entities", "edges", "observations", "provenance")
            }
            counts["active_edges"] = db.execute(
                "SELECT count(*) FROM edges e WHERE " + active("e"), {"at": timestamp(as_of)}
            ).fetchone()[0]
            counts["superseded_edges"] = db.execute(
                "SELECT count(*) FROM edges WHERE superseded_by IS NOT NULL"
            ).fetchone()[0]
            counts["journal_mode"] = db.execute("PRAGMA journal_mode").fetchone()[0]
            return counts
