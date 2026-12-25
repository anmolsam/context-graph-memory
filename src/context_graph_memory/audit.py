"""Read-only conflict and drift checks over one consistent graph snapshot."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, TypedDict

from .storage import active
from .store import GraphStore
from .validation import Time, age_days, text, timestamp

DEFAULT_STALE_DAYS = 30
Row = dict[str, Any]


class AuditReport(TypedDict):
    counts: dict[str, int]
    details: dict[str, list[Row]]
    total: int


def _inconsistent(edges: dict[int, sqlite3.Row]) -> list[Row]:
    issues: dict[int, str] = {}
    for edge_id, edge in edges.items():
        successor = edge["superseded_by"]
        if successor is None:
            continue
        new = edges.get(successor)
        if new is None:
            issues[edge_id] = "missing successor"
        elif (new["subject"], new["relation"]) != (edge["subject"], edge["relation"]):
            issues[edge_id] = "different subject or relation"
        elif edge["valid_to"] != new["valid_from"]:
            issues[edge_id] = "validity boundaries do not meet"

    # Equal-time corrections can form a cycle even when all interval boundaries meet.
    checked: set[int] = set()
    for start in edges:
        chain: set[int] = set()
        current: int | None = start
        while current is not None and current in edges and current not in checked:
            if current in chain:
                while current is not None and current not in checked:
                    issues[current] = "supersession cycle"
                    checked.add(current)
                    current = edges[current]["superseded_by"]
                break
            chain.add(current)
            current = edges[current]["superseded_by"]
        checked.update(chain)
    return [
        {"edge_id": key, "superseded_by": edges[key]["superseded_by"], "reason": issues[key]}
        for key in sorted(issues)
    ]


def _contradictions(db: sqlite3.Connection, at: str) -> list[Row]:
    # Only fetch values for conflicting groups. Large unrelated notes stay in SQLite.
    rows = db.execute(
        f"""WITH conflicts AS (
                SELECT entity_key, predicate FROM observations o
                WHERE entity_key IS NOT NULL AND {active("o")}
                GROUP BY entity_key, predicate HAVING min(value) != max(value)
            )
            SELECT o.entity_key, o.predicate, o.value, o.id FROM observations o
            JOIN conflicts USING (entity_key, predicate)
            WHERE {active("o")} ORDER BY o.entity_key, o.predicate, o.id""",
        {"at": at},
    )
    groups: dict[tuple[str, str], list[sqlite3.Row]] = defaultdict(list)
    for row in rows:
        groups[row["entity_key"], row["predicate"]].append(row)
    return [
        {
            "entity_key": key,
            "predicate": predicate,
            "values": sorted({r["value"] for r in group}),
            "observation_ids": [r["id"] for r in group],
        }
        for (key, predicate), group in groups.items()
    ]


def _verifications(db: sqlite3.Connection, at: str) -> dict[int, str]:
    return dict(
        db.execute(
            f"""SELECT edge_id, max(confirmed_at) FROM (
                SELECT edge_id, valid_from AS confirmed_at FROM observations o
                WHERE edge_id IS NOT NULL AND {active("o")} AND confidence > 0
                  AND lower(predicate) IN ('confirmed', 'verified')
                  AND lower(value) IN ('true', 'yes', '1')
                UNION ALL
                SELECT refreshes_edge_id, recorded_at FROM provenance
                WHERE refreshes_edge_id IS NOT NULL AND recorded_at <= :at
            ) GROUP BY edge_id""",
            {"at": at},
        )
    )


def _orphans(db: sqlite3.Connection) -> list[Row]:
    return [
        dict(row)
        for row in db.execute(
            """SELECT id, key FROM entities e
           WHERE NOT EXISTS (SELECT 1 FROM edges WHERE subject = e.key)
             AND NOT EXISTS (SELECT 1 FROM edges WHERE target = e.key)
             AND NOT EXISTS (SELECT 1 FROM observations WHERE entity_key = e.key)
           ORDER BY id"""
        )
    ]


def audit(
    store: GraphStore,
    *,
    stale_days: int = DEFAULT_STALE_DAYS,
    functional_relations: Sequence[str] = (),
    as_of: Time | None = None,
) -> AuditReport:
    """Find conflicting active state, broken history, stale links and unused entities."""
    if type(stale_days) is not int or stale_days < 0:
        raise ValueError("stale_days must be a non-negative integer")
    if isinstance(functional_relations, str):
        raise ValueError("functional_relations must be a sequence of relation names")
    functional = {text(name, "relation") for name in functional_relations}
    at = timestamp(as_of)
    with store._snapshot() as db:
        contradictions = _contradictions(db, at)
        orphans = _orphans(db)
        verified = _verifications(db, at)
        edges = {
            row["id"]: row
            for row in db.execute(
                f"""SELECT id, subject, relation, target, functional, valid_from, valid_to,
                           superseded_by, ({active("e")}) AS live
                    FROM edges e ORDER BY id""",
                {"at": at},
            )
        }

    functional.update(edge["relation"] for edge in edges.values() if edge["functional"])
    links: dict[tuple[str, str], list[sqlite3.Row]] = defaultdict(list)
    stale: list[Row] = []
    for edge_id, edge in edges.items():
        if not edge["live"]:
            continue
        if edge["relation"] in functional:
            links[edge["subject"], edge["relation"]].append(edge)
        last = max(edge["valid_from"], verified.get(edge_id, ""))
        days = age_days(last, at)
        if days > stale_days:
            stale.append(
                {
                    "edge_id": edge_id,
                    "subject": edge["subject"],
                    "relation": edge["relation"],
                    "target": edge["target"],
                    "last_verified": last,
                    "age_days": days,
                }
            )

    details: dict[str, list[Row]] = {
        "contradictions": contradictions,
        "conflicting_edges": [
            {
                "subject": subject,
                "relation": relation,
                "targets": sorted(targets),
                "edge_ids": [row["id"] for row in rows],
            }
            for (subject, relation), rows in sorted(links.items())
            if len(targets := {row["target"] for row in rows}) > 1
        ],
        "inconsistent_supersessions": _inconsistent(edges),
        "stale_edges": stale,
        "orphans": orphans,
    }
    counts = {name: len(rows) for name, rows in details.items()}
    return {"counts": counts, "details": details, "total": sum(counts.values())}
