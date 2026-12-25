from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from context_graph_memory import GraphStore
from context_graph_memory.audit import audit

AT = "2026-02-01"


def test_clean_graph_has_no_findings(graph: GraphStore) -> None:
    graph.link("agent-a", "uses", "procedure-retry", "doc:1", valid_from="2026-01-10")
    graph.observe("rule-timeout", "seconds", "5", "doc:2", valid_from="2026-01-01")
    report = audit(graph, as_of=AT)
    assert report["total"] == 0
    assert set(report["counts"]) == {
        "contradictions",
        "conflicting_edges",
        "inconsistent_supersessions",
        "stale_edges",
        "orphans",
    }
    assert not any(report["counts"].values()) and not any(report["details"].values())


def test_orphans_exclude_historical_edges_and_observations(graph: GraphStore) -> None:
    assert audit(graph)["counts"]["orphans"] == 3
    graph.link(
        "agent-a",
        "uses",
        "procedure-retry",
        "doc:1",
        valid_from="2025-01-01",
        valid_to="2025-02-01",
    )
    report = audit(graph, as_of=AT)
    assert report["details"]["orphans"] == [{"key": "rule-timeout", "id": 3}]
    assert report["total"] == 1
    graph.observe("rule-timeout", "seconds", "1", "doc:2", valid_from="2027-01-01")
    assert audit(graph, as_of=AT)["total"] == 0


def test_one_contradiction_per_entity_predicate_with_distinct_values(graph: GraphStore) -> None:
    for value, source in [("2", "doc:1"), ("1", "doc:2"), ("2", "doc:3")]:
        graph.observe("agent-a", "limit", value, source, valid_from="2026-01-01")
    graph.observe("agent-a", "delay", "3", "doc:4", valid_from="2026-01-01")
    graph.observe("rule-timeout", "limit", "4", "doc:5", valid_from="2026-01-01")
    report = audit(graph, as_of=AT)
    assert report["counts"]["contradictions"] == 1
    assert report["details"]["contradictions"] == [
        {
            "entity_key": "agent-a",
            "predicate": "limit",
            "values": ["1", "2"],
            "observation_ids": [1, 2, 3],
        }
    ]


def test_agreeing_expired_and_future_values_do_not_conflict(graph: GraphStore) -> None:
    for source in ("doc:1", "doc:2"):
        graph.observe("agent-a", "limit", "1", source, valid_from="2026-01-01")
    graph.observe("agent-a", "limit", "2", "doc:3", valid_from="2025-01-01", valid_to=AT)
    graph.observe("agent-a", "limit", "3", "doc:4", valid_from="2027-01-01")
    assert audit(graph, as_of=AT)["counts"]["contradictions"] == 0
    assert audit(graph, as_of="2026-01-10")["counts"]["contradictions"] == 1
    assert audit(graph, as_of="2027-01-01")["counts"]["contradictions"] == 1


def test_contradiction_resolved_at_supersession_boundary(graph: GraphStore) -> None:
    graph.observe("agent-a", "limit", "1", "doc:1", valid_from="2026-01-01")
    bad = graph.observe("agent-a", "limit", "3", "doc:2", valid_from="2026-01-01")
    graph.observe("agent-a", "limit", "1", "doc:3", valid_from=AT, supersedes=bad.id)
    assert audit(graph, as_of="2026-01-31")["counts"]["contradictions"] == 1
    assert audit(graph, as_of=AT)["counts"]["contradictions"] == 0


def test_only_functional_relations_conflict(graph: GraphStore) -> None:
    for target in ("procedure-retry", "rule-timeout"):
        graph.link("agent-a", "uses", target, "doc:1", valid_from=AT)
    assert audit(graph, as_of=AT)["total"] == 0
    report = audit(graph, as_of=AT, functional_relations=["uses"])
    assert report["total"] == 1
    assert report["details"]["conflicting_edges"] == [
        {
            "subject": "agent-a",
            "relation": "uses",
            "targets": ["procedure-retry", "rule-timeout"],
            "edge_ids": [1, 2],
        }
    ]
    assert audit(graph, as_of=AT)["total"] == 0


def test_functional_declaration_applies_across_sources_and_versions(graph: GraphStore) -> None:
    edge = graph.link(
        "agent-a",
        "follows",
        "procedure-retry",
        "doc:1",
        functional=True,
        valid_from="2026-01-01",
    )
    graph.link("agent-a", "follows", "procedure-retry", "doc:2", valid_from="2026-01-01")
    assert audit(graph, as_of="2026-01-02")["counts"]["conflicting_edges"] == 0
    graph.link("agent-a", "follows", "rule-timeout", "doc:3", valid_from=AT, supersedes=edge.id)
    assert audit(graph, as_of=AT)["counts"]["conflicting_edges"] == 1


def test_normal_edge_correction_never_conflicts(graph: GraphStore) -> None:
    edge = graph.link(
        "agent-a", "uses", "procedure-retry", "doc:1", functional=True, valid_from="2026-01-01"
    )
    graph.link("agent-a", "uses", "rule-timeout", "doc:2", valid_from=AT, supersedes=edge.id)
    assert audit(graph, as_of=AT)["total"] == 0


@pytest.mark.parametrize(
    "change,reason",
    [
        ("valid_to = NULL", "validity boundaries do not meet"),
        ("relation = 'checks'", "different subject or relation"),
        ("superseded_by = 99", "missing successor"),
    ],
)
def test_inconsistent_supersession_detected_without_repair(
    graph: GraphStore, db_path: Path, change: str, reason: str
) -> None:
    first = graph.link("agent-a", "uses", "procedure-retry", "doc:1", valid_from="2026-01-01")
    graph.link("agent-a", "uses", "rule-timeout", "doc:2", valid_from=AT, supersedes=first.id)
    with closing(sqlite3.connect(db_path, isolation_level=None)) as db:
        db.execute("PRAGMA foreign_keys = OFF")
        db.execute(f"UPDATE edges SET {change} WHERE id = ?", (first.id,))
    before = graph.export()
    report = audit(graph, as_of=AT)
    assert report["counts"]["inconsistent_supersessions"] == 1
    detail = report["details"]["inconsistent_supersessions"][0]
    assert detail["edge_id"] == first.id and detail["reason"] == reason
    assert graph.export() == before


def test_supersession_cycle_terminates_and_is_reported(
    graph: GraphStore, db_path: Path
) -> None:
    old = graph.link("agent-a", "uses", "procedure-retry", "doc:1", valid_from=AT)
    new = graph.link(
        "agent-a", "uses", "rule-timeout", "doc:2", valid_from=AT, supersedes=old.id
    )
    with closing(sqlite3.connect(db_path, isolation_level=None)) as db:
        db.execute(
            "UPDATE edges SET superseded_by = ?, valid_to = valid_from WHERE id = ?",
            (old.id, new.id),
        )
    issues = audit(graph, as_of=AT)["details"]["inconsistent_supersessions"]
    assert [i["edge_id"] for i in issues] == [old.id, new.id]
    assert all(i["reason"] == "supersession cycle" for i in issues)


def test_staleness_is_strict_and_only_active_edges_count(graph: GraphStore) -> None:
    edge = graph.link("agent-a", "uses", "procedure-retry", "doc:1", valid_from="2026-01-01")
    graph.link(
        "agent-a", "checks", "rule-timeout", "doc:2", valid_from="2025-01-01", valid_to=AT
    )
    graph.link("rule-timeout", "affects", "agent-a", "doc:3", valid_from="2027-01-01")
    assert audit(graph, stale_days=31, as_of=AT)["total"] == 0
    issues = audit(graph, stale_days=30, as_of=AT)["details"]["stale_edges"]
    assert issues == [
        {
            "edge_id": edge.id,
            "subject": "agent-a",
            "relation": "uses",
            "target": "procedure-retry",
            "last_verified": edge.valid_from,
            "age_days": 31.0,
        }
    ]


@pytest.mark.parametrize(
    "predicate,value", [("confirmed", "true"), ("verified", "YES"), ("verified", "1")]
)
def test_later_confirmation_resets_staleness_for_its_edge_only(
    graph: GraphStore, predicate: str, value: str
) -> None:
    edge = graph.link("agent-a", "uses", "procedure-retry", "doc:1", valid_from="2025-01-01")
    other = graph.link("agent-a", "uses", "rule-timeout", "doc:2", valid_from="2025-01-01")
    graph.observe(None, predicate, value, "doc:3", edge_id=edge.id, valid_from="2026-01-30")
    assert audit(graph, as_of="2026-01-29")["counts"]["stale_edges"] == 2
    issues = audit(graph, as_of=AT)["details"]["stale_edges"]
    assert [item["edge_id"] for item in issues] == [other.id]
    assert audit(graph, as_of="2026-04-01")["counts"]["stale_edges"] == 2


def test_unrelated_negative_retracted_and_expired_notes_do_not_verify(
    graph: GraphStore,
) -> None:
    edge = graph.link("agent-a", "uses", "procedure-retry", "doc:1", valid_from="2025-01-01")
    graph.observe("agent-a", "confirmed", "true", "doc:2", valid_from=AT)
    confirmed = graph.observe(
        None, "confirmed", "true", "doc:3", edge_id=edge.id, valid_from="2026-01-25"
    )
    graph.observe(
        None,
        "confirmed",
        "false",
        "doc:4",
        edge_id=edge.id,
        valid_from=AT,
        supersedes=confirmed.id,
    )
    graph.observe(
        None, "verified", "true", "doc:5", edge_id=edge.id, confidence=0, valid_from=AT
    )
    graph.observe(
        None, "verified", "yes", "doc:6", edge_id=edge.id, valid_from="2026-01-28", valid_to=AT
    )
    graph.observe(None, "comment", "true", "doc:7", edge_id=edge.id, valid_from=AT)
    assert audit(graph, as_of=AT)["counts"]["stale_edges"] == 1


def test_provenance_refresh_is_time_scoped_and_preserves_original(graph: GraphStore) -> None:
    edge = graph.link("agent-a", "uses", "procedure-retry", "doc:1", recorded_at="2025-01-01")
    proof = graph.refresh_edge(edge.id, "review:1", agent_id="agent-b", recorded_at=AT)
    assert proof.refreshes_edge_id == edge.id and proof.agent_id == "agent-b"
    assert graph.get_edge(edge.id) == edge
    assert audit(graph, as_of="2026-01-31")["counts"]["stale_edges"] == 1
    assert audit(graph, as_of=AT)["counts"]["stale_edges"] == 0
    assert audit(graph, as_of="2026-03-15")["counts"]["stale_edges"] == 1
    assert graph.export()["provenance"][-1]["refreshes_edge_id"] == edge.id


def test_audit_on_closed_file_is_read_only(db_path: Path) -> None:
    with GraphStore(db_path) as writer:
        writer.add_entity("agent-a")
        writer.observe("agent-a", "limit", "1", "doc:1", valid_from="2025-01-01")
        writer.observe("agent-a", "limit", "2", "doc:2", valid_from="2025-01-01")
        before = writer.export()
    contents = db_path.read_bytes()
    with GraphStore(db_path, read_only=True) as reader:
        assert audit(reader, as_of=AT)["total"] == 1
        assert reader.export() == before
    assert db_path.read_bytes() == contents


@pytest.mark.parametrize("days", [-1, True])
def test_invalid_staleness_threshold(graph: GraphStore, days: int) -> None:
    with pytest.raises(ValueError, match="stale_days"):
        audit(graph, stale_days=days)
