from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from context_graph_memory import GraphStore


def test_entity_metadata_upsert_preserves_key_id_and_creation_time(store: GraphStore) -> None:
    assert store.get_entity("agent-a") is None
    first = store.add_entity(
        " agent-a ",
        " Agent A ",
        entity_type="agent",
        attributes={"retries": 1},
        recorded_at="2025-01-01",
        source="registry:1",
    )
    assert first.key == "agent-a" and first.name == "Agent A"
    assert first.created_at == first.recorded_at == "2025-01-01T00:00:00.000000Z"
    updated = store.add_entity("agent-a", "Worker", recorded_at="2026-01-01")
    assert (updated.id, updated.created_at) == (first.id, first.created_at)
    assert updated.recorded_at == "2026-01-01T00:00:00.000000Z"
    assert updated.attributes == first.attributes and updated.type == "agent"
    assert updated.source == "registry:1" and updated.content_hash != first.content_hash
    assert store.get_entity("agent-a") == updated
    assert store.add_entity("agent-a", attributes={}).attributes == {}
    assert store.stats()["entities"] == 1


def test_entity_update_preserves_references(graph: GraphStore) -> None:
    edge = graph.link("agent-a", "uses", "procedure-retry", "doc:1")
    obs = graph.observe("agent-a", "limit", "2", "doc:2")
    graph.add_entity("agent-a", name="Worker", entity_type="agent")
    result = graph.query("agent-a")
    assert result["entity"]["name"] == "Worker"
    assert result["edges"][0]["id"] == edge.id
    assert result["observations"][0]["id"] == obs.id


def test_entity_dedup_canonical_json_and_sha256(store: GraphStore) -> None:
    a = store.add_entity("a", attributes={"retry": True, "params": {"y": 1, "x": 2}})
    b = store.add_entity("a", attributes={"params": {"x": 2, "y": 1}, "retry": True})
    assert a == b == store.add_entity("a")
    payload = ["entities", "a", "a", None, a.attributes, ["registry:a", None, None]]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    assert a.content_hash == hashlib.sha256(encoded.encode()).hexdigest()
    assert store.stats()["provenance"] == 1


def test_idempotency_survives_reopen_and_ignores_automatic_times(
    graph: GraphStore, db_path: Path
) -> None:
    edge = graph.link("agent-a", "checks", "rule-timeout", "doc:1", confidence=1)
    obs = graph.observe("agent-a", "limit", "2", "doc:2", confidence=-0.0)
    before = graph.export()
    with GraphStore(db_path) as other:
        assert other.link("agent-a", "checks", "rule-timeout", "doc:1") == edge
        assert other.observe("agent-a", "limit", "2", "doc:2", confidence=0) == obs
    assert graph.export() == before
    assert edge.content_hash != obs.content_hash
    for record in (edge, obs):
        assert len(bytes.fromhex(record.content_hash)) == 32


def test_hash_is_independent_of_local_ids(graph: GraphStore, tmp_path: Path) -> None:
    with GraphStore(tmp_path / "another.sqlite") as other:
        other.add_entity("rule-timeout")
        other.add_entity("agent-a")
        other.link("rule-timeout", "applies", "agent-a", "doc:1")
        a = graph.link("agent-a", "checks", "rule-timeout", "doc:1")
        b = other.link("agent-a", "checks", "rule-timeout", "doc:1")
        assert a.id != b.id and a.content_hash == b.content_hash
        assert (
            graph.observe("agent-a", "limit", "2", "doc:1").content_hash
            == other.observe("agent-a", "limit", "2", "doc:1").content_hash
        )


def test_hash_includes_content_and_evidence(graph: GraphStore) -> None:
    rows = [
        graph.observe("agent-a", "limit", "2", "doc:1"),
        graph.observe("agent-a", "limit", "3", "doc:1"),
        graph.observe("agent-a", "limit", "2", "doc:2"),
        graph.observe("agent-a", "limit", "2", "doc:1", agent_id="agent-b"),
        graph.observe("agent-a", "limit", "2", "doc:1", confidence=0.9),
        graph.observe("agent-a", "limit", "2", "doc:1", excerpt="limit two"),
        graph.observe("agent-a", "limit", "2", "doc:1", valid_from="2026-01-02"),
    ]
    assert len({row.content_hash for row in rows}) == len(rows)
    assert len({row.id for row in rows}) == len(rows)


def test_typed_edges_and_observations_have_provenance(graph: GraphStore) -> None:
    first = graph.link(
        "agent-a",
        "checks",
        "rule-timeout",
        "doc:1",
        agent_id="agent-a",
        excerpt="Check timeout first.",
        confidence=0.8,
        functional=True,
    )
    second = graph.link("agent-a", "applies", "rule-timeout", "doc:2")
    assert first.id != second.id and first.content_hash != second.content_hash
    assert first.functional and not second.functional
    assert (first.subject, first.target, first.relation) == (
        "agent-a",
        "rule-timeout",
        "checks",
    )
    assert graph.get_edge(first.id) == first
    note = graph.observe(None, "verified", "yes", "review:1", edge_id=first.id)
    assert note.entity_key is None and note.edge_id == first.id
    assert graph.get_observation(note.id) == note
    assert graph.get_observation(999) is None and graph.get_edge(999) is None
    exported = graph.export()
    sources = {row["id"]: row for row in exported["provenance"]}
    assert sources[first.provenance_id] == {
        "id": first.provenance_id,
        "source": "doc:1",
        "excerpt": first.excerpt,
        "agent_id": "agent-a",
        "recorded_at": first.recorded_at,
        "refreshes_edge_id": None,
    }
    assert sources[note.provenance_id]["source"] == "review:1"
    assert set(exported) == {"entities", "edges", "observations", "provenance"}
    assert exported["edges"][0]["functional"] is True
    assert exported["entities"][0]["attributes"] == {}
    assert json.loads(json.dumps(exported)) == exported


@pytest.mark.parametrize("key", ["", "   ", "\t\n", "x\x00y", "\ud800"])
def test_reject_bad_keys(store: GraphStore, key: str) -> None:
    with pytest.raises(ValueError):
        store.add_entity(key)
    assert store.stats()["entities"] == store.stats()["provenance"] == 0


@pytest.mark.parametrize("field", ["name", "entity_type", "source", "agent_id", "excerpt"])
def test_no_blank_metadata(store: GraphStore, field: str) -> None:
    options: dict[str, Any] = {field: "  "}
    with pytest.raises(ValueError):
        store.add_entity("a", **options)
    assert not store.export()["entities"]


def test_nonfinite_attributes_rejected(store: GraphStore) -> None:
    with pytest.raises(ValueError, match="finite"):
        store.add_entity("a", attributes={"score": float("nan")})
    assert not store.export()["provenance"]


@pytest.mark.parametrize("subject,target", [("missing", "agent-a"), ("agent-a", "missing")])
def test_edges_require_both_endpoints(graph: GraphStore, subject: str, target: str) -> None:
    with pytest.raises(ValueError, match="entity not found"):
        graph.link(subject, "uses", target, "doc:1")
    assert graph.get_entity("missing") is None and graph.stats()["provenance"] == 3


@pytest.mark.parametrize(
    "entity,edge", [(None, None), ("agent-a", 1), ("missing", None), (None, 1)]
)
def test_observations_require_one_existing_subject(
    graph: GraphStore, entity: str | None, edge: int | None
) -> None:
    with pytest.raises(ValueError):
        graph.observe(entity, "limit", "2", "doc:1", edge_id=edge)
    assert graph.stats()["observations"] == 0 and graph.stats()["provenance"] == 3


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf"), False])
def test_confidence_bounds(graph: GraphStore, value: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        graph.link("agent-a", "uses", "rule-timeout", "doc:1", confidence=value)
    with pytest.raises(ValueError, match="confidence"):
        graph.observe("agent-a", "limit", "2", "doc:1", confidence=value)
    assert graph.stats()["provenance"] == 3


@pytest.mark.parametrize("value", [0, 0.5, 1])
def test_confidence_is_inclusive(graph: GraphStore, value: float) -> None:
    assert (
        graph.link("agent-a", "uses", "rule-timeout", "doc:1", confidence=value).confidence
        == value
    )
    assert graph.observe("agent-a", "limit", "2", "doc:1", confidence=value).confidence == value


@pytest.mark.parametrize("label", [" ", "\n", "\x00"])
def test_invalid_content_is_rejected(graph: GraphStore, label: str) -> None:
    with pytest.raises(ValueError, match="relation"):
        graph.link("agent-a", label, "rule-timeout", "doc:1")
    with pytest.raises(ValueError, match="predicate"):
        graph.observe("agent-a", label, "2", "doc:1")
    with pytest.raises(ValueError, match="value"):
        graph.observe("agent-a", "limit", label, "doc:1")
    with pytest.raises(ValueError, match="source"):
        graph.link("agent-a", "uses", "rule-timeout", label)
    with pytest.raises(ValueError, match="source"):
        graph.observe("agent-a", "limit", "2", label)


@pytest.mark.parametrize(
    "start,end",
    [
        ("invalid", None),
        ("2026-01-01", "bad"),
        ("2026-02-01", "2026-01-01"),
        ("2026-01-01", "2026-01-01"),
        ("2026-01-01", "2026-01-01T01:00:00+02:00"),
    ],
)
def test_invalid_validity(graph: GraphStore, start: str, end: str | None) -> None:
    with pytest.raises(ValueError):
        graph.link("agent-a", "uses", "rule-timeout", "doc:1", valid_from=start, valid_to=end)
    with pytest.raises(ValueError):
        graph.observe("agent-a", "limit", "2", "doc:2", valid_from=start, valid_to=end)
    assert graph.stats()["provenance"] == 3


def test_half_open_windows_and_utc_normalization(graph: GraphStore) -> None:
    start = datetime(2026, 1, 1, 1, tzinfo=timezone(timedelta(hours=1)))
    edge = graph.link(
        "agent-a",
        "uses",
        "rule-timeout",
        "doc:1",
        valid_from=start,
        valid_to="2026-01-01T02:00:00+01:00",
    )
    obs = graph.observe(
        "agent-a",
        "limit",
        "2",
        "doc:2",
        valid_from="2026-01-01",
        valid_to="2026-01-01T01:00:00Z",
    )
    assert edge.valid_from == obs.valid_from == "2026-01-01T00:00:00.000000Z"
    assert edge.valid_to == obs.valid_to == "2026-01-01T01:00:00.000000Z"
    assert (
        graph.observe(
            "agent-a", "limit", "2", "doc:2", valid_from=start, valid_to=datetime(2026, 1, 1, 1)
        )
        == obs
    )
    for instant, count in [
        ("2025-12-31T23:59:59.999999Z", 0),
        ("2026-01-01", 1),
        ("2026-01-01T00:59:59.999999Z", 1),
        ("2026-01-01T01:00:00Z", 0),
    ]:
        result = graph.query("agent-a", as_of=instant)
        assert len(result["observations"]) == len(result["edges"]) == count
    assert graph.query("agent-a", as_of="2027-01-01", include_history=True)["edges"]


def test_correction_closes_old_version_and_retains_citations(graph: GraphStore) -> None:
    first = graph.observe("agent-a", "limit", "1", "doc:1", valid_from="2026-01-01")
    second = graph.observe(
        "agent-a", "limit", "2", "doc:2", supersedes=first.id, valid_from="2026-02-01"
    )
    assert (
        graph.observe(
            "agent-a", "limit", "2", "doc:2", supersedes=first.id, valid_from="2026-02-01"
        )
        == second
    )
    closed = graph.get_observation(first.id)
    assert closed and closed.valid_to == second.valid_from and closed.superseded_by == second.id
    assert closed.content_hash == first.content_hash and closed.source == "doc:1"
    assert second.valid_to is None and second.superseded_by is None
    assert graph.query("agent-a", as_of="2026-01-31")["observations"][0]["id"] == first.id
    assert graph.query("agent-a", as_of="2026-02-01")["observations"][0]["id"] == second.id
    history = graph.query("agent-a", include_history=True)["observations"]
    assert [o["source"] for o in history] == ["doc:1", "doc:2"]


def test_identical_active_write_with_future_successor_is_idempotent(graph: GraphStore) -> None:
    first = graph.observe("agent-a", "limit", "1", "doc:1", valid_from="2026-01-01")
    graph.observe(
        "agent-a", "limit", "2", "doc:2", supersedes=first.id, valid_from="2999-01-01"
    )
    retry = graph.observe("agent-a", "limit", "1", "doc:1", valid_from="2026-01-01")
    assert retry.id == first.id
    assert graph.stats()["observations"] == 2
    assert len(graph.query("agent-a", as_of="2999-01-01")["observations"]) == 1


def test_reasserting_after_correction_gets_a_new_id(graph: GraphStore) -> None:
    first = graph.observe("agent-a", "limit", "1", "doc:1", recorded_at="2026-01-01")
    second = graph.observe(
        "agent-a", "limit", "2", "doc:2", supersedes=first.id, recorded_at="2026-01-02"
    )
    third = graph.observe(
        "agent-a", "limit", "1", "doc:1", supersedes=second.id, recorded_at="2026-01-03"
    )
    assert first.content_hash == third.content_hash and third.id != first.id
    assert graph.stats()["observations"] == 3
    assert graph.query("agent-a", as_of="2026-01-04")["observations"][0]["id"] == third.id


def test_edge_correction_stats_and_future_history(graph: GraphStore) -> None:
    first = graph.link("agent-a", "uses", "procedure-retry", "doc:1", valid_from="2026-01-01")
    second = graph.link(
        "agent-a", "uses", "rule-timeout", "doc:2", supersedes=first.id, valid_from="2026-03-01"
    )
    closed = graph.get_edge(first.id)
    assert closed and closed.valid_to == second.valid_from and closed.superseded_by == second.id
    assert graph.query("agent-a", as_of="2026-02-01")["edges"][0]["id"] == first.id
    assert graph.query("agent-a", as_of="2026-03-01")["edges"][0]["id"] == second.id
    assert graph.stats(as_of="2026-04-01") == {
        "entities": 3,
        "edges": 2,
        "active_edges": 1,
        "superseded_edges": 1,
        "observations": 0,
        "provenance": 5,
        "journal_mode": "wal",
    }
    assert graph.stats(as_of="2025-12-31")["active_edges"] == 0


def test_same_instant_correction_has_no_overlap(graph: GraphStore) -> None:
    old = graph.observe("agent-a", "limit", "1", "doc:1", valid_from="2026-01-01")
    new = graph.observe(
        "agent-a", "limit", "2", "doc:2", valid_from="2026-01-01", supersedes=old.id
    )
    rows = graph.query("agent-a", as_of="2026-01-01")["observations"]
    assert [row["id"] for row in rows] == [new.id]


@pytest.mark.parametrize("bad_id", [-1, 0, 999, True, 2**63])
def test_correction_requires_real_id(graph: GraphStore, bad_id: int) -> None:
    with pytest.raises(ValueError, match="supersedes"):
        graph.observe("agent-a", "limit", "2", "doc:2", supersedes=bad_id)
    assert not graph.export()["observations"]


def test_reject_cross_subject_cross_relation_and_branching(graph: GraphStore) -> None:
    obs = graph.observe("agent-a", "limit", "1", "doc:1")
    edge = graph.link("agent-a", "uses", "procedure-retry", "doc:2")
    before = graph.export()
    for subject, predicate in [("rule-timeout", "limit"), ("agent-a", "delay")]:
        with pytest.raises(ValueError, match="same subject"):
            graph.observe(subject, predicate, "2", "doc:3", supersedes=obs.id)
        with pytest.raises(ValueError, match="same subject"):
            graph.link(subject, predicate, "procedure-retry", "doc:3", supersedes=edge.id)
    with pytest.raises(ValueError, match="same subject"):
        graph.observe(None, "limit", "2", "doc:3", edge_id=edge.id, supersedes=obs.id)
    assert graph.export() == before
    graph.link("agent-a", "uses", "rule-timeout", "doc:3", supersedes=edge.id)
    with pytest.raises(ValueError, match="already superseded"):
        graph.link("agent-a", "uses", "procedure-retry", "doc:4", supersedes=edge.id)


@pytest.mark.parametrize("start", ["2025-12-31", "2026-02-02"])
def test_correction_cannot_extend_original_interval(graph: GraphStore, start: str) -> None:
    edge = graph.link(
        "agent-a",
        "uses",
        "procedure-retry",
        "doc:1",
        valid_from="2026-01-01",
        valid_to="2026-02-01",
    )
    with pytest.raises(ValueError, match="interval"):
        graph.link(
            "agent-a", "uses", "rule-timeout", "doc:2", valid_from=start, supersedes=edge.id
        )
    assert graph.get_edge(edge.id) == edge
