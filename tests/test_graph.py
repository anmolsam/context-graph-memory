from pathlib import Path
from typing import Any

import pytest

from context_graph_memory import MAX_HOPS, GraphStore


def test_breadth_first_shortest_distance_and_direction(store: GraphStore) -> None:
    for key in "abcdefg":
        store.add_entity(key)
    for source, target in ("ab", "ca", "bd", "cd", "db", "ed", "ef", "fg", "aa"):
        store.link(source, "uses", target, "doc:1")
    assert store.neighborhood(["a"]).depths == {"a": 0, "b": 1, "c": 1}
    result = store.neighborhood(["a"], hops=MAX_HOPS)
    assert result.depths == {"a": 0, "b": 1, "c": 1, "d": 2, "e": 3, "f": 4}
    assert [e.key for e in result.entities] == list("abcdef")
    assert len(result.edges) == len({e.id for e in result.edges}) == 8
    assert ("c", "a") in {(e.subject, e.target) for e in result.edges}


def test_direction_applies_at_every_hop_in_a_cycle(graph: GraphStore) -> None:
    first = graph.link("agent-a", "uses", "procedure-retry", "doc:1")
    middle = graph.link("procedure-retry", "checks", "rule-timeout", "doc:2")
    last = graph.link("rule-timeout", "limits", "agent-a", "doc:3")
    note = graph.observe(None, "verified", "yes", "review:1", edge_id=last.id)

    forward = graph.neighborhood(["agent-a"], hops=2, direction="outgoing")
    assert forward.depths == {"agent-a": 0, "procedure-retry": 1, "rule-timeout": 2}
    assert forward.edges == [first, middle] and not forward.observations
    reverse = graph.neighborhood(["agent-a"], hops=2, direction="incoming")
    assert reverse.depths == {"agent-a": 0, "rule-timeout": 1, "procedure-retry": 2}
    assert reverse.edges == [middle, last] and reverse.observations == [note]
    assert graph.neighborhood(["agent-a"], direction="both") == graph.neighborhood(["agent-a"])


def test_directed_search_respects_time_and_history(graph: GraphStore) -> None:
    old = graph.link("agent-a", "uses", "procedure-retry", "doc:1", valid_from="2026-01-01")
    graph.link(
        "agent-a", "uses", "rule-timeout", "doc:2", supersedes=old.id, valid_from="2026-01-10"
    )
    graph.link("procedure-retry", "checks", "agent-a", "doc:3", valid_from="2026-01-01")
    result = graph.query(
        "procedure-retry", direction="incoming", search="doc:", as_of="2026-01-10"
    )
    assert not result["edges"]
    history = graph.query(
        "procedure-retry", direction="incoming", search="doc:", include_history=True
    )
    assert [edge["id"] for edge in history["edges"]] == [old.id]
    with pytest.raises(ValueError, match="without a key"):
        graph.query(search="doc:", direction="incoming")


@pytest.mark.parametrize("direction", ["sideways", None, []])
def test_invalid_direction_even_at_zero_hops(graph: GraphStore, direction: Any) -> None:
    with pytest.raises(ValueError, match="direction"):
        graph.query("agent-a", direction=direction, hops=0)


def test_multiple_seeds_take_minimum_distance(graph: GraphStore) -> None:
    graph.link("agent-a", "uses", "procedure-retry", "doc:1")
    graph.link("procedure-retry", "checks", "rule-timeout", "doc:2")
    result = graph.neighborhood(["rule-timeout", "agent-a", "agent-a"], hops=2)
    assert result.depths == {"rule-timeout": 0, "agent-a": 0, "procedure-retry": 1}
    assert [e.key for e in result.entities] == ["agent-a", "rule-timeout", "procedure-retry"]
    assert len(result.edges) == 2


def test_zero_hops_keeps_only_seed_and_its_observations(graph: GraphStore) -> None:
    graph.link("agent-a", "uses", "procedure-retry", "doc:1")
    own = graph.observe("agent-a", "limit", "2", "doc:2")
    graph.observe("procedure-retry", "delay", "2", "doc:3")
    result = graph.neighborhood(["agent-a"], hops=0)
    assert result.depths == {"agent-a": 0}
    assert not result.edges and result.observations == [own]


def test_parallel_and_self_edges_keep_all_evidence(graph: GraphStore) -> None:
    first = graph.link("agent-a", "uses", "procedure-retry", "doc:1")
    second = graph.link("agent-a", "follows", "procedure-retry", "doc:2")
    loop = graph.link("agent-a", "checks", "agent-a", "doc:3")
    note = graph.observe(None, "verified", "yes", "doc:4", edge_id=second.id)
    result = graph.neighborhood(["agent-a"], hops=3)
    assert result.edges == [first, second, loop]
    assert result.observations == [note]
    assert len(result.entities) == 2


@pytest.mark.parametrize("hops", [-1, MAX_HOPS + 1, True])
def test_invalid_hop_depth(graph: GraphStore, hops: int) -> None:
    with pytest.raises(ValueError, match="hops"):
        graph.neighborhood(["agent-a"], hops=hops)


@pytest.mark.parametrize("seeds", [[], [""], ["agent-a", "absent"], "agent-a"])
def test_invalid_seeds(graph: GraphStore, seeds: list[str]) -> None:
    with pytest.raises(ValueError):
        graph.neighborhood(seeds)


def test_inactive_edges_exclude_targets_and_annotations(graph: GraphStore) -> None:
    expired = graph.link(
        "agent-a",
        "uses",
        "procedure-retry",
        "doc:1",
        valid_from="2025-01-01",
        valid_to="2026-01-01",
    )
    future = graph.link("agent-a", "checks", "rule-timeout", "doc:2", valid_from="2027-01-01")
    note = graph.observe(
        None, "comment", "old link", "doc:3", edge_id=expired.id, valid_from="2025-01-01"
    )
    at = "2026-01-01"
    assert graph.neighborhood(["agent-a"], as_of=at).depths == {"agent-a": 0}
    assert not graph.query(search="old link", as_of=at)["observations"]
    historical = graph.neighborhood(["agent-a"], as_of=at, include_history=True)
    assert historical.edges == [expired, future] and historical.observations == [note]
    assert graph.query(search="old link", as_of=at, include_history=True)["observations"]


def test_search_literal_unicode_casefold_and_scope(graph: GraphStore) -> None:
    graph.add_entity("agent-a", attributes={"state": "retriable"})
    graph.link("agent-a", "checks", "rule-timeout", "source:1")
    obs = graph.observe("agent-a", "retries", "100%_ready", "source:2", excerpt="Café")
    graph.observe("procedure-retry", "retries", "10000", "source:3")
    for term in ("ENT-A", "tries", "%_rea", "CAFÉ", "source:2"):
        assert graph.query("agent-a", search=term)["observations"][0]["id"] == obs.id
    assert len(graph.query(search="tries")["observations"]) == 2
    assert len(graph.query("agent-a", search="tries")["observations"]) == 1
    assert graph.query(search="RETRIABLE")["entities"][0]["key"] == "agent-a"
    assert graph.query(search="checks")["edges"][0]["target"] == "rule-timeout"
    assert not graph.query(search="' OR 1=1 --")["entities"]
    assert not graph.query(search="no-match")["observations"]


def test_query_requires_key_or_nonempty_search(graph: GraphStore) -> None:
    with pytest.raises(ValueError, match="key or search"):
        graph.query()
    with pytest.raises(ValueError, match="search"):
        graph.query(search=" ")


def test_wide_frontier_and_cross_batch_edges(tmp_path: Path) -> None:
    with GraphStore(tmp_path / "wide.sqlite") as store:
        store.add_entity("root")
        store.add_entity("leaf")
        for i in range(410):
            key = f"node-{i:03}"
            store.add_entity(key)
            store.link("root", "uses", key, "doc:1")
        store.link("node-404", "uses", "leaf", "doc:2")
        store.link("node-000", "checks", "node-409", "doc:3")
        note = store.observe("leaf", "value", "found", "doc:4")
        result = store.neighborhood(["root"], hops=2)
        assert len(result.entities) == 412 and len(result.edges) == 412
        assert result.depths["leaf"] == 2
        assert result.observations == [note]
