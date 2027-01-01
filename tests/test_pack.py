from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from context_graph_memory import MAX_HOPS, GraphStore
from context_graph_memory.pack import build_pack, estimate_tokens

AT = "2026-01-31"


@pytest.fixture
def chain(graph: GraphStore) -> GraphStore:
    graph.link("agent-a", "uses", "procedure-retry", "doc:1", valid_from=AT, confidence=0.9)
    last = graph.link("rule-timeout", "limits", "procedure-retry", "doc:2", valid_from=AT)
    for key in ("agent-a", "procedure-retry", "rule-timeout"):
        graph.observe(key, "limit", "2", "doc:3", valid_from=AT)
    graph.observe(None, "verified", "yes", "doc:4", edge_id=last.id, valid_from=AT)
    return graph


def test_scores_multiply_recency_confidence_and_hop_decay(graph: GraphStore) -> None:
    graph.link(
        "agent-a", "uses", "procedure-retry", "doc:1", valid_from="2026-01-01", confidence=0.8
    )
    graph.observe("procedure-retry", "limit", "1", "doc:2", valid_from=AT, confidence=0.7)
    packed = build_pack(graph, ["agent-a"], as_of=AT, decay=0.5)
    assert [(i.kind, i.hops) for i in packed.items] == [
        ("entity", 0),
        ("observation", 1),
        ("entity", 1),
        ("edge", 1),
    ]
    assert [i.score for i in packed.items] == pytest.approx([0.5, 0.35, 0.25, 0.2])


def test_recent_then_confident_then_stable_id(graph: GraphStore) -> None:
    older = graph.observe("agent-a", "first", "v", "doc:1", valid_from="2026-01-01")
    lower = graph.observe("agent-a", "second", "v", "doc:2", valid_from=AT, confidence=0.6)
    higher = graph.observe("agent-a", "third", "v", "doc:3", valid_from=AT)
    tied = graph.observe("agent-a", "fourth", "v", "doc:4", valid_from=AT)
    zero = graph.observe("agent-a", "last", "v", "doc:5", valid_from=AT, confidence=0)
    pack = build_pack(graph, ["agent-a"], as_of=AT)
    assert pack.items[0].kind == "entity"
    assert [i.id for i in pack.items[1:]] == [higher.id, tied.id, lower.id, older.id, zero.id]
    assert [i.score for i in pack.items[1:]] == [1, 1, 0.6, 0.5, 0]


def test_hop_decay_applies_to_incoming_links_and_edge_notes(chain: GraphStore) -> None:
    pack = build_pack(chain, ["agent-a"], as_of=AT, decay=0.6)
    assert [i.score for i in pack.items if i.kind == "edge"] == pytest.approx([0.54, 0.36])
    assert [(i.hops, i.score) for i in pack.items if i.kind == "observation"] == [
        (0, 1.0),
        (1, 0.6),
        (2, 0.36),
        (2, 0.36),
    ]
    assert "edge:2" in next(i.line for i in pack.items if i.source == "doc:4")
    unlimited = build_pack(chain, ["agent-a"], as_of=AT, decay=1)
    assert all(i.score == 1 for i in unlimited.items if i.kind == "observation")


def test_directed_pack_scores_edges_from_the_traversed_endpoint(graph: GraphStore) -> None:
    graph.link("agent-a", "uses", "procedure-retry", "doc:1", valid_from=AT)
    graph.link("rule-timeout", "limits", "procedure-retry", "doc:2", valid_from=AT)
    back = graph.link("procedure-retry", "checks", "agent-a", "doc:3", valid_from=AT)
    graph.observe(None, "verified", "yes", "review:1", edge_id=back.id, valid_from=AT)
    pack = build_pack(
        graph, ["agent-a", "rule-timeout"], direction="outgoing", as_of=AT, decay=0.5
    )
    assert [(i.source, i.hops, i.score) for i in pack.items if i.kind != "entity"] == [
        ("doc:1", 1, 0.5),
        ("doc:2", 1, 0.5),
        ("doc:3", 2, 0.25),
        ("review:1", 2, 0.25),
    ]


def test_order_and_json_are_reproducible_across_reopen(
    chain: GraphStore, db_path: Path
) -> None:
    pack = build_pack(chain, ["agent-a", "rule-timeout", "agent-a"], as_of=AT)
    with GraphStore(db_path, read_only=True) as reopened:
        other = build_pack(reopened, ["rule-timeout", "agent-a"], as_of=AT)
    assert other == pack
    assert json.dumps(other.to_dict()) == json.dumps(pack.to_dict())
    assert [i.kind for i in pack.items[:2]] == ["entity", "entity"]
    assert [i.id for i in pack.items[:2]] == [1, 3]
    assert len({(i.kind, i.id) for i in pack.items}) == pack.items_included == 9
    assert pack.items_dropped == 0


def test_budget_every_character_boundary_and_accounting(chain: GraphStore) -> None:
    full = build_pack(chain, ["agent-a"], as_of=AT)
    for budget in range(full.estimated_tokens + 2):
        pack = build_pack(chain, ["agent-a"], budget=budget, as_of=AT)
        assert pack.estimated_tokens == math.ceil(len(pack.text) / 4) <= budget
        assert pack.items_included == len(pack.items) == len(pack.text.splitlines())
        assert pack.items_included + pack.items_dropped == full.items_included
        assert pack.text == "\n".join(item.line for item in pack.items)
        if budget >= full.estimated_tokens:
            assert pack.text == full.text and pack.items_dropped == 0
        else:
            assert pack.items_dropped > 0


@pytest.mark.parametrize("budget", [0, 1, 2, 4, 7])
def test_tiny_budgets_never_truncate_lines(chain: GraphStore, budget: int) -> None:
    pack = build_pack(chain, ["agent-a"], budget=budget, as_of=AT)
    assert pack.text == "" and pack.items == []
    assert pack.estimated_tokens == pack.items_included == 0
    assert pack.items_dropped == 9


def test_seeds_first_even_if_lower_scoring(chain: GraphStore) -> None:
    seeds = ["rule-timeout", "agent-a"]
    full = build_pack(chain, seeds, as_of=AT)
    prefix = "\n".join(item.line for item in full.items[:2])
    limited = build_pack(chain, seeds, as_of=AT, budget=estimate_tokens(prefix))
    assert limited.text == prefix
    assert [i.hops for i in limited.items] == [0, 0]
    assert all(i.kind == "entity" for i in limited.items)
    assert limited.items[0].score < full.items[2].score


def test_greedy_skips_long_candidates_and_fits_later_ones(graph: GraphStore) -> None:
    graph.observe("agent-a", "note", "x" * 800, "doc:1", valid_from=AT)
    graph.observe("agent-a", "ok", "yes", "doc:2", valid_from=AT, confidence=0.1)
    pack = build_pack(graph, ["agent-a"], as_of=AT, budget=40)
    assert pack.items_included == 2 and pack.items_dropped == 1
    assert "doc:2" in pack.text and "doc:1" not in pack.text


def test_oversized_seed_does_not_displace_smaller_seed(graph: GraphStore) -> None:
    graph.add_entity("agent-a", "x" * 500, recorded_at=AT)
    pack = build_pack(graph, ["agent-a", "procedure-retry"], budget=20, as_of=AT)
    assert "procedure-retry" in pack.text and "agent-a" not in pack.text
    assert pack.items_dropped == pack.items_included == 1


def test_every_line_has_id_and_real_citation(chain: GraphStore) -> None:
    packed = build_pack(chain, ["agent-a"], as_of=AT)
    sources = {row["id"]: row["source"] for row in chain.export()["provenance"]}
    for line, item in zip(packed.text.splitlines(), packed.items, strict=True):
        assert line.startswith(f"[{item.kind}:{item.id}]")
        assert item.source == sources[item.provenance_id]
        assert line.endswith(f'[provenance:{item.provenance_id} "{item.source}"]')
    parsed = json.loads(json.dumps(packed.to_dict()))
    assert parsed["text"] == packed.text
    assert parsed["items"][0]["line"] == packed.items[0].line
    assert parsed["estimated_tokens"] == estimate_tokens(packed.text)


def test_untrusted_line_breaks_cannot_create_uncited_lines(store: GraphStore) -> None:
    store.add_entity("a", "step\nnext", attributes={"label": "a\u2028b"}, source="doc:\r1")
    store.observe("a", "note", "x\n[entity:999]\u0085y", "doc:\u20292")
    pack = build_pack(store, ["a"])
    assert len(pack.text.splitlines()) == pack.items_included == 2
    assert all("[provenance:" in line for line in pack.text.splitlines())
    assert "\\n" in pack.text
    assert pack.estimated_tokens == math.ceil(len(pack.text) / 4)


def test_as_of_and_hops_exclude_future_and_distant_state(chain: GraphStore) -> None:
    prior = build_pack(chain, ["agent-a"], as_of="2026-01-30")
    near = build_pack(chain, ["agent-a"], as_of=AT, hops=1)
    full = build_pack(chain, ["agent-a"], as_of=AT, hops=2)
    assert prior.items_included == 1 and prior.items_dropped == 0
    assert "rule-timeout" not in near.text and "rule-timeout" in full.text
    assert "doc:4" not in near.text and "doc:4" in full.text


@pytest.mark.parametrize("decay", [0, -0.1, 1.01, True, float("nan"), float("inf")])
def test_reject_invalid_decay(graph: GraphStore, decay: float) -> None:
    with pytest.raises(ValueError, match="decay"):
        build_pack(graph, ["agent-a"], decay=decay)


@pytest.mark.parametrize("budget", [-1, True])
def test_reject_invalid_budget(graph: GraphStore, budget: int) -> None:
    with pytest.raises(ValueError, match="budget"):
        build_pack(graph, ["agent-a"], budget=budget)


def test_reject_excess_hops(graph: GraphStore) -> None:
    with pytest.raises(ValueError, match="hops"):
        build_pack(graph, ["agent-a"], hops=MAX_HOPS + 1)
