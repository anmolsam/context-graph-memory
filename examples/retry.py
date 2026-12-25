"""Compare the retry limit before and after a correction in a fresh local graph."""

import argparse
from pathlib import Path

from context_graph_memory import GraphStore
from context_graph_memory.audit import audit
from context_graph_memory.pack import build_pack


def record(graph: GraphStore) -> None:
    for key, name, kind in [
        ("agent-a", "Agent A", "agent"),
        ("procedure-retry", "Retry a request", "procedure"),
        ("rule-timeout", "Request timeout", "rule"),
    ]:
        graph.add_entity(key, name, entity_type=kind, recorded_at="2026-01-01")
    graph.link("agent-a", "follows", "procedure-retry", "guide:1", recorded_at="2026-01-01")
    graph.link("procedure-retry", "checks", "rule-timeout", "guide:2", recorded_at="2026-01-01")
    graph.observe("rule-timeout", "seconds", "10", "policy:1", recorded_at="2026-01-01")
    first = graph.observe(
        "procedure-retry",
        "limit",
        "1",
        "decision-1",
        agent_id="agent-a",
        recorded_at="2026-01-01",
    )
    graph.observe(
        "procedure-retry",
        "limit",
        "2",
        "decision-2",
        agent_id="agent-b",
        recorded_at="2026-01-10",
        supersedes=first.id,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    if args.database.exists():
        parser.error("choose a fresh database path")
    with GraphStore(args.database) as graph:
        record(graph)
        for date in ("2026-01-09", "2026-01-10"):
            pack = build_pack(graph, ["agent-a"], budget=200, hops=2, as_of=date)
            print(f"{date}  {pack.estimated_tokens}/{pack.budget} estimated tokens")
            print(pack.text)
        report = audit(graph, as_of="2026-01-10")
        print(f"Audit found {report['total']} issues.")


if __name__ == "__main__":
    main()
