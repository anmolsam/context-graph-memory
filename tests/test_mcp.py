from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from io import StringIO
from pathlib import Path
from typing import Any

import pytest

from context_graph_memory import MAX_HOPS, GraphStore, __version__
from context_graph_memory.audit import audit
from context_graph_memory.mcp import serve
from context_graph_memory.pack import build_pack


def request(request_id: int | str, method: str, **params: object) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}


def tool(request_id: int, name: str, **arguments: object) -> dict[str, object]:
    return request(request_id, "tools/call", name=name, arguments=arguments)


def run_server(path: Path, *requests: object) -> list[dict[str, Any]]:
    lines = [item if isinstance(item, str) else json.dumps(item) for item in requests]
    output = StringIO()
    serve(path, StringIO("\n".join(lines) + "\n"), output)
    return [json.loads(line) for line in output.getvalue().splitlines()]


def payload(response: dict[str, Any]) -> Any:
    result = response["result"]
    assert result["isError"] is False
    assert len(result["content"]) == 1
    assert result["content"][0]["type"] == "text"
    return json.loads(result["content"][0]["text"])


def counts(db: sqlite3.Connection) -> tuple[int, ...]:
    return tuple(
        db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in ("entities", "edges", "observations", "provenance")
    )


def test_stdio_process_with_live_wal_and_no_mutations(graph: GraphStore, db_path: Path) -> None:
    old = graph.observe("agent-a", "limit", "one", "doc:1", valid_from="2026-01-01")
    graph.observe(
        "agent-a", "limit", "two", "doc:2", supersedes=old.id, valid_from="2026-01-02"
    )
    graph.link("agent-a", "uses", "procedure-retry", "doc:3", valid_from="2026-01-01")
    before = graph.export()
    at = "2026-02-01"
    messages = [
        request("start", "initialize", protocolVersion="2025-06-18"),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        request(1, "ping"),
        request(2, "tools/list"),
        tool(3, "graph_query", key="agent-a", as_of=at),
        tool(4, "graph_pack", seeds=["agent-a"], budget=80, hops=2, decay=0.8, as_of=at),
        tool(5, "graph_audit", stale_days=20, functional_relations=["uses"], as_of=at),
        tool(6, "graph_stats", as_of=at),
        tool(7, "graph_query", search="one", include_history=True),
        tool(8, "graph_query", search="one", as_of=at),
        tool(9, "graph_add", subject="extra"),
        request(10, "unknown"),
    ]
    with closing(sqlite3.connect(db_path)) as check:
        version = check.execute("PRAGMA data_version").fetchone()
        assert counts(check) == (3, 1, 2, 6)
        main_bytes = db_path.read_bytes()
        wal = db_path.with_name(db_path.name + "-wal")
        wal_bytes = wal.read_bytes()
        process = subprocess.run(
            [sys.executable, "-m", "context_graph_memory", "--db", str(db_path), "mcp"],
            env={**os.environ, "PYTHONPATH": "src"},
            input="".join(json.dumps(message) + "\n" for message in messages),
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        )
        assert not process.stderr
        assert counts(check) == (3, 1, 2, 6)
        assert version == check.execute("PRAGMA data_version").fetchone()
        assert db_path.read_bytes() == main_bytes and wal.read_bytes() == wal_bytes
    assert graph.export() == before
    replies = [json.loads(line) for line in process.stdout.splitlines()]
    assert all(reply["jsonrpc"] == "2.0" for reply in replies)
    assert [reply["id"] for reply in replies] == ["start", *range(1, 11)]
    init = replies[0]["result"]
    assert init["protocolVersion"] == "2025-06-18"
    assert init["serverInfo"] == {"name": "context-graph-memory", "version": __version__}
    assert set(init["capabilities"]) == {"tools"}
    assert replies[1]["result"] == {}
    definitions = replies[2]["result"]["tools"]
    assert [item["name"] for item in definitions] == [
        "graph_query",
        "graph_pack",
        "graph_audit",
        "graph_stats",
    ]
    for definition in definitions:
        assert definition["annotations"]["readOnlyHint"] is True
        assert definition["annotations"]["destructiveHint"] is False
        schema = definition["inputSchema"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert set(schema["required"]) <= set(schema["properties"])
    assert definitions[1]["inputSchema"]["properties"]["hops"]["maximum"] == MAX_HOPS
    for definition in definitions[:2]:
        direction = definition["inputSchema"]["properties"]["direction"]
        assert direction["default"] == "both"
        assert set(direction["enum"]) == {"both", "outgoing", "incoming"}
    assert payload(replies[3]) == graph.query("agent-a", as_of=at)
    assert (
        payload(replies[4])
        == build_pack(graph, ["agent-a"], budget=80, hops=2, decay=0.8, as_of=at).to_dict()
    )
    assert payload(replies[5]) == audit(
        graph, stale_days=20, functional_relations=["uses"], as_of=at
    )
    assert payload(replies[6]) == graph.stats(as_of=at)
    assert payload(replies[7])["observations"][0]["id"] == old.id
    assert not payload(replies[8])["observations"]
    assert replies[9]["error"]["code"] == -32602
    assert replies[10]["error"]["code"] == -32601


def test_mcp_query_and_pack_follow_requested_direction(
    graph: GraphStore, db_path: Path
) -> None:
    graph.link("agent-a", "uses", "procedure-retry", "doc:1")
    graph.link("procedure-retry", "checks", "rule-timeout", "doc:2")
    query, pack = run_server(
        db_path,
        tool(1, "graph_query", key="procedure-retry", direction="outgoing"),
        tool(2, "graph_pack", seeds=["procedure-retry"], direction="incoming"),
    )
    assert [edge["source"] for edge in payload(query)["edges"]] == ["doc:2"]
    text = payload(pack)["text"]
    assert "agent-a" in text and "rule-timeout" not in text


def test_all_tools_leave_closed_database_bytes_unchanged(db_path: Path) -> None:
    with GraphStore(db_path) as writer:
        writer.add_entity("agent-a")
        writer.add_entity("rule-timeout")
        first = writer.link("agent-a", "checks", "rule-timeout", "doc:1")
        writer.link("agent-a", "checks", "agent-a", "doc:2", supersedes=first.id)
        writer.observe("agent-a", "limit", "2", "doc:3")
        expected = writer.stats()
    original = db_path.read_bytes()
    replies = run_server(
        db_path,
        tool(1, "graph_query", key="agent-a", include_history=True),
        tool(2, "graph_pack", seeds=["agent-a"], budget=0),
        tool(3, "graph_audit"),
        tool(4, "graph_stats"),
    )
    assert len(payload(replies[0])["edges"]) == 2
    assert payload(replies[1])["text"] == ""
    assert payload(replies[2])["total"] == 0
    assert payload(replies[3]) == expected
    assert expected["journal_mode"] == "wal"
    assert expected["active_edges"] == expected["superseded_edges"] == 1
    assert db_path.read_bytes() == original
    with GraphStore(db_path, read_only=True) as reader:
        assert reader.stats() == expected


@pytest.mark.parametrize(
    ("bad_request", "code"),
    [
        ("malformed", -32700),
        ('{"id":NaN}', -32700),
        ("", -32700),
        ([], -32600),
        ({"method": "ping", "id": 1}, -32600),
        ({"jsonrpc": "2.0", "method": "ping", "id": True}, -32600),
        ({"jsonrpc": "2.0", "method": "tools/call", "id": 1, "params": []}, -32602),
        (request(1, "other"), -32601),
        (request(1, "tools/call"), -32602),
        (request(1, "tools/call", name="graph_query", arguments=[]), -32602),
        (tool(1, "graph_query"), -32602),
        (tool(1, "graph_query", key=" "), -32602),
        (tool(1, "graph_query", search=None), -32602),
        (tool(1, "graph_query", key="a", include_history=1), -32602),
        (tool(1, "graph_query", key="a", db="new.sqlite"), -32602),
        (tool(1, "graph_query", key="a", hops=MAX_HOPS + 1), -32602),
        (tool(1, "graph_query", key="a", hops=True), -32602),
        (tool(1, "graph_query", key="a", direction="sideways"), -32602),
        (tool(1, "graph_pack", seeds=[]), -32602),
        (tool(1, "graph_pack", seeds="agent-a"), -32602),
        (tool(1, "graph_pack", seeds=["agent-a", 2]), -32602),
        (tool(1, "graph_pack", seeds=["a"], decay=0), -32602),
        (tool(1, "graph_pack", seeds=["a"], decay=True), -32602),
        (tool(1, "graph_pack", seeds=["a"], budget=-1), -32602),
        (tool(1, "graph_pack", seeds=["a"], budget=1.5), -32602),
        (tool(1, "graph_pack", seeds=["a"], hops=-1), -32602),
        (tool(1, "graph_pack", seeds=["a"], direction="sideways"), -32602),
        (tool(1, "graph_audit", functional_relations=[""]), -32602),
        (tool(1, "graph_audit", stale_days=-1), -32602),
        (tool(1, "graph_stats", write=True), -32602),
        (tool(1, "graph_delete", key="a"), -32602),
    ],
)
def test_recover_after_invalid_request(
    store: GraphStore, db_path: Path, bad_request: object, code: int
) -> None:
    bad, good = run_server(db_path, bad_request, request(2, "ping"))
    assert bad["error"]["code"] == code and "result" not in bad
    if code in (-32700, -32600):
        assert bad["id"] is None
    else:
        assert bad["id"] == 1
    assert good == {"jsonrpc": "2.0", "id": 2, "result": {}}
    assert not any(store.export().values())


def test_notifications_missing_records_and_tool_errors(
    store: GraphStore, db_path: Path
) -> None:
    replies = run_server(
        db_path,
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "method": "ping"},
        tool(0, "graph_query", key="missing"),
        tool(1, "graph_pack", seeds=["missing"]),
        tool(2, "graph_audit", as_of="invalid"),
    )
    assert len(replies) == 3
    for reply in replies:
        assert reply["result"]["isError"] is True
        assert reply["result"]["content"][0]["type"] == "text"
    assert "not found" in replies[0]["result"]["content"][0]["text"]
    assert "ISO 8601" in replies[-1]["result"]["content"][0]["text"]


def test_unknown_protocol_negotiates_server_version(store: GraphStore, db_path: Path) -> None:
    (reply,) = run_server(db_path, request("start", "initialize", protocolVersion="unknown"))
    assert reply["result"]["protocolVersion"] == "2025-11-25"


def test_mcp_cannot_create_database(db_path: Path) -> None:
    with pytest.raises(sqlite3.OperationalError):
        run_server(db_path, request(1, "ping"))
    assert not db_path.exists()
