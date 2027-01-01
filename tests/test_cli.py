from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from context_graph_memory import GraphStore
from context_graph_memory.cli import main


@pytest.fixture
def run(db_path: Path, capsys: pytest.CaptureFixture[str]) -> Callable[[str], str]:
    def invoke(command: str) -> str:
        assert main(["--db", str(db_path), *shlex.split(command)]) == 0
        captured = capsys.readouterr()
        assert not captured.err
        return captured.out

    return invoke


def test_cli_lifecycle_and_export(run: Callable[[str], str], db_path: Path) -> None:
    assert "Ready" in run("init") and db_path.exists()
    assert "Agent A" in run("add-entity agent-a --name 'Agent A' --type agent")
    updated = json.loads(run("""add-entity agent-a --attributes '{"retries":2}' --json"""))
    assert updated["id"] == 1 and updated["attributes"] == {"retries": 2}
    assert updated["name"] == "Agent A" and updated["type"] == "agent"
    run("add-entity procedure-retry --source guide:1")
    run("add-entity rule-timeout")
    first = json.loads(
        run(
            "observe agent-a retries once --source notes:1 --confidence 0.8 --agent-id agent-a "
            "--excerpt 'retry once' --valid-from 2026-01-01 --json"
        )
    )
    assert first["confidence"] == 0.8 and first["agent_id"] == "agent-a"
    assert first["excerpt"] == "retry once"
    assert "twice" in run(
        f"observe agent-a retries twice --source notes:2 "
        f"--supersedes {first['id']} --valid-from 2026-01-02"
    )
    edge = json.loads(
        run(
            "link agent-a uses procedure-retry --source guide:1 --functional "
            "--valid-from 2026-01-01 --confidence 0.7 --json"
        )
    )
    assert edge["subject"] == "agent-a" and edge["functional"] and edge["confidence"] == 0.7
    assert "edge:1" in run(f"observe --edge {edge['id']} confirmed true --source review:1")
    assert "rule-timeout" in run("link procedure-retry checks rule-timeout --source guide:2")
    assert "twice" in run("query agent-a") and "once" not in run("query agent-a")
    history = run("query agent-a --history")
    assert "once" in history and "superseded by" in history and "notes:1" in history
    query = json.loads(run("query agent-a --hops 2 --history --json"))
    assert [e["hops"] for e in query["entities"]] == [0, 1, 2]
    assert len(query["observations"]) == 3
    assert len(json.loads(run("query agent-a --hops 0 --json"))["observations"]) == 1
    assert "once" in run("query agent-a --as-of 2026-01-01")
    assert "twice" in run("query --search TWICE")
    assert "No results" in run("query --search once")
    assert "once" in run("query --search once --history")
    snapshot = json.loads(run("export"))
    assert snapshot == json.loads(run("export --json"))
    assert {name: len(rows) for name, rows in snapshot.items()} == {
        "entities": 3,
        "edges": 2,
        "observations": 3,
        "provenance": 9,
    }
    assert snapshot["observations"][0]["superseded_by"] == 2
    assert snapshot["observations"][0]["valid_to"] == snapshot["observations"][1]["valid_from"]
    assert snapshot["provenance"][first["provenance_id"] - 1]["source"] == "notes:1"


def test_cli_link_correction_and_expiry(graph: GraphStore, run: Callable[[str], str]) -> None:
    run("link agent-a uses procedure-retry --source doc:1 --recorded-at 2026-01-01")
    run(
        "link agent-a uses rule-timeout --source doc:2 --supersedes 1 "
        "--valid-from 2026-01-10 --valid-to 2026-01-20"
    )
    assert "procedure-retry" in run("query agent-a --as-of 2026-01-09")
    assert "procedure-retry" not in run("query agent-a --as-of 2026-01-10")
    assert "rule-timeout" in run("query agent-a --as-of 2026-01-10")
    assert "edge:" not in run("query agent-a --as-of 2026-01-20")
    assert len(json.loads(run("query agent-a --include-history --json"))["edges"]) == 2


def test_direction_keeps_other_workers_out_of_a_pack(run: Callable[[str], str]) -> None:
    for key in ("worker-a", "worker-b", "policy", "rule"):
        run(f"add-entity {key}")
    run("link worker-a follows policy --source plan:1")
    run("link worker-b follows policy --source plan:2")
    run("link policy requires rule --source plan:3")
    run("observe worker-b task unrelated --source queue:2")
    run("observe rule limit 2 --source guide:1")

    assert "unrelated" in json.loads(run("pack worker-a --json"))["text"]
    pack = json.loads(run("pack worker-a --direction outgoing --json"))
    assert "guide:1" in pack["text"] and "worker-b" not in pack["text"]
    assert (pack["items_included"], pack["items_dropped"]) == (6, 0)
    users = json.loads(run("query policy --direction incoming --json"))
    assert [e["key"] for e in users["entities"]] == ["policy", "worker-a", "worker-b"]
    assert [e["subject"] for e in users["edges"]] == ["worker-a", "worker-b"]


@pytest.mark.parametrize("budget", [0, 10, 30, 200])
def test_cli_pack_text_matches_json_and_report_is_separate(
    graph: GraphStore, db_path: Path, capsys: pytest.CaptureFixture[str], budget: int
) -> None:
    graph.link("agent-a", "uses", "procedure-retry", "guide:1", valid_from="2026-01-01")
    args = [
        "pack",
        "agent-a",
        "rule-timeout",
        "--db",
        str(db_path),
        "--budget",
        str(budget),
        "--hops",
        "1",
        "--decay",
        "0.5",
        "--as-of",
        "2026-01-01",
    ]
    assert main(args) == 0
    plain = capsys.readouterr()
    assert main(["--json", *args]) == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert not captured.err
    assert data["text"] == plain.out and len(plain.out) <= 4 * budget
    assert data["estimated_tokens"] == (len(plain.out) + 3) // 4
    assert data["items_included"] + data["items_dropped"] == 4
    assert f"{data['items_included']} included" in plain.err
    assert f"{data['items_dropped']} dropped" in plain.err
    if budget == 200:
        assert "guide:1" in data["text"]
        assert [item["score"] for item in data["items"]] == [1, 1, 0.5, 0.5]


def test_cli_audit_findings_reported_with_success_exit(
    graph: GraphStore, run: Callable[[str], str]
) -> None:
    run("link agent-a uses procedure-retry --source doc:1 --valid-from 2026-01-01")
    run("link agent-a uses rule-timeout --source doc:2 --valid-from 2026-01-10")
    data = json.loads(run("audit --functional uses --stale-days 30 --as-of 2026-02-01 --json"))
    assert data["total"] == 2
    assert data["counts"]["stale_edges"] == data["counts"]["conflicting_edges"] == 1
    plain = run("audit --stale-days 30 --as-of 2026-02-01")
    assert plain.startswith("1 finding\n") and "Stale edges  1" in plain
    assert "last verified 2026-01-01" in plain
    assert "procedure-retry, rule-timeout" in run("audit --functional uses --as-of 2026-02-01")
    assert "0 findings" in run("audit --stale-days 31 --as-of 2026-02-01")


@pytest.mark.parametrize(
    "command",
    [
        "add-entity ' '",
        "add-entity a --attributes bad",
        "add-entity a --attributes null",
        "add-entity a --attributes '[]'",
        "link agent-a uses missing --source doc:1",
        "link agent-a uses rule-timeout --source doc:1 --confidence nan",
        "link agent-a uses rule-timeout --source doc:1 --valid-from bad",
        "observe agent-a retries 2 --source '  '",
        "observe agent-a retries 2 --source doc:1 --supersedes 99",
        "observe agent-a retries 2 --edge 1 --source doc:1",
        "observe retries 2 --source doc:1",
        "query missing",
        "query",
        "query --search doc --direction outgoing",
        "query agent-a --as-of invalid",
        "pack missing",
        "pack agent-a --budget -1",
        "pack agent-a --decay 0",
        "audit --stale-days -1",
    ],
)
def test_cli_errors_are_on_stderr_and_atomic(
    graph: GraphStore, db_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    before = graph.export()
    assert main([*shlex.split(command), "--db", str(db_path), "--json"]) == 1
    captured = capsys.readouterr()
    assert not captured.out and "error:" in captured.err
    assert "Traceback" not in captured.err
    assert graph.export() == before


@pytest.mark.parametrize("command", ["query a", "pack a", "audit", "export", "mcp"])
def test_read_commands_cannot_create_missing_db(
    db_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    assert main(["--db", str(db_path), *shlex.split(command)]) == 1
    assert not db_path.exists()
    captured = capsys.readouterr()
    assert not captured.out and "error:" in captured.err


@pytest.mark.parametrize(
    "command",
    [
        "link a uses b",
        "observe a p v",
        "query a --hops 99",
        "query a --direction sideways",
        "pack a --hops -1",
        "pack a --direction sideways",
        "pack",
    ],
)
def test_cli_usage_errors_exit_two(db_path: Path, command: str) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--db", str(db_path), *shlex.split(command)])
    assert error.value.code == 2
    assert not db_path.exists()


def test_module_entrypoint_and_command_list(db_path: Path) -> None:
    def invoke(*args: str) -> str:
        result = subprocess.run(
            [sys.executable, "-m", "context_graph_memory", *args],
            env={**os.environ, "PYTHONPATH": "src"},
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        assert not result.stderr
        return result.stdout

    help_text = invoke("--help")
    assert "{init,add-entity,link,observe,query,pack,audit,export,mcp}" in help_text
    assert json.loads(invoke("--json", "init", "--db", str(db_path))) == {
        "database": str(db_path),
        "journal_mode": "wal",
    }
    assert "agent-a" in invoke("--db", str(db_path), "add-entity", "agent-a")
    assert (
        json.loads(invoke("--db", str(db_path), "query", "agent-a", "--json"))["entity"]["id"]
        == 1
    )


def test_cli_default_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert (tmp_path / "memory.sqlite").is_file()


def test_invalid_unicode_attributes_do_not_break_export(
    run: Callable[[str], str], db_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run("init")
    invalid = json.dumps({"labels": ["ok", chr(0xD800)]})
    assert (
        main(["--db", str(db_path), "add-entity", "a", "--attributes", invalid, "--json"]) == 1
    )
    assert "Unicode" in capsys.readouterr().err
    assert not any(json.loads(run("export")).values())
    valid = {"labels": ["café", "Δ"]}
    assert (
        main(["add-entity", "a", "--attributes", json.dumps(valid), "--db", str(db_path)]) == 0
    )
    capsys.readouterr()
    assert json.loads(run("export"))["entities"][0]["attributes"] == valid


def test_audit_text_identifies_rows(graph: GraphStore, run: Callable[[str], str]) -> None:
    graph.observe("agent-a", "limit", "2", "doc:1")
    graph.observe("agent-a", "limit", "1", "doc:2")
    output = run("audit")
    assert 'agent-a  limit = "1", "2"  (observations 1, 2)' in output
    assert "entity:2  procedure-retry" in output
    assert "agent-a  agent-a" not in run("query agent-a")


def test_example_displays_both_time_windows_and_preserves_history(db_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "examples/retry.py", str(db_path)],
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert not result.stderr
    before, after = result.stdout.split("2026-01-10")
    assert "decision-1" in before and "decision-2" not in before
    assert "decision-2" in after and "decision-1" not in after
    assert "Audit found 0 issues." in after
    with GraphStore(db_path, read_only=True) as reader:
        assert reader.stats()["observations"] == 3
