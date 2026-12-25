from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest

from context_graph_memory import GraphStore, storage


def test_init_is_idempotent_with_four_wal_tables(db_path: Path) -> None:
    with GraphStore(db_path) as writer:
        agent = writer.add_entity("agent-a")
    with GraphStore(db_path) as reopened:
        assert reopened.get_entity("agent-a") == agent
    with closing(storage.connect(db_path, read_only=False)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert db.execute("PRAGMA busy_timeout").fetchone()[0] > 0
        assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        tables = db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        assert {row[0] for row in tables} == {"entities", "edges", "observations", "provenance"}
        assert not db.execute("PRAGMA foreign_key_check").fetchall()


def test_visibility_in_live_wal_and_after_reopen(db_path: Path) -> None:
    with GraphStore(db_path) as writer:
        writer.add_entity("agent-a")
        with GraphStore(db_path, read_only=True) as reader:
            assert reader.stats()["entities"] == 1
            writer.add_entity("rule-timeout")
            edge = writer.link("agent-a", "uses", "rule-timeout", "doc:1")
            writer.observe(None, "confirmed", "yes", "doc:2", edge_id=edge.id)
            expected = writer.export()
            assert reader.export() == expected
    with GraphStore(db_path, read_only=True) as reopened:
        assert reopened.export() == expected
        assert reopened.get_edge(edge.id) == edge


def test_read_only_open_is_not_initialization(tmp_path: Path) -> None:
    path = tmp_path / "graph #1?.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        GraphStore(path, read_only=True)
    assert not path.exists()
    path.touch()
    with pytest.raises(ValueError, match="not initialized"):
        GraphStore(path, read_only=True)
    assert path.read_bytes() == b""
    with GraphStore(path) as writer:
        writer.add_entity("a")
    with GraphStore(path, read_only=True) as reader:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            reader.add_entity("b")
        assert reader.get_entity("b") is None
        assert reader.get_entity("a") is not None


def test_read_only_enforced_even_if_query_only_disabled(
    graph: GraphStore, db_path: Path
) -> None:
    with closing(storage.connect(db_path, read_only=True)) as db:
        assert db.execute("PRAGMA query_only").fetchone()[0] == 1
        db.execute("PRAGMA query_only = OFF")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("UPDATE entities SET name = 'changed'")
    assert graph.stats()["entities"] == 3


@pytest.mark.parametrize("read_only", [True, False])
def test_reject_unrelated_database(db_path: Path, read_only: bool) -> None:
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("CREATE TABLE other (id TEXT)")
        with pytest.raises(ValueError, match="supported"):
            GraphStore(db_path, read_only=read_only)
        assert db.execute("SELECT name FROM sqlite_master").fetchall() == [("other",)]
        assert db.execute("PRAGMA journal_mode").fetchone()[0] != "wal"


def test_reject_older_schema(db_path: Path) -> None:
    with closing(sqlite3.connect(db_path)) as db:
        db.execute(f"PRAGMA application_id = {storage._APPLICATION_ID}")
        db.execute("PRAGMA user_version = 1")
    with pytest.raises(ValueError, match="supported"):
        GraphStore(db_path)


def test_failed_close_rolls_back_new_version_and_source(
    graph: GraphStore, db_path: Path
) -> None:
    old = graph.observe("agent-a", "limit", "1", "doc:1")
    before = graph.export()
    with closing(sqlite3.connect(db_path)) as db:
        db.execute(
            """CREATE TRIGGER reject_update BEFORE UPDATE ON observations
               BEGIN SELECT RAISE(ABORT, 'forced error'); END"""
        )
    with pytest.raises(sqlite3.IntegrityError, match="forced error"):
        graph.observe("agent-a", "limit", "2", "doc:2", supersedes=old.id)
    assert graph.export() == before


def test_constraints_survive_direct_sql(graph: GraphStore, db_path: Path) -> None:
    edge = graph.link("agent-a", "uses", "procedure-retry", "doc:1")
    graph.observe("agent-a", "limit", "1", "doc:1")
    with closing(storage.connect(db_path, read_only=False)) as db:
        for statement in [
            "UPDATE edges SET target = 'absent'",
            "UPDATE edges SET confidence = -1",
            "UPDATE edges SET superseded_by = id",
            "UPDATE observations SET confidence = 1.1",
            "UPDATE observations SET valid_to = '2001-01-01'",
            "UPDATE observations SET entity_key = NULL",
            f"UPDATE observations SET edge_id = {edge.id}",
            "UPDATE entities SET key = ''",
            "UPDATE provenance SET source = ' '",
        ]:
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(statement)
    assert graph.get_edge(edge.id) == edge


def test_locked_write_retries_and_succeeds(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(storage, "_BUSY_MS", 5)
    with GraphStore(db_path) as writer, closing(sqlite3.connect(db_path)) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        pauses: list[float] = []

        def release(delay: float) -> None:
            pauses.append(delay)
            blocker.rollback()

        monkeypatch.setattr(storage, "sleep", release)
        entity = writer.add_entity("agent-a")
        assert len(pauses) == 1 and pauses[0] > 0
        assert writer.get_entity("agent-a") == entity


def test_lock_retries_are_bounded(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(storage, "_BUSY_MS", 1)
    pauses: list[float] = []
    monkeypatch.setattr(storage, "sleep", pauses.append)
    with GraphStore(db_path) as writer, closing(sqlite3.connect(db_path)) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            writer.add_entity("a")
        assert len(pauses) == storage._ATTEMPTS - 1
        assert pauses == sorted(pauses)
        assert writer.get_entity("a") is None


def test_competing_corrections_are_serialized(graph: GraphStore, db_path: Path) -> None:
    original = graph.observe("agent-a", "limit", "1", "doc:1")
    barrier = Barrier(2, timeout=5)

    def correct(value: str) -> str:
        with GraphStore(db_path) as writer:
            barrier.wait()
            try:
                writer.observe("agent-a", "limit", value, "doc:2", supersedes=original.id)
            except ValueError as exc:
                assert "already superseded" in str(exc)
                return "conflict"
            return "created"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(correct, ["2", "3"])) == ["conflict", "created"]
    assert len(graph.export()["observations"]) == 2
    assert len(graph.query("agent-a")["observations"]) == 1


def test_simultaneous_initialization_and_deduplication(db_path: Path) -> None:
    barrier = Barrier(5, timeout=5)

    def create(index: int) -> int:
        barrier.wait()
        with GraphStore(db_path) as writer:
            writer.add_entity(f"agent-{index}")
            writer.add_entity("rule-timeout")
            return writer.observe("rule-timeout", "limit", "2", "policy:1").id

    with ThreadPoolExecutor(max_workers=5) as pool:
        assert len(set(pool.map(create, range(5)))) == 1
    with GraphStore(db_path, read_only=True) as reader:
        stats = reader.stats()
        assert stats["entities"] == 6
        assert stats["observations"] == 1
        assert stats["provenance"] == 7
