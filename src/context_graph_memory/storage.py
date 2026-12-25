"""SQLite setup, transaction boundaries, and shared visibility rules."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import sleep

_BUSY_MS = 200
_ATTEMPTS = 5
_APPLICATION_ID = 0x43474D31
_VERSION = 2

_TEMPORAL = """
    confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    valid_from TEXT NOT NULL,
    valid_to TEXT,
    recorded_at TEXT NOT NULL,
    provenance_id INTEGER NOT NULL REFERENCES provenance(id),
    content_hash TEXT NOT NULL CHECK (length(content_hash) = 64),
    CHECK (superseded_by IS NULL OR superseded_by != id),
    CHECK (valid_to IS NULL OR valid_from < valid_to
           OR (valid_from = valid_to AND superseded_by IS NOT NULL))
"""

_SCHEMA = (
    """CREATE TABLE provenance (
        id INTEGER PRIMARY KEY,
        source TEXT NOT NULL CHECK (length(trim(source)) > 0),
        excerpt TEXT,
        agent_id TEXT,
        recorded_at TEXT NOT NULL,
        refreshes_edge_id INTEGER REFERENCES edges(id)
    )""",
    """CREATE TABLE entities (
        id INTEGER PRIMARY KEY,
        key TEXT NOT NULL UNIQUE CHECK (length(trim(key)) > 0),
        name TEXT NOT NULL CHECK (length(trim(name)) > 0),
        type TEXT,
        attributes TEXT NOT NULL,
        created_at TEXT NOT NULL,
        recorded_at TEXT NOT NULL,
        provenance_id INTEGER NOT NULL REFERENCES provenance(id),
        content_hash TEXT NOT NULL UNIQUE CHECK (length(content_hash) = 64)
    )""",
    f"""CREATE TABLE edges (
        id INTEGER PRIMARY KEY,
        subject TEXT NOT NULL REFERENCES entities(key),
        relation TEXT NOT NULL CHECK (length(trim(relation)) > 0),
        target TEXT NOT NULL REFERENCES entities(key),
        functional INTEGER NOT NULL CHECK (functional IN (0, 1)),
        superseded_by INTEGER REFERENCES edges(id),
        {_TEMPORAL}
    )""",
    f"""CREATE TABLE observations (
        id INTEGER PRIMARY KEY,
        entity_key TEXT REFERENCES entities(key),
        edge_id INTEGER REFERENCES edges(id),
        predicate TEXT NOT NULL CHECK (length(trim(predicate)) > 0),
        value TEXT NOT NULL,
        superseded_by INTEGER REFERENCES observations(id),
        {_TEMPORAL},
        CHECK ((entity_key IS NULL) != (edge_id IS NULL))
    )""",
    "CREATE INDEX edge_subject ON edges(subject, relation)",
    "CREATE INDEX edge_target ON edges(target)",
    "CREATE INDEX observed_entity ON observations(entity_key, predicate)",
    "CREATE INDEX observed_edge ON observations(edge_id) WHERE edge_id IS NOT NULL",
    "CREATE UNIQUE INDEX edge_digest ON edges(content_hash, coalesce(superseded_by, 0))",
    """CREATE UNIQUE INDEX observation_digest
       ON observations(content_hash, coalesce(superseded_by, 0))""",
    f"PRAGMA application_id = {_APPLICATION_ID}",
    f"PRAGMA user_version = {_VERSION}",
)


def active(alias: str) -> str:
    """Half-open validity also handles a replacement scheduled for the future."""
    return f"{alias}.valid_from <= :at AND ({alias}.valid_to IS NULL OR :at < {alias}.valid_to)"


def _execute(db: sqlite3.Connection, sql: str) -> sqlite3.Cursor:
    for attempt in range(_ATTEMPTS):
        try:
            return db.execute(sql)
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if attempt == _ATTEMPTS - 1 or ("locked" not in message and "busy" not in message):
                raise
            sleep(0.01 * 2**attempt)
    raise AssertionError("unreachable")


@contextmanager
def transaction(db: sqlite3.Connection, *, write: bool = False) -> Iterator[None]:
    _execute(db, "BEGIN IMMEDIATE" if write else "BEGIN")
    try:
        yield
        _execute(db, "COMMIT")
    except BaseException:
        if db.in_transaction:
            db.rollback()
        raise


def _initialized(db: sqlite3.Connection) -> bool:
    # Inspect the schema and header in one snapshot during concurrent first opens.
    has_tables = _execute(db, "SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
    app_id = db.execute("PRAGMA application_id").fetchone()[0]
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if (app_id, version) == (_APPLICATION_ID, _VERSION):
        return True
    if has_tables or app_id or version:
        raise ValueError("not a supported context graph database")
    return False


def connect(path: str | Path, *, read_only: bool) -> sqlite3.Connection:
    if read_only:
        uri = Path(path).absolute().as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True, isolation_level=None)
    else:
        db = sqlite3.connect(str(path), isolation_level=None)
    try:
        db.row_factory = sqlite3.Row
        db.create_function("casefold", 1, str.casefold, deterministic=True)
        db.execute(f"PRAGMA busy_timeout = {_BUSY_MS}")
        db.execute("PRAGMA foreign_keys = ON")
        if read_only:
            db.execute("PRAGMA query_only = ON")
        with transaction(db):
            initialized = _initialized(db)
        if read_only:
            if not initialized:
                raise ValueError("database is not initialized")
            return db
        mode = _execute(db, "PRAGMA journal_mode = WAL").fetchone()[0]
        if mode != "wal" and str(path) != ":memory:":
            raise ValueError("WAL mode is unavailable for this database")
        if not initialized:
            with transaction(db, write=True):
                if not _initialized(db):
                    for statement in _SCHEMA:
                        db.execute(statement)
        return db
    except BaseException:
        db.close()
        raise
