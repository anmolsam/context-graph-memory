from collections.abc import Iterator
from pathlib import Path

import pytest

from context_graph_memory import GraphStore


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "test.sqlite"


@pytest.fixture
def store(db_path: Path) -> Iterator[GraphStore]:
    with GraphStore(db_path) as memory:
        yield memory


@pytest.fixture
def graph(store: GraphStore) -> GraphStore:
    for key in ("agent-a", "procedure-retry", "rule-timeout"):
        store.add_entity(key, recorded_at="2026-01-01")
    return store
