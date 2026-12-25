"""SQLite-backed temporal context graphs for multi-agent systems."""

from .graph import MAX_HOPS, Neighborhood
from .models import Edge, Entity, Observation, Provenance
from .store import GraphStore

__version__ = "0.1.0"

__all__ = [
    "MAX_HOPS",
    "Edge",
    "Entity",
    "GraphStore",
    "Neighborhood",
    "Observation",
    "Provenance",
]
