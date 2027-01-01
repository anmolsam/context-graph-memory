"""SQLite-backed temporal context graphs for multi-agent systems."""

from .graph import MAX_HOPS, Direction, Neighborhood
from .models import Edge, Entity, Observation, Provenance
from .store import GraphStore

__version__ = "0.2.0"

__all__ = [
    "MAX_HOPS",
    "Direction",
    "Edge",
    "Entity",
    "GraphStore",
    "Neighborhood",
    "Observation",
    "Provenance",
]
