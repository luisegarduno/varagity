"""Graph engines — one adapter per file, discovered via registry.

**Importing this package must not import a single engine library.** The
adapter imports ``lightrag`` inside
``varagity.graph.base.GraphEngine.session`` even though it is a main
dependency, so the registry stays free, unit tests never touch the engine,
and CI's collection cost is unchanged. ``tests/unit/test_graph_engines.py``
fails if that ever regresses.
"""

from varagity.graph.base import (
    GRAPH_ENGINE_REGISTRY,
    GraphEngine,
    GraphSession,
    get_graph_engine,
    register,
)
from varagity.graph.engines import lightrag as _lightrag  # noqa: F401

__all__ = [
    "GRAPH_ENGINE_REGISTRY",
    "GraphEngine",
    "GraphSession",
    "get_graph_engine",
    "register",
]
