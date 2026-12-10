"""Retrieval methods — one implementation per file, discovered via registry."""

from varagity.retrieval import bm25 as _bm25  # noqa: F401
from varagity.retrieval import hybrid as _hybrid  # noqa: F401
from varagity.retrieval import hyde as _hyde  # noqa: F401
from varagity.retrieval import reranked as _reranked  # noqa: F401
from varagity.retrieval import semantic as _semantic  # noqa: F401
from varagity.retrieval.base import (
    RETRIEVER_REGISTRY,
    Retriever,
    get_retriever,
    register,
)

__all__ = ["RETRIEVER_REGISTRY", "Retriever", "get_retriever", "register"]
