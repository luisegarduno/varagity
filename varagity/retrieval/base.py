"""Retriever protocol and registry."""

from typing import Protocol, runtime_checkable

from varagity.registry import Registry
from varagity.stores.records import RetrievedChunk


@runtime_checkable
class Retriever(Protocol):
    """Interface every retrieval method implements.

    The registry instantiates each method without arguments, so importing one
    does no I/O. Stores and model clients the caller didn't inject then
    resolve from settings on every call: a fresh connection per query keeps a
    long-lived chat session robust, and a settings change needs no restart.
    Tests and the eval harness inject their own.

    ``runtime_checkable`` because the protocol appears in Prefect flow
    signatures (``varagity.pipeline.query_flow``): Prefect builds a pydantic
    parameter schema from the annotations at decoration time, which requires
    types usable with ``isinstance``.
    """

    def encode_query(self, query: str, verbose: int | None = None) -> list[float] | None:
        """Encode a query into the vector its ``retrieve`` would use, or ``None`` (``bm25``).

        Split out of ``retrieve`` so the query flow can run query embedding
        as its own tracked stage and pass the result back via
        ``query_vector``.

        Args:
            query: The user's query, unformatted: each method owns its own
                query encoding (e5 query mode for ``semantic``).
        """
        ...

    def retrieve(
        self,
        query: str,
        k: int,
        verbose: int | None = None,
        *,
        query_vector: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the top-k chunks for a query, best first.

        Args:
            query: The user's query, unformatted: each method owns its own
                query encoding (e5 query mode for ``semantic``).
            query_vector: Pre-computed ``encode_query`` output; when
                omitted, methods that need a vector encode the query
                themselves. Methods that don't (``bm25``) ignore it.
        """
        ...


RETRIEVER_REGISTRY: Registry[Retriever] = Registry("retrieval method")
register = RETRIEVER_REGISTRY.register
get_retriever = RETRIEVER_REGISTRY.lookup
