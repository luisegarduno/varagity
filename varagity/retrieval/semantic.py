"""Dense (semantic) retrieval over pgvector.

Embeds the query in e5 **query mode** — the asymmetric counterpart of the
passage-mode embedding used at ingest time — and runs the cosine top-k
search of ``varagity.stores.vector_store.ContextualVectorDB``.
"""

from varagity.config import get_settings
from varagity.debug.show import check_verbose, v_retrieve
from varagity.models.embeddings import EmbeddingsClient
from varagity.models.registry import get_model
from varagity.retrieval.base import register
from varagity.stores.records import RetrievalTrace, RetrievedChunk
from varagity.stores.vector_store import ContextualVectorDB


@register("semantic")
class SemanticRetriever:
    """Retriever backed by the pgvector cosine index."""

    def __init__(
        self,
        *,
        store: ContextualVectorDB | None = None,
        embeddings: EmbeddingsClient | None = None,
    ) -> None:
        """Create the retriever; omitted dependencies resolve from settings per call."""
        self._store = store
        self._embeddings = embeddings

    def encode_query(self, query: str, verbose: int | None = None) -> list[float]:
        """Embed a query in e5 query mode.

        Raises:
            openai.APIError: If query embedding still fails after retries.
        """
        verbose = check_verbose(get_settings().DEFAULT_VERBOSE if verbose is None else verbose)
        embeddings = self._embeddings if self._embeddings is not None else get_model("embedding")
        return embeddings.embed_query(query, verbose=verbose)

    def retrieve(
        self,
        query: str,
        k: int,
        verbose: int | None = None,
        *,
        query_vector: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the top-k chunks by cosine similarity.

        Raises:
            openai.APIError: If query embedding still fails after retries.
            psycopg.OperationalError: If the vector store is unreachable.
        """
        verbose = check_verbose(get_settings().DEFAULT_VERBOSE if verbose is None else verbose)
        if query_vector is None:
            query_vector = self.encode_query(query, verbose=verbose)
        if self._store is not None:
            chunks = self._store.search(query_vector, k, verbose=verbose)
        else:
            with ContextualVectorDB() as store:
                chunks = store.search(query_vector, k, verbose=verbose)
        # One arm: the cosine ranking is the fused ranking.
        chunks = [
            chunk.model_copy(
                update={
                    "trace": RetrievalTrace(
                        semantic_rank=rank,
                        semantic_score=chunk.score,
                        fused_score=chunk.score,
                        fused_rank=rank,
                        final_rank=rank,
                    )
                }
            )
            for rank, chunk in enumerate(chunks, start=1)
        ]
        v_retrieve(chunks, verbose)
        return chunks
