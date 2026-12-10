"""Sparse (BM25) retrieval over Elasticsearch.

Searches the contextual BM25 index, then hydrates the full chunk records
from pgvector by the ``(doc_id, original_index)`` identity: Elasticsearch
only stores the identity and text fields, and grounded answers need the full
metadata (``source`` for citations, ``context`` for the prompt).
"""

import logging

from varagity.config import get_settings
from varagity.debug.show import check_verbose, v_retrieve
from varagity.retrieval.base import register
from varagity.stores.bm25_store import BM25Hit, ElasticsearchBM25
from varagity.stores.records import RetrievalTrace, RetrievedChunk
from varagity.stores.vector_store import ContextualVectorDB

logger = logging.getLogger(__name__)


def hydrate(
    scored_keys: list[tuple[tuple[str, int], float]],
    store: ContextualVectorDB,
    traces: dict[tuple[str, int], RetrievalTrace] | None = None,
) -> list[RetrievedChunk]:
    """Hydrate ``((doc_id, original_index), score)`` pairs into full chunk records, in order.

    A key missing from pgvector (the stores disagree, say after a partially
    failed ingest) is dropped with a warning rather than surfacing an
    uncitable result.

    Args:
        traces: Per-identity rank provenance to attach; when omitted the
            chunks carry ``trace=None``.
    """
    rows = store.fetch_by_identity([key for key, _ in scored_keys])
    chunks: list[RetrievedChunk] = []
    for key, score in scored_keys:
        row = rows.get(key)
        if row is None:
            logger.warning(
                "chunk %r is indexed in Elasticsearch but missing from pgvector — "
                "dropping it (re-run `ingest` to reconcile the stores)",
                key,
            )
            continue
        update: dict[str, object] = {"score": score}
        if traces is not None:
            update["trace"] = traces.get(key)
        chunks.append(row.model_copy(update=update))
    return chunks


@register("bm25")
class BM25Retriever:
    """Retriever backed by the contextual BM25 index."""

    def __init__(
        self,
        *,
        bm25: ElasticsearchBM25 | None = None,
        store: ContextualVectorDB | None = None,
    ) -> None:
        """Create the retriever; omitted dependencies resolve from settings per call."""
        self._bm25 = bm25
        self._store = store

    def encode_query(self, query: str, verbose: int | None = None) -> None:
        """Return ``None``: BM25 searches raw text and never encodes queries."""
        check_verbose(get_settings().DEFAULT_VERBOSE if verbose is None else verbose)
        return None

    def retrieve(
        self,
        query: str,
        k: int,
        verbose: int | None = None,
        *,
        query_vector: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the top-k chunks by BM25 relevance, hydrated from pgvector.

        Raises:
            elastic_transport.ConnectionError: If Elasticsearch is still
                unreachable after retries.
            psycopg.OperationalError: If the vector store is unreachable.
        """
        verbose = check_verbose(get_settings().DEFAULT_VERBOSE if verbose is None else verbose)
        hits = self._search_bm25(query, k, verbose)
        scored_keys = [((hit.doc_id, hit.original_index), hit.score) for hit in hits]
        # One arm: the BM25 ranking is the fused ranking.
        traces = {
            key: RetrievalTrace(
                bm25_rank=rank,
                bm25_score=score,
                fused_score=score,
                fused_rank=rank,
                final_rank=rank,
            )
            for rank, (key, score) in enumerate(scored_keys, start=1)
        }
        if self._store is not None:
            chunks = hydrate(scored_keys, self._store, traces=traces)
        else:
            with ContextualVectorDB() as store:
                chunks = hydrate(scored_keys, store, traces=traces)
        v_retrieve(chunks, verbose)
        return chunks

    def _search_bm25(self, query: str, k: int, verbose: int) -> list[BM25Hit]:
        """Run the BM25 search on the injected or a per-call store."""
        if self._bm25 is not None:
            return self._bm25.search(query, k, verbose=verbose)
        with ElasticsearchBM25() as bm25:
            return bm25.search(query, k, verbose=verbose)
