"""The retrieval strategy table: every strategy and both indexes (spec §16).

The one place the retrieval evals' rows are declared. A **strategy** is one
way of retrieving chunks for a question (semantic, hybrid, hybrid + rerank,
…). An **index** is one ingest of an eval's chunks into the ephemeral
stores: the non-contextual index holds the chunks as they are, the
contextual one situates each with its LLM-written blurb. A **config** is one
strategy measured on one index, under the key ``{strategy}_{index}``
(:func:`config_key`) — ``hybrid_rerank_contextual``, say.

:data:`STRATEGIES` and :data:`INDEXES` are the declarations. Everything else
is a view derived from them, never a second list:

- the configs an eval reports — each row on each index it lists;
- **the six** Contextual Retrieval strategies — ``semantic``, ``hybrid`` and
  ``hybrid_rerank``, each on both indexes (the rows flagged ``six``);
- :data:`NO_LLM_PER_QUERY` — the rows that call no LLM while retrieving;
- :data:`SWEEP_STRATEGIES` — the rows the chunker sweep measures again for
  every chunking strategy.

Each row's label, its index and its ``six`` flag are written into every
result config (:func:`varagity.eval.evaluate.measure_strategies`), so a
results file describes itself: the CLI table, and any later viewer, takes
its rows and groups from the document. Adding a strategy is one row here and
no other edit.

Declarations only: this module imports nothing from
:mod:`varagity.eval.evaluate`, which imports it.
"""

from collections.abc import Callable
from dataclasses import dataclass

from varagity.eval.containers import EphemeralStores
from varagity.models.embeddings import EmbeddingsClient
from varagity.models.llm import LLMClient
from varagity.models.rerank import RerankClient
from varagity.retrieval.base import Retriever
from varagity.retrieval.bm25 import BM25Retriever
from varagity.retrieval.hybrid import HybridRetriever
from varagity.retrieval.hyde import HydeRetriever
from varagity.retrieval.reranked import RerankedRetriever
from varagity.retrieval.semantic import SemanticRetriever


@dataclass(frozen=True)
class EvalIndex:
    """One ingest of an eval's chunks: the ``{index}`` half of a config key.

    Attributes:
        key: The index's name in config keys and result files.
        label: The heading its configs sit under in a results table.
        contextualize: Whether the index has blurbs — the ``CONTEXTUALIZE``
            pin its ingest and its measurements run under.
    """

    key: str
    label: str
    contextualize: bool


NONCONTEXTUAL_INDEX = EvalIndex("noncontextual", "non-contextual index", contextualize=False)
"""The chunks as they are: no blurbs."""

CONTEXTUAL_INDEX = EvalIndex("contextual", "contextual index", contextualize=True)
"""The same chunks, each with its situating blurb."""

INDEXES: tuple[EvalIndex, ...] = (NONCONTEXTUAL_INDEX, CONTEXTUAL_INDEX)
"""Both indexes, in the order an eval builds them.

The order matters to the loop that runs them: the answer key is checked
against the first index, and the last one is still loaded when the loop
returns, which is where the chunker sweep starts.
"""


@dataclass(frozen=True)
class RetrieverDeps:
    """What a strategy builds its retriever from.

    One per eval run — the run's ephemeral stores and its live model
    clients — so every row's retriever reads the same index.

    Attributes:
        stores: The ephemeral stores the run ingests into.
        embeddings: Embeddings client (query encoding, HyDE passages).
        rerank: Cross-encoder client for the rerank rows.
        llm: Chat client for the rows that call the LLM per question (the
            HyDE rows); ``None`` leaves them to resolve one via the model
            registry.
    """

    stores: EphemeralStores
    embeddings: EmbeddingsClient
    rerank: RerankClient
    llm: LLMClient | None = None


@dataclass(frozen=True)
class Strategy:
    """One row of the strategy table: the ``{strategy}`` half of a config key.

    Attributes:
        key: The strategy's name in config keys and result files.
        label: The display label written into each of its result configs.
        build: Builds the row's retriever over one run's stores and clients.
        indexes: Keys of the indexes the row is measured on (both, unless
            the row says otherwise).
        six: Whether the row is one of the six Contextual Retrieval
            strategies, on every index it lists.
        llm_per_query: Whether retrieving calls the LLM for every question
            (HyDE's passage generation).
    """

    key: str
    label: str
    build: Callable[[RetrieverDeps], Retriever]
    indexes: tuple[str, ...] = (NONCONTEXTUAL_INDEX.key, CONTEXTUAL_INDEX.key)
    six: bool = False
    llm_per_query: bool = False


def config_key(strategy: Strategy, index: EvalIndex) -> str:
    """Name the config that measures one strategy on one index.

    Args:
        strategy: The table row.
        index: The index it is measured on.

    Returns:
        ``{strategy}_{index}`` — ``hybrid_rerank_contextual``, say.
    """
    return f"{strategy.key}_{index.key}"


def _semantic(deps: RetrieverDeps) -> Retriever:
    """Build the dense retriever (pgvector cosine).

    Args:
        deps: The run's stores and clients.

    Returns:
        The retriever.
    """
    return SemanticRetriever(store=deps.stores.store, embeddings=deps.embeddings)


def _bm25(deps: RetrieverDeps) -> Retriever:
    """Build the sparse retriever (Elasticsearch BM25).

    Args:
        deps: The run's stores and clients.

    Returns:
        The retriever.
    """
    return BM25Retriever(bm25=deps.stores.bm25, store=deps.stores.store)


def _hybrid(deps: RetrieverDeps) -> Retriever:
    """Build the rank-fusion retriever over both stores.

    Args:
        deps: The run's stores and clients.

    Returns:
        The retriever.
    """
    return HybridRetriever(
        store=deps.stores.store, bm25=deps.stores.bm25, embeddings=deps.embeddings
    )


def _hyde(deps: RetrieverDeps) -> Retriever:
    """Build HyDE over hybrid: the dense arm searches with an LLM-written passage.

    Args:
        deps: The run's stores and clients.

    Returns:
        The retriever.
    """
    return HydeRetriever(base=_hybrid(deps), llm=deps.llm, embeddings=deps.embeddings)


def _rerank(
    base: Callable[[RetrieverDeps], Retriever], *, include_context: bool = True
) -> Callable[[RetrieverDeps], Retriever]:
    """Stack cross-encoder re-ranking outside another row's retriever.

    Rerank always goes outside: over HyDE, the passage shapes the candidate
    pool while the cross-encoder still judges the real query.

    Args:
        base: Builds the retriever that produces the candidate pool.
        include_context: Whether the reranker reads each candidate's blurb
            alongside its content. ``False`` is the content-only row.

    Returns:
        The builder of the reranked retriever.
    """

    def build(deps: RetrieverDeps) -> Retriever:
        return RerankedRetriever(
            base=base(deps), rerank=deps.rerank, include_context=include_context
        )

    return build


_CONTEXTUAL_ONLY = (CONTEXTUAL_INDEX.key,)

STRATEGIES: tuple[Strategy, ...] = (
    Strategy("semantic", "semantic", _semantic, six=True),
    Strategy("bm25", "BM25", _bm25, indexes=_CONTEXTUAL_ONLY),
    Strategy("hybrid", "hybrid", _hybrid, six=True),
    # On the non-contextual index there are no blurbs, so the reranker
    # judges content alone; on the contextual one it judges content + blurb.
    Strategy("hybrid_rerank", "hybrid + rerank", _rerank(_hybrid), six=True),
    # The same pool judged on content alone, beside the row above. On the
    # non-contextual index it would repeat hybrid_rerank.
    Strategy(
        "hybrid_rerank_content_only",
        "hybrid + rerank, content only",
        _rerank(_hybrid, include_context=False),
        indexes=_CONTEXTUAL_ONLY,
    ),
    Strategy("hyde", "HyDE → hybrid", _hyde, indexes=_CONTEXTUAL_ONLY, llm_per_query=True),
    Strategy(
        "hyde_rerank",
        "HyDE → hybrid + rerank",
        _rerank(_hyde),
        indexes=_CONTEXTUAL_ONLY,
        llm_per_query=True,
    ),
)
"""The strategy table, in report order."""

NO_LLM_PER_QUERY: tuple[Strategy, ...] = tuple(
    strategy for strategy in STRATEGIES if not strategy.llm_per_query
)
"""The rows that call no LLM while retrieving.

The ones an eval can measure without paying a generation per question.
"""

SWEEP_STRATEGIES: tuple[Strategy, ...] = tuple(
    strategy for strategy in NO_LLM_PER_QUERY if CONTEXTUAL_INDEX.key in strategy.indexes
)
"""The rows the chunker sweep measures for every chunking strategy.

The contextual rows that call no LLM per question. Contextual only, because
the ``CONTEXTUALIZE`` dimension is orthogonal to chunking and the matrix
already measures it, so the sweep doesn't re-pay a non-contextual ingest per
chunker. No HyDE rows, because the hypothetical passage depends on the query
alone, never on chunk boundaries: measuring it again per chunker would
re-pay every generation for the same transformation.
"""
