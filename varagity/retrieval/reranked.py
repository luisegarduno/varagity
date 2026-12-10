r"""Cross-encoder re-ranking over a base retriever (the ≈67% tier).

Re-ranking *composes* an existing retrieval method rather than replacing
fusion: over-fetch a wide candidate pool (``RERANK_CANDIDATES``) from the
configured ``RERANK_BASE_METHOD``, cross-encode every candidate against the
query, and keep the ``RERANK_TOP_N`` most relevant — the Anthropic
cookbook's 150→20 over-fetch, scaled to this corpus. Each candidate is
judged as its original ``content`` **plus** its situating blurb
(``rerank_document``, the cookbook's ``"{content}\n\nContext: {blurb}"``
format): the blurb carries document-level facts (file, section, what the
chunk belongs to) that a query may name and the bare chunk lacks — the same
reason it is in the embedded and BM25-indexed text.

Every document is held to ``RERANK_MAX_DOC_TOKENS`` of the reranker's own
tokens, the blurb trimmed before the chunk, and the question to
``RERANK_MAX_QUERY_TOKENS``. With the defaults, 768 + 256 + the pair's 4
special tokens is the 1,028 that infinity proves at startup, so no pair is
longer. A longer pair can exhaust the reranker's GPU memory, after which it
stops answering (``varagity.models.rerank``). While the reranker's
tokenizer can't be loaded, both caps count characters instead, which
approximates that bound without guaranteeing it: the cut is usually deeper
than it needs to be, but text full of characters the tokenizer's
normalizer expands has more tokens than characters.

Only the cross-encoder sees the question cut, and the cut keeps its head.
The base retriever (HyDE included) gets the whole question, so when a
question follows a long paste (a traceback, a log), the cross-encoder may
not see the question's end, though retrieval used all of it.

``RERANK_ENABLED`` is a kill switch orthogonal to method selection: when
``false`` the retriever degrades to its base method's ranking (logged), so
a GUI toggle and the eval baseline both work without renaming the method.
"""

import logging
import time

from varagity.config import get_settings
from varagity.debug.show import check_verbose, v_retrieve
from varagity.models.registry import get_model
from varagity.models.rerank import RerankClient, RerankResult, truncate_rerank_tokens
from varagity.observability import metrics
from varagity.retrieval.base import Retriever, get_retriever, register
from varagity.stores.records import RetrievalTrace, RetrievedChunk

logger = logging.getLogger(__name__)

# What separates a chunk from its blurb in a rerank document (the cookbook's format).
_CONTEXT_LABEL = "\n\nContext: "


def rerank_document(chunk: RetrievedChunk, *, include_context: bool = True, max_tokens: int) -> str:
    """Build the text the cross-encoder judges for one candidate: content, then its blurb.

    The text is held to ``max_tokens`` of the reranker's own tokens
    (``varagity.models.rerank.truncate_rerank_tokens``), or to that
    many characters, an approximation, while its tokenizer can't be
    loaded. Content leads, so the blurb is trimmed first and the chunk is
    cut only when the chunk alone is over the cap. A blurb with no room
    left is dropped whole, label included, and so is an empty or blank one.

    Args:
        include_context: ``False`` scores the bare ``content``, the eval's
            plain-rerank baseline.

    Raises:
        ValueError: If ``max_tokens`` is negative.
    """
    content = truncate_rerank_tokens(chunk.content, max_tokens)  # the chunk is cut last
    if not (include_context and chunk.context) or content != chunk.content:
        return content  # no blurb wanted, or the chunk alone is over the cap
    document = truncate_rerank_tokens(f"{content}{_CONTEXT_LABEL}{chunk.context}", max_tokens)
    blurb = document[len(content) + len(_CONTEXT_LABEL) :]
    return document if blurb.strip() else content  # never a dangling "Context:" label


def apply_rerank(
    candidates: list[RetrievedChunk],
    scored: list[RerankResult],
) -> list[RetrievedChunk]:
    """Reorder candidates by cross-encoder relevance, filling the rerank trace.

    Each result's ``index`` points into ``candidates`` (which arrive
    best-first from the base retriever, so ``index + 1`` is the pre-rerank
    rank). The surviving chunk's ``score`` becomes the cross-encoder
    relevance — the "final score" the evidence panel shows — while the
    base retriever's fused score/ranks stay intact on the trace. A
    candidate without a base trace (an injected test fake) gets one built
    from its pre-rerank score and rank.
    """
    ordered = sorted(scored, key=lambda result: result.relevance_score, reverse=True)
    reranked: list[RetrievedChunk] = []
    for final_rank, result in enumerate(ordered, start=1):
        candidate = candidates[result.index]
        pre_rank = result.index + 1
        trace = candidate.trace
        if trace is None:
            trace = RetrievalTrace(
                fused_score=candidate.score, fused_rank=pre_rank, final_rank=pre_rank
            )
        trace = trace.model_copy(
            update={
                "rerank_score": result.relevance_score,
                "rerank_delta": pre_rank - final_rank,
                "final_rank": final_rank,
            }
        )
        reranked.append(
            candidate.model_copy(update={"score": result.relevance_score, "trace": trace})
        )
    return reranked


@register("reranked")
class RerankedRetriever:
    """Base retriever → cross-encoder rerank → top-N."""

    def __init__(
        self,
        *,
        base: Retriever | None = None,
        rerank: RerankClient | None = None,
        include_context: bool = True,
    ) -> None:
        """Create the retriever; omitted dependencies resolve from settings per call.

        Args:
            include_context: Cross-encode each candidate's blurb alongside
                its content (``rerank_document``). ``False`` exists for
                the eval's plain-content baseline.
        """
        self._base = base
        self._rerank = rerank
        self._include_context = include_context

    def _base_retriever(self) -> Retriever:
        """Resolve the composed base retriever: the injected one, or ``RERANK_BASE_METHOD``'s."""
        if self._base is not None:
            return self._base
        return get_retriever(get_settings().RERANK_BASE_METHOD)

    def encode_query(self, query: str, verbose: int | None = None) -> list[float] | None:
        """Encode a query exactly as the base retriever would.

        Raises:
            openai.APIError: If query embedding still fails after retries.
        """
        return self._base_retriever().encode_query(query, verbose)

    def retrieve(
        self,
        query: str,
        k: int,
        verbose: int | None = None,
        *,
        query_vector: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve a wide candidate pool, cross-encode it, keep the top-N.

        The pool is ``max(RERANK_CANDIDATES, k)`` from the base retriever;
        the cut is ``min(k, RERANK_TOP_N)`` (re-ranking narrows — it never
        returns more than the caller asked for). With ``RERANK_ENABLED``
        off, the base ranking passes through the same cut, logged as a
        degradation.

        The cross-encoder judges each candidate's ``rerank_document``,
        held to ``RERANK_MAX_DOC_TOKENS``, against the query unformatted,
        cut to its head of ``RERANK_MAX_QUERY_TOKENS`` (logged at INFO
        when it is cut). The base retriever always gets the whole query.

        Raises:
            ValueError: If the rerank request is permanently rejected (e.g.
                ``RERANK_MODEL`` is not a served cross-encoder).
            RuntimeError: If the reranker does not answer within its
                timeout (one attempt; see
                ``varagity.models.rerank.RerankClient.rerank``).
            httpx.HTTPError: If the rerank request still fails after
                retries.
        """
        settings = get_settings()
        verbose = check_verbose(settings.DEFAULT_VERBOSE if verbose is None else verbose)
        top_n = min(k, settings.RERANK_TOP_N)
        pool = max(settings.RERANK_CANDIDATES, k)
        candidates = self._base_retriever().retrieve(
            query, k=pool, verbose=0, query_vector=query_vector
        )
        if not settings.RERANK_ENABLED:
            logger.info(
                "RERANK_ENABLED=false — degrading to the %r base method's ranking",
                settings.RERANK_BASE_METHOD,
            )
            chunks = candidates[:top_n]
        else:
            client = self._rerank if self._rerank is not None else get_model("rerank")
            rerank_started = time.perf_counter()
            # The cross-encoder's copy only: the base retriever had the whole query.
            rerank_query = truncate_rerank_tokens(query, settings.RERANK_MAX_QUERY_TOKENS)
            if rerank_query != query:
                logger.info(
                    "the question is over RERANK_MAX_QUERY_TOKENS (%d), so the cross-encoder "
                    "judges its first %d of %d characters; retrieval used all of it",
                    settings.RERANK_MAX_QUERY_TOKENS,
                    len(rerank_query),
                    len(query),
                )
            documents = [
                rerank_document(
                    chunk,
                    include_context=self._include_context,
                    max_tokens=settings.RERANK_MAX_DOC_TOKENS,
                )
                for chunk in candidates
            ]
            scored = client.rerank(rerank_query, documents, verbose=0)
            chunks = apply_rerank(candidates, scored)[:top_n]
            # The rerank sub-stage's own latency, to show whether it earns
            # it; the flow's `retrieve` observation includes it.
            metrics.observe_query_stage("rerank", "reranked", time.perf_counter() - rerank_started)
        v_retrieve(chunks, verbose)
        return chunks
