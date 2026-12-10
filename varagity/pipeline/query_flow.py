"""Prefect query flows: condense → embed → retrieve → generate as tracked task runs.

The condense stage runs the configured chat engine over the turn and its
history to decide the *search query*; retrieval sees
``prepared.search_query`` while the answer prompt always gets
``prepared.original_query`` — the user's words are never rewritten for
generation. The stage runs whatever the engine: under ``simple`` it is a
pass-through with no LLM call, so a tracked run is its only cost and the
engine registry stays a seam rather than a special case. Query embedding,
which the retrievers do internally on the plain path
(``varagity.generation.answer.answer_query``), is its own tracked stage
here through ``Retriever.encode_query``, which also fills the state's
``query_vector`` (``None`` for ``bm25``: nothing to encode).

``query_stream_flow`` swaps generation for a tracked task that hands deltas
to a callback while it runs, so the task boundary and its run log survive
while tokens flow out to the API's SSE stream.

Unlike the ingestion flow's model/store tasks, these tasks carry no
Prefect-level retries: the query path is interactive, the clients already
retry transient HTTP failures internally, and stacking task retries on top
would multiply the wait before a hard failure surfaces at the prompt.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from prefect.logging import get_run_logger

from varagity.chat import get_chat_engine
from varagity.chat.base import ChatEngine, PreparedQuery, Turn
from varagity.config import get_settings
from varagity.debug.show import check_verbose
from varagity.generation.answer import (
    QueryState,
    StreamedAnswer,
    format_context,
    generate_answer,
    generate_answer_stream,
)
from varagity.models.llm import GenerationTimings, LLMClient
from varagity.models.stream import Kind
from varagity.observability import metrics
from varagity.retrieval import get_retriever
from varagity.retrieval.base import RETRIEVER_REGISTRY, Retriever
from varagity.stores.records import RetrievedChunk


def _method_label(retriever: Retriever) -> str:
    """Name a retriever for metric labels, ``"custom"`` when the registry doesn't know it.

    Metric labels must stay low-cardinality, so an injected test or eval
    double never puts its class name on one.
    """
    for name, registered in RETRIEVER_REGISTRY.items():
        if type(retriever) is type(registered):
            return name
    return "custom"


@task(name="condense_query", cache_policy=NO_CACHE)
def condense_query_task(
    engine: ChatEngine,
    query: str,
    *,
    history: Sequence[Turn],
    llm: LLMClient | None,
    verbose: int,
) -> PreparedQuery:
    """Run the chat engine's ``prepare`` as a tracked task."""
    prepared = engine.prepare(query, history=history, llm=llm, verbose=verbose)
    logger = get_run_logger()
    if prepared.condensed:
        logger.info("condensed the search query → %r", prepared.search_query)
    else:
        logger.info("search query is the user's words, verbatim")
    return prepared


@task(name="embed_query", cache_policy=NO_CACHE)
def embed_query_task(retriever: Retriever, query: str, *, verbose: int) -> list[float] | None:
    """Run the retriever's ``encode_query`` as a tracked task."""
    vector = retriever.encode_query(query, verbose=verbose)
    logger = get_run_logger()
    if vector is None:
        logger.info("retrieval method encodes no query vector")
    else:
        logger.info("embedded query → %d-dim vector", len(vector))
    return vector


@task(name="retrieve", cache_policy=NO_CACHE)
def retrieve_task(
    retriever: Retriever,
    query: str,
    *,
    k: int,
    query_vector: list[float] | None,
    verbose: int,
) -> list[RetrievedChunk]:
    """Run the retriever's ``retrieve`` as a tracked task, reusing the embed stage's vector."""
    chunks = retriever.retrieve(query, k=k, verbose=verbose, query_vector=query_vector)
    logger = get_run_logger()
    if chunks:
        logger.info(
            "retrieved %d chunk(s); best: %s (score %.4f)",
            len(chunks),
            chunks[0].metadata.get("file_name", "<unknown>"),
            chunks[0].score,
        )
    else:
        logger.warning("retrieved no chunks — is the corpus ingested?")
    return chunks


@task(name="generate_answer", cache_policy=NO_CACHE)
def generate_answer_task(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    llm: LLMClient | None,
    formatted_context: str,
    verbose: int,
) -> str:
    """Run ``answer.generate_answer`` as a tracked task."""
    answer = generate_answer(
        query, chunks, llm=llm, formatted_context=formatted_context, verbose=verbose
    )
    get_run_logger().info("generated %d-char answer from %d chunk(s)", len(answer), len(chunks))
    return answer


@task(name="generate_answer_stream", cache_policy=NO_CACHE)
def generate_answer_stream_task(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    llm: LLMClient | None,
    formatted_context: str,
    on_delta: Callable[[Kind, str], None],
    should_abort: Callable[[], bool] | None,
    on_stats: Callable[[GenerationTimings], None] | None,
    verbose: int,
) -> StreamedAnswer:
    """Run ``answer.generate_answer_stream`` as a tracked task.

    A client abort is a deliberate stop, not a failure: the task completes
    with ``aborted=True``.
    """
    result = generate_answer_stream(
        query,
        chunks,
        on_delta=on_delta,
        llm=llm,
        formatted_context=formatted_context,
        should_abort=should_abort,
        on_stats=on_stats,
        verbose=verbose,
    )
    logger = get_run_logger()
    if result["aborted"]:
        logger.info("generation aborted by the client after %d chars", len(result["answer"]))
    else:
        logger.info(
            "streamed %d-char answer (%d-char reasoning) from %d chunk(s)",
            len(result["answer"]),
            len(result["reasoning"]),
            len(chunks),
        )
    return result


class StreamedQueryState(QueryState):
    """``QueryState`` extended with streaming outcomes.

    Attributes:
        usage: Server-reported token counts, or ``None`` when unreported.
        tokens_per_second: Final decode throughput reported by llama.cpp,
            or ``None`` when the model server reports no ``timings``.
    """

    reasoning: str
    aborted: bool
    usage: dict[str, int] | None
    tokens_per_second: float | None


@dataclass(frozen=True)
class _PreparedRetrieval:
    """The pre-generation outcome both query flows build on."""

    method: str
    prepared: PreparedQuery
    query_vector: list[float] | None
    chunks: list[RetrievedChunk]
    formatted_context: str
    verbose: int


def _prepare_retrieval(
    query: str,
    *,
    history: Sequence[Turn],
    engine: ChatEngine | None,
    retriever: Retriever | None,
    llm: LLMClient | None,
    k: int | None,
    verbose: int | None,
    on_retrieved: Callable[[list[RetrievedChunk]], None] | None,
) -> _PreparedRetrieval:
    """Resolve the query context and run condense → embed → retrieve.

    Resolution runs *before* the error-counting boundary, so a bad
    ``verbose`` or an unregistered method/engine raises without recording a
    query error. A failure in the tracked stages *is* counted here; each
    caller wraps its own generation stage in the same
    ``count_query(method, "error")`` boundary, so the whole pipeline stays
    covered.
    """
    settings = get_settings()
    verbose = check_verbose(settings.DEFAULT_VERBOSE if verbose is None else verbose)
    active_retriever = (
        retriever if retriever is not None else get_retriever(settings.RETRIEVAL_METHOD)
    )
    active_engine = engine if engine is not None else get_chat_engine(settings.CHAT_ENGINE)
    top_k = settings.TOP_K if k is None else k

    method = _method_label(active_retriever)
    try:
        stage_started = time.perf_counter()
        prepared = condense_query_task(
            active_engine, query, history=history, llm=llm, verbose=verbose
        )
        metrics.observe_query_stage("condense", method, time.perf_counter() - stage_started)
        stage_started = time.perf_counter()
        query_vector = embed_query_task(active_retriever, prepared.search_query, verbose=verbose)
        metrics.observe_query_stage("embed", method, time.perf_counter() - stage_started)
        stage_started = time.perf_counter()
        chunks = retrieve_task(
            active_retriever,
            prepared.search_query,
            k=top_k,
            query_vector=query_vector,
            verbose=verbose,
        )
        metrics.observe_query_stage("retrieve", method, time.perf_counter() - stage_started)
        metrics.observe_retrieval(method, chunks)
        if on_retrieved is not None:
            on_retrieved(chunks)
        formatted_context = format_context(chunks)
    except Exception:
        metrics.count_query(method, "error")
        raise
    return _PreparedRetrieval(
        method=method,
        prepared=prepared,
        query_vector=query_vector,
        chunks=chunks,
        formatted_context=formatted_context,
        verbose=verbose,
    )


@flow(name="query-stream", validate_parameters=False)
def query_stream_flow(
    query: str,
    *,
    history: Sequence[Turn] = (),
    engine: ChatEngine | None = None,
    retriever: Retriever | None = None,
    llm: LLMClient | None = None,
    k: int | None = None,
    verbose: int | None = None,
    on_retrieved: Callable[[list[RetrievedChunk]], None] | None = None,
    on_delta: Callable[[Kind, str], None],
    should_abort: Callable[[], bool] | None = None,
    on_stats: Callable[[GenerationTimings], None] | None = None,
) -> StreamedQueryState:
    """Answer one question with tracked stages, streaming generation deltas.

    ``query_flow``'s streaming twin, backing ``POST /api/chat``:
    ``on_retrieved`` fires before generation (the SSE ``retrieval`` event,
    evidence before prose), then the streaming generate task hands each
    classified delta to ``on_delta`` while it runs.

    Args:
        on_delta: Called with each ``(kind, text)`` fragment in stream
            order, ``kind`` being ``"reasoning"`` or ``"answer"``.
        should_abort: Polled between deltas; returning ``True`` stops
            generation early and marks the state ``aborted``.
        on_stats: Called with llama.cpp's cumulative decode counters once
            per streamed chunk, so throttle before rendering; never fires on
            a server that reports no ``timings``.

    Raises:
        KeyError: If ``settings.RETRIEVAL_METHOD`` names an unregistered
            retrieval method, or ``settings.CHAT_ENGINE`` an unregistered
            chat engine.
    """
    prep = _prepare_retrieval(
        query,
        history=history,
        engine=engine,
        retriever=retriever,
        llm=llm,
        k=k,
        verbose=verbose,
        on_retrieved=on_retrieved,
    )
    try:
        stage_started = time.perf_counter()
        result = generate_answer_stream_task(
            prep.prepared.original_query,  # always the user's words, never the search query
            prep.chunks,
            llm=llm,
            formatted_context=prep.formatted_context,
            on_delta=on_delta,
            should_abort=should_abort,
            on_stats=on_stats,
            verbose=prep.verbose,
        )
        metrics.observe_query_stage("generate", prep.method, time.perf_counter() - stage_started)
    except Exception:
        metrics.count_query(prep.method, "error")
        raise
    metrics.count_query(prep.method, "aborted" if result["aborted"] else "ok")
    usage = result["usage"] or {}
    metrics.count_llm_tokens(usage.get("prompt_tokens"), usage.get("completion_tokens"))
    return StreamedQueryState(
        query=query,
        prepared=prep.prepared,
        query_vector=prep.query_vector,
        retrieved=prep.chunks,
        formatted_context=prep.formatted_context,
        answer=result["answer"],
        reasoning=result["reasoning"],
        aborted=result["aborted"],
        usage=result["usage"],
        tokens_per_second=result["tokens_per_second"],
    )


@flow(name="query", validate_parameters=False)
def query_flow(
    query: str,
    *,
    history: Sequence[Turn] = (),
    engine: ChatEngine | None = None,
    retriever: Retriever | None = None,
    llm: LLMClient | None = None,
    k: int | None = None,
    verbose: int | None = None,
    on_retrieved: Callable[[list[RetrievedChunk]], None] | None = None,
) -> QueryState:
    """Answer one question with every stage tracked as a Prefect task run.

    The tracked twin of ``varagity.generation.answer.answer_query``, with
    the same state dict; here query embedding and the chat engine's
    preparation each run as their own stage.

    Args:
        on_retrieved: Called with the retrieved chunks before generation,
            so the CLI prints its matches table ahead of the answer.

    Raises:
        KeyError: If ``settings.RETRIEVAL_METHOD`` names an unregistered
            retrieval method, or ``settings.CHAT_ENGINE`` an unregistered
            chat engine.
    """
    prep = _prepare_retrieval(
        query,
        history=history,
        engine=engine,
        retriever=retriever,
        llm=llm,
        k=k,
        verbose=verbose,
        on_retrieved=on_retrieved,
    )
    try:
        stage_started = time.perf_counter()
        answer = generate_answer_task(
            prep.prepared.original_query,  # always the user's words, never the search query
            prep.chunks,
            llm=llm,
            formatted_context=prep.formatted_context,
            verbose=prep.verbose,
        )
        metrics.observe_query_stage("generate", prep.method, time.perf_counter() - stage_started)
    except Exception:
        metrics.count_query(prep.method, "error")
        raise
    metrics.count_query(prep.method, "ok")
    return QueryState(
        query=query,
        prepared=prep.prepared,
        query_vector=prep.query_vector,
        retrieved=prep.chunks,
        formatted_context=prep.formatted_context,
        answer=answer,
    )
