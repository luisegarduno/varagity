"""FastAPI dependencies: providers, health probes, and the chat preflight.

Providers are deliberately thin functions so tests swap them via
``app.dependency_overrides`` — the same seam the flows expose with their
injectable ``retriever``/``llm`` parameters. The health probes back both
``GET /api/health`` (report) and the chat preflight (clean ``503`` with a
machine-readable code *before* the SSE stream opens — once the 200 headers
flush, status can't change; spec_v2 plan decision #7).

It is also where a corpus's write gate turns into HTTP (ADR-019): the one
``409 corpus_busy`` envelope every start and delete route answers with, and
the ``503 corpus_restoring`` a reader gets while a backup restore replaces
the corpus it reads — :func:`require_rag_readable` is that refusal as a
dependency, for every route that queries ``documents``/``chunks``.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Collection, Iterator
from pathlib import Path
from typing import Annotated

import httpx
import psycopg
from fastapi import Depends, HTTPException

from varagity.api.corpus_gate import CorpusBusy, CorpusGate, Operation, get_corpus_gates
from varagity.api.schemas import ServiceHealth
from varagity.chat import get_chat_engine
from varagity.chat.base import ChatEngine
from varagity.config import get_settings
from varagity.eval.evaluate import RESULTS_DIR
from varagity.models.llm import LLMClient
from varagity.models.registry import get_model
from varagity.observability import metrics
from varagity.retrieval import get_retriever
from varagity.retrieval.base import Retriever
from varagity.stores.app_settings_store import AppSettingsStore
from varagity.stores.bm25_store import ElasticsearchBM25
from varagity.stores.conversation_store import ConversationStore
from varagity.stores.vector_store import ContextualVectorDB, default_conninfo

logger = logging.getLogger(__name__)

# Local/LAN services: a probe that needs longer than this is down for
# interactive purposes.
PROBE_TIMEOUT_SECONDS = 3.0

# Services the chat pipeline cannot answer without. Prefect is deliberately
# absent: with no server reachable, flows fall back to an ephemeral
# in-process API (see varagity.pipeline) — degraded tracking, working chat.
CHAT_REQUIRED_SERVICES = ("postgres", "elasticsearch", "llamacpp", "infinity")

# What a *graph* turn needs instead: the graph engine self-stores, so
# Elasticsearch is off the path entirely — postgres stays (the turn
# persists), and both GPU services are on it (the engine's keyword
# extraction and query embedding). A graph turn that degraded to chunk RAG
# runs the chunk preflight instead, ES included: the route picks the set
# after it knows which corpus will actually answer.
GRAPH_CHAT_REQUIRED_SERVICES = ("postgres", "llamacpp", "infinity")


def get_llm() -> LLMClient:
    """Provide the chat LLM client (override seam for tests).

    Returns:
        The registry client for ``settings.CHAT_MODEL_TYPE`` (an LLM alias —
        the config validator guarantees it's never ``embedding``/``rerank``,
        so this is always an :class:`LLMClient`).
    """
    client = get_model(get_settings().CHAT_MODEL_TYPE)
    assert isinstance(client, LLMClient)  # CHAT_MODEL_TYPE is validated to the LLM aliases
    return client


def get_retriever_resolver() -> Callable[[str], Retriever]:
    """Provide the retrieval-method resolver (override seam for tests).

    Returns:
        :func:`varagity.retrieval.get_retriever`.
    """
    return get_retriever


def get_chat_engine_resolver() -> Callable[[str], ChatEngine]:
    """Provide the chat-engine resolver (override seam for tests).

    Returns:
        :func:`varagity.chat.get_chat_engine`.
    """
    return get_chat_engine


def get_conversation_store() -> Iterator[ConversationStore]:
    """Provide a per-request conversation store, closed after the response.

    Yields:
        A connected store.

    Raises:
        HTTPException: ``503 postgres_unreachable`` when the database is
            down (the structured-error shape the GUI banners on).
    """
    try:
        store = ConversationStore()
    except psycopg.OperationalError as error:
        raise _unreachable("postgres", str(error)) from error
    try:
        yield store
    finally:
        store.close()


StoreDep = Annotated[ConversationStore, Depends(get_conversation_store)]


def get_app_settings_store() -> Iterator[AppSettingsStore]:
    """Provide a per-request app-settings store, closed after the response.

    Yields:
        A connected store.

    Raises:
        HTTPException: ``503 postgres_unreachable`` when the database is
            down.
    """
    try:
        store = AppSettingsStore()
    except psycopg.OperationalError as error:
        raise _unreachable("postgres", str(error)) from error
    try:
        yield store
    finally:
        store.close()


SettingsStoreDep = Annotated[AppSettingsStore, Depends(get_app_settings_store)]


def get_vector_store() -> Iterator[ContextualVectorDB]:
    """Provide a per-request vector store, closed after the response.

    Backs the corpus routes (document list/count/delete — spec_v2 §4.2).

    Yields:
        A connected store.

    Raises:
        HTTPException: ``503 postgres_unreachable`` when the database is
            down.
    """
    try:
        store = ContextualVectorDB()
    except psycopg.OperationalError as error:
        raise _unreachable("postgres", str(error)) from error
    try:
        yield store
    finally:
        store.close()


VectorStoreDep = Annotated[ContextualVectorDB, Depends(get_vector_store)]


def get_bm25_store() -> Iterator[ElasticsearchBM25]:
    """Provide a per-request BM25 store, closed after the response.

    The Elasticsearch client performs no I/O at construction, so
    unreachability surfaces on the operation itself — routes map those
    failures to the structured ``503 es_unreachable``.

    Yields:
        A configured store.
    """
    store = ElasticsearchBM25()
    try:
        yield store
    finally:
        store.close()


def get_conversation_store_factory() -> Callable[[], ConversationStore]:
    """Provide a store *factory* for routes that connect off the event loop.

    The chat route persists from a worker thread after the stream ends —
    a per-request dependency handle would pin the connection open for the
    stream's whole lifetime instead of the write's.

    Returns:
        A zero-argument :class:`ConversationStore` constructor.
    """
    return ConversationStore


def get_results_dir() -> Path:
    """Provide the folder the evals save their runs in (override seam for tests).

    Relative to the working directory, as every eval path is:
    ``/app/data/eval/results`` in the container (a read-only bind of the
    host's folder) and the checkout's own folder for a host-mode API
    started at the repo root.

    Returns:
        :data:`varagity.eval.evaluate.RESULTS_DIR`.
    """
    return RESULTS_DIR


async def _probe_http(
    client: httpx.AsyncClient, url: str, *, headers: dict[str, str] | None = None
) -> ServiceHealth:
    """Probe one HTTP dependency.

    Args:
        client: The shared async client (carries the timeout).
        url: Probe URL — a cheap authenticated-or-open GET.
        headers: Optional auth headers.

    Returns:
        The probe outcome.
    """
    try:
        response = await client.get(url, headers=headers)
        response.raise_for_status()
    except httpx.HTTPError as error:
        return ServiceHealth(ok=False, detail=f"{type(error).__name__}: {error}")
    return ServiceHealth(ok=True)


def _probe_postgres() -> ServiceHealth:
    """Probe PostgreSQL with a short-timeout connect + ``SELECT 1``.

    Returns:
        The probe outcome.
    """
    try:
        with psycopg.connect(
            default_conninfo(), connect_timeout=int(PROBE_TIMEOUT_SECONDS)
        ) as conn:
            conn.execute("SELECT 1")
    except psycopg.Error as error:
        return ServiceHealth(ok=False, detail=f"{type(error).__name__}: {error}")
    return ServiceHealth(ok=True)


async def check_services(names: tuple[str, ...]) -> dict[str, ServiceHealth]:
    """Probe the named backing services concurrently.

    Args:
        names: Service names among ``llamacpp``, ``infinity``, ``postgres``,
            ``elasticsearch``, ``prefect``.

    Returns:
        Probe outcome per requested name.

    Raises:
        KeyError: If a name is not a known service.
    """
    settings = get_settings()
    # /v1/models is the OpenAI surface's cheapest GET; llama.cpp's and
    # infinity's root /health endpoints sit outside the configured /v1
    # base URLs, so probing through them avoids URL surgery.
    urls: dict[str, tuple[str, dict[str, str] | None]] = {
        "llamacpp": (f"{settings.BASE_MODEL_API_URL.rstrip('/')}/models", None),
        "infinity": (
            f"{settings.EMBEDDING_API_URL.rstrip('/')}/models",
            {"Authorization": f"Bearer {settings.EMBEDDING_API_KEY}"},
        ),
        "elasticsearch": (f"{settings.ELASTICSEARCH_URL.rstrip('/')}/_cluster/health", None),
        "prefect": (f"{settings.PREFECT_API_URL.rstrip('/')}/health", None),
    }

    async def run_one(name: str, client: httpx.AsyncClient) -> ServiceHealth:
        if name == "postgres":
            return await asyncio.to_thread(_probe_postgres)
        url, headers = urls[name]
        return await _probe_http(client, url, headers=headers)

    async with httpx.AsyncClient(timeout=PROBE_TIMEOUT_SECONDS) as client:
        results = await asyncio.gather(*(run_one(name, client) for name in names))
    statuses = dict(zip(names, results, strict=True))
    # Every probe refreshes the reachability gauge (spec_v2 §6.2); in
    # compose the api container's own healthcheck calls /api/health every
    # 15 s, so the gauge stays current without a dedicated poller.
    for name, health in statuses.items():
        metrics.set_dependency_up(name, health.ok)
    return statuses


def _unreachable(service: str, detail: str) -> HTTPException:
    """Build the structured 503 for one down service.

    Args:
        service: The service name (becomes the ``<service>_unreachable``
            code, e.g. ``es_unreachable`` — spec_v2 §4.3's example).
        detail: Probe failure detail.

    Returns:
        The exception carrying the ``{code, message}`` detail dict.
    """
    code_name = "es" if service == "elasticsearch" else service
    return HTTPException(
        status_code=503,
        detail={
            "code": f"{code_name}_unreachable",
            "message": f"{service} unreachable — is the stack up? ({detail})",
        },
    )


async def require_chat_services() -> None:
    """Chat preflight: 503 with a machine-readable code if a dependency is down.

    Runs before ``POST /api/chat`` opens its stream, so an outage surfaces
    as a clean structured error instead of a half-stream.

    Raises:
        HTTPException: ``503`` naming the first unreachable service.
    """
    statuses = await check_services(CHAT_REQUIRED_SERVICES)
    for name in CHAT_REQUIRED_SERVICES:
        status = statuses[name]
        if not status.ok:
            raise _unreachable(name, status.detail or "no detail")


def get_services_preflight() -> Callable[[], Awaitable[None]]:
    """Provide the chat reachability preflight (override seam for tests).

    Returns:
        :func:`require_chat_services`.
    """
    return require_chat_services


async def require_graph_chat_services() -> None:
    """Graph-chat preflight: 503 if a service the graph turn needs is down.

    Raises:
        HTTPException: ``503`` naming the first unreachable service among
            :data:`GRAPH_CHAT_REQUIRED_SERVICES`.
    """
    statuses = await check_services(GRAPH_CHAT_REQUIRED_SERVICES)
    for name in GRAPH_CHAT_REQUIRED_SERVICES:
        status = statuses[name]
        if not status.ok:
            raise _unreachable(name, status.detail or "no detail")


def get_graph_chat_preflight() -> Callable[[], Awaitable[None]]:
    """Provide the graph-chat reachability preflight (override seam for tests).

    Returns:
        :func:`require_graph_chat_services`.
    """
    return require_graph_chat_services


async def require_ingest_services() -> None:
    """Ingest preflight: 503 with a machine-readable code if a dependency is down.

    Ingestion needs both stores and the embedder; the chat LLM joins only
    when ``CONTEXTUALIZE`` is on (the identity path never calls it). Runs
    before ``POST /api/ingest`` spawns the background run, so an outage is
    a clean structured error instead of an instantly failed run.

    Raises:
        HTTPException: ``503`` naming the first unreachable service.
    """
    required: tuple[str, ...] = ("postgres", "elasticsearch", "infinity")
    if get_settings().CONTEXTUALIZE:
        required += ("llamacpp",)
    statuses = await check_services(required)
    for name in required:
        status = statuses[name]
        if not status.ok:
            raise _unreachable(name, status.detail or "no detail")


def get_ingest_preflight() -> Callable[[], Awaitable[None]]:
    """Provide the ingest reachability preflight (override seam for tests).

    Returns:
        :func:`require_ingest_services`.
    """
    return require_ingest_services


async def require_graph_build_services() -> None:
    """Graph-build preflight: 503 with a machine-readable code if a model service is down.

    A graph build talks to the two GPU services and nothing else — the
    engine self-stores in its working directory, so neither postgres nor
    Elasticsearch is required (only the stale flag touches postgres, and
    that failure is logged rather than raised). Runs before ``POST
    /api/graph/build`` spawns a run that would otherwise fail hours in.

    Raises:
        HTTPException: ``503`` naming the first unreachable service.
    """
    required: tuple[str, ...] = ("llamacpp", "infinity")
    statuses = await check_services(required)
    for name in required:
        status = statuses[name]
        if not status.ok:
            raise _unreachable(name, status.detail or "no detail")


def get_graph_build_preflight() -> Callable[[], Awaitable[None]]:
    """Provide the graph-build reachability preflight (override seam for tests).

    Returns:
        :func:`require_graph_build_services`.
    """
    return require_graph_build_services


# What each backup operation touches (ADR-019). None of them calls a model
# service — that is the point of a backup — so the set is just the stores
# the operation reads or writes: a RAG export reads the rows (and the
# corpus-stale flag beside them) from postgres, and nothing else; a RAG
# restore replaces the rows in postgres and rebuilds the BM25 index in
# Elasticsearch from them. A graph export copies files the API itself owns
# (the graph self-stores) and opens no engine session — postgres only, for
# the graph-stale flag the bundle records; a graph restore swaps those files
# and opens the engine on them (loading local files, no model call) —
# postgres only again, for the flag it writes.
BACKUP_REQUIRED_SERVICES: dict[tuple[str, str], tuple[str, ...]] = {
    ("rag", "export"): ("postgres",),
    ("rag", "restore"): ("postgres", "elasticsearch"),
    ("graph", "export"): ("postgres",),
    ("graph", "restore"): ("postgres",),
}


async def require_backup_services(corpus: str, operation: str) -> None:
    """Backup preflight: 503 if a store the operation needs is down.

    Runs before ``POST /api/backups/{corpus}/…`` spawns the run, so an
    outage is a clean structured error instead of an instantly failed run.

    Args:
        corpus: The corpus being backed up (``rag`` | ``graph``).
        operation: The backup operation (``export`` | ``restore``).

    Raises:
        HTTPException: ``503`` naming the first unreachable service.
        KeyError: If the ``(corpus, operation)`` pair has no requirements on
            record (a route/contract mismatch — never a user error).
    """
    required = BACKUP_REQUIRED_SERVICES[(corpus, operation)]
    statuses = await check_services(required)
    for name in required:
        status = statuses[name]
        if not status.ok:
            raise _unreachable(name, status.detail or "no detail")


def get_backup_preflight() -> Callable[[str, str], Awaitable[None]]:
    """Provide the backup reachability preflight (override seam for tests).

    Returns:
        :func:`require_backup_services`, called with ``(corpus, operation)``.
    """
    return require_backup_services


# How a refusal names each corpus to the person asking.
_CORPUS_NOUNS = {"rag": "document corpus", "graph": "message graph"}


def corpus_busy_error(error: CorpusBusy) -> HTTPException:
    """Build the structured ``409 corpus_busy`` for a corpus another operation holds.

    The one envelope every route uses — an ingest or build start, a backup
    start, a document or graph-source delete — so the code and the message
    (which names the holder) never drift between them.

    Args:
        error: The gate's refusal.

    Returns:
        The ``409 corpus_busy`` to raise.
    """
    return HTTPException(status_code=409, detail={"code": "corpus_busy", "message": str(error)})


def refuse_corpus_busy(gate: CorpusGate, operations: Collection[Operation]) -> None:
    """Answer ``409 corpus_busy`` while one of ``operations`` holds the corpus.

    For routes that write outside any run (the deletes) and so conflict
    with only some of the gate's holders; checked before any store is
    touched, without claiming the corpus.

    Args:
        gate: The corpus's write gate.
        operations: The holders that refuse the request.

    Raises:
        HTTPException: ``409 corpus_busy``, naming the holder.
    """
    try:
        gate.ensure_not_held_by(operations)
    except CorpusBusy as error:
        raise corpus_busy_error(error) from error


def refuse_corpus_restoring(gate: CorpusGate) -> None:
    """Answer ``503 corpus_restoring`` while a backup restore holds the corpus.

    A wait, not a fault: until the restore commits (RAG) or swaps the graph
    in, the corpus is empty, half-loaded, or about to be replaced — and a
    RAG restore's ``TRUNCATE`` holds both tables, so a query would hang for
    the whole load instead of answering.

    Args:
        gate: The write gate of the corpus the request would read.

    Raises:
        HTTPException: ``503 corpus_restoring``, naming the corpus.
    """
    if gate.holder == "restore":
        noun = _CORPUS_NOUNS.get(gate.corpus, gate.corpus)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "corpus_restoring",
                "message": (
                    f"the {noun} is being restored from a backup — "
                    "ask again when the restore finishes"
                ),
            },
        )


GatesDep = Annotated[dict[str, CorpusGate], Depends(get_corpus_gates)]


def require_rag_readable(gates: GatesDep) -> None:
    """Dependency: refuse a ``documents``/``chunks`` read while a RAG restore runs.

    Attached to every route that queries those tables (the document list,
    the page previews), so none of them parks a worker thread on the
    restore's table lock for the length of the load.

    Args:
        gates: The process's per-corpus write gates.

    Raises:
        HTTPException: ``503 corpus_restoring`` while a restore holds the
            document corpus.
    """
    refuse_corpus_restoring(gates["rag"])
