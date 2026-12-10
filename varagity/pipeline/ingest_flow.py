"""Prefect ingestion flow: the loader's stages as tracked task runs.

The flow delegates to ``varagity.ingest.loader.ingest_corpus``, the single
orchestration loop, passing an ``IngestStages`` bundle of ``@task``-wrapped
stage functions, so every stage of every file becomes a task run at the
Prefect UI (``:4200``) with state, duration and logs.

Model/store tasks (contextualize, embed, store) carry ``retries=2`` with
exponential backoff. This is a second retry layer on purpose: the
``transient_retry`` inside the clients covers transient HTTP failures
within one call, while task retries re-run the whole stage after the client
has given up — e.g. an Elasticsearch restart mid-ingest (both store writes
are idempotent, so a re-run is safe). Discovery/parse/chunk are local and
deterministic; retrying them cannot help, so they carry none.

Every task in this package disables result caching (``NO_CACHE``): the
stages are side-effecting calls against live services, and their inputs
include unhashable handles (store/client objects, the ``rich`` progress
display) that make Prefect's default input-hash cache policy log an error
per run — a cache hit could never be correct here anyway.
"""

import time
from collections.abc import Callable
from pathlib import Path

from langchain_core.documents import Document
from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from prefect.logging import get_run_logger
from prefect.tasks import exponential_backoff
from rich.progress import Progress

from varagity.ingest import loader
from varagity.ingest.discovery import Buckets
from varagity.ingest.loader import IngestStages, IngestSummary, ingest_corpus
from varagity.ingest.parsers import Parser, RawDocument
from varagity.models import EmbeddingsClient, LLMClient
from varagity.observability import metrics
from varagity.stores import ChunkRecord, ContextualVectorDB, ElasticsearchBM25


@task(name="discover_documents", cache_policy=NO_CACHE)
def discover_documents_task(docs_path: str, verbose: int | None = None) -> Buckets:
    """Run ``loader.discover_documents`` as a tracked task."""
    buckets = loader.discover_documents(docs_path, verbose=verbose)
    get_run_logger().info(
        "discovered %d file(s) under %s (%s)",
        buckets.total,
        docs_path,
        ", ".join(f"{len(paths)} {name}" for name, paths in buckets.by_bucket()),
    )
    return buckets


@task(name="parse_document", cache_policy=NO_CACHE)
def parse_document_task(parser: Parser, path: Path, *, verbose: int) -> RawDocument:
    """Run ``loader.parse_document`` as a tracked task."""
    raw = loader.parse_document(parser, path, verbose=verbose)
    get_run_logger().info(
        "parsed %s → %d chars (extraction=%s)",
        path.name,
        len(raw.text),
        raw.source_meta.get("extraction", "text"),
    )
    return raw


@task(name="chunk_document", cache_policy=NO_CACHE)
def chunk_document_task(raw: RawDocument, *, verbose: int) -> list[Document]:
    """Run ``loader.chunk_document`` as a tracked task."""
    chunks = loader.chunk_document(raw, verbose=verbose)
    get_run_logger().info(
        "chunked %s into %d chunk(s)", raw.source_meta.get("file_name"), len(chunks)
    )
    return chunks


@task(
    name="contextualize_chunks",
    retries=2,
    retry_delay_seconds=exponential_backoff(backoff_factor=2),
    cache_policy=NO_CACHE,
)
def contextualize_chunks_task(
    *,
    document_text: str,
    chunk_texts: list[str],
    llm: LLMClient | None,
    file_name: str,
    progress: Progress,
    verbose: int,
) -> list[str | None]:
    """Run ``loader.contextualize_chunks`` as a tracked task."""
    started = time.perf_counter()
    contexts = loader.contextualize_chunks(
        document_text=document_text,
        chunk_texts=chunk_texts,
        llm=llm,
        file_name=file_name,
        progress=progress,
        verbose=verbose,
    )
    logger = get_run_logger()
    if llm is None:
        logger.info("CONTEXTUALIZE off — identity path for %s", file_name)
    else:
        # The identity path is not contextualization — only real blurb
        # generation feeds the contextualize-latency histogram.
        metrics.observe_contextualize(time.perf_counter() - started)
        logger.info("contextualized %d chunk(s) of %s", len(contexts), file_name)
    return contexts


@task(
    name="embed_chunks",
    retries=2,
    retry_delay_seconds=exponential_backoff(backoff_factor=2),
    cache_policy=NO_CACHE,
)
def embed_chunks_task(
    texts: list[str], *, embeddings: EmbeddingsClient, verbose: int
) -> list[list[float]]:
    """Run ``loader.embed_chunks`` as a tracked task."""
    vectors = loader.embed_chunks(texts, embeddings=embeddings, verbose=verbose)
    get_run_logger().info("embedded %d passage(s)", len(vectors))
    return vectors


@task(
    name="store_chunks",
    retries=2,
    retry_delay_seconds=exponential_backoff(backoff_factor=2),
    cache_policy=NO_CACHE,
)
def store_chunks_task(
    records: list[ChunkRecord],
    vectors: list[list[float]],
    *,
    store: ContextualVectorDB,
    bm25: ElasticsearchBM25,
) -> None:
    """Run ``loader.store_chunks`` as a tracked task, so a retry re-runs both writes."""
    loader.store_chunks(records, vectors, store=store, bm25=bm25)
    # Counted here — after both writes — so the corpus-growth counters
    # reflect documents that actually landed, not attempts.
    head = records[0]
    metrics.count_ingested_document(head.file_type, head.extraction)
    metrics.count_ingested_chunks(head.chunking_strategy, len(records))
    get_run_logger().info(
        "stored %d chunk(s) of %s in both stores", len(records), records[0].file_name
    )


# Public so the API's ingest runner can wrap these very tasks in its
# progress emitters: tracking and streaming compose.
TASK_STAGES = IngestStages(
    discover=discover_documents_task,
    parse=parse_document_task,
    chunk=chunk_document_task,
    contextualize=contextualize_chunks_task,
    embed=embed_chunks_task,
    store=store_chunks_task,
)


@flow(name="ingest", validate_parameters=False)
def ingest_flow(
    docs_path: str | None = None,
    *,
    store: ContextualVectorDB | None = None,
    bm25: ElasticsearchBM25 | None = None,
    embeddings: EmbeddingsClient | None = None,
    llm: LLMClient | None = None,
    reingest: bool = False,
    verbose: int | None = None,
    stages: IngestStages | None = None,
    on_file: Callable[[Path, str, int], None] | None = None,
) -> IngestSummary:
    """Ingest the corpus with every stage tracked as a Prefect task run.

    A thin shell over ``varagity.ingest.loader.ingest_corpus``, with the
    same parameters: one file failing is counted, logged and visible as a
    failed task run, never aborting the corpus.

    Args:
        stages: This flow's task stages when omitted; the API's ingest
            runner passes event-emitting wrappers around them.
    """
    return ingest_corpus(
        docs_path,
        store=store,
        bm25=bm25,
        embeddings=embeddings,
        llm=llm,
        reingest=reingest,
        verbose=verbose,
        stages=stages if stages is not None else TASK_STAGES,
        on_file=on_file,
    )
