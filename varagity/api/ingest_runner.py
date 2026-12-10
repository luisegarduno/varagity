"""Background ingest runs with a replayable live event feed.

``IngestRunner`` runs ``varagity.pipeline.ingest_flow.ingest_flow`` on a
daemon thread, the same tracked Prefect flow the CLI runs; in the API
process its Prometheus counters reach the scrape. A run also claims the RAG
corpus's ``CorpusGate``, so an ingest never overlaps a backup export or
restore.

Progress needs no pipeline edits: the runner wraps the flow's task stages
(``TASK_STAGES``) with event emitters, so tracking and streaming compose,
and passes the loader's ``on_file`` observer for exact per-file outcomes.
The contextualize stage's per-chunk ticks ride a proxy around the ``rich``
progress handle it already advances, and ``varagity.ingest`` log records
are relayed as ``log`` events, so the browser sees what the terminal would.
"""

import asyncio
import dataclasses
import logging
import threading
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
from langchain_core.documents import Document
from pydantic import BaseModel
from rich.progress import Progress, TaskID

from varagity.api.corpus_gate import CorpusGate, get_corpus_gates
from varagity.api.schemas import (
    IngestLogEvent,
    IngestProgressEvent,
    IngestRunOut,
    IngestStatusEvent,
    IngestSummaryOut,
)
from varagity.ingest.loader import IngestStages, IngestSummary
from varagity.ingest.parsers import Parser, RawDocument
from varagity.models import EmbeddingsClient, LLMClient
from varagity.observability import metrics
from varagity.pipeline.ingest_flow import TASK_STAGES, ingest_flow
from varagity.stores import ChunkRecord, ContextualVectorDB, ElasticsearchBM25
from varagity.stores.app_settings_store import AppSettingsStore

logger = logging.getLogger(__name__)

EVENT_STATUS = "status"
EVENT_PROGRESS = "progress"
EVENT_LOG = "log"

# Loader outcomes, discovery and parser warnings all log under it.
_RELAY_LOGGER = "varagity.ingest"

Feed = tuple[str, BaseModel]
"""One feed item: ``(sse_event_name, payload_model)``."""


class IngestAlreadyRunning(RuntimeError):
    """Raised by ``IngestRunner.start`` while a run is in flight."""


@dataclasses.dataclass
class _RunState:
    """Mutable state of one ingest run, guarded by the runner's lock.

    ``current_file`` labels the ``embed`` frames, whose stage call carries no
    file name.
    """

    run_id: str
    reingest: bool
    state: str = "running"
    started_at: datetime = dataclasses.field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    summary: IngestSummary | None = None
    error: str | None = None
    files_total: int | None = None
    files_done: int = 0
    current_file: str | None = None

    def to_out(self) -> IngestRunOut:
        return IngestRunOut(
            run_id=self.run_id,
            state=self.state,
            reingest=self.reingest,
            started_at=self.started_at,
            finished_at=self.finished_at,
            summary=(
                IngestSummaryOut(**dataclasses.asdict(self.summary))
                if self.summary is not None
                else None
            ),
            error=self.error,
        )


class _RelayHandler(logging.Handler):
    """Forward ``varagity.ingest`` log records into the event feed."""

    def __init__(self, emit: Callable[[str, BaseModel], None]) -> None:
        super().__init__(level=logging.INFO)
        self._emit = emit

    def emit(self, record: logging.LogRecord) -> None:
        """Relay one record's message as a ``log`` event; tracebacks stay in the server log."""
        try:
            self._emit(
                EVENT_LOG, IngestLogEvent(level=record.levelname, message=record.getMessage())
            )
        except Exception:  # logging must never raise into the pipeline
            self.handleError(record)


class _EmittingProgress:
    """Proxy over the loader's ``rich`` progress that also emits tick events.

    The contextualize stage advances a per-chunk sub-bar on the ``Progress``
    handle it receives; routing the handle through this proxy turns each
    ``advance`` into an SSE ``progress`` frame — per-chunk granularity on
    the ingest's long pole (~12 s/chunk blurbs) with zero loader edits.
    """

    def __init__(
        self,
        inner: Progress,
        emit: Callable[[str, BaseModel], None],
        file_name: str,
        total: int,
    ) -> None:
        self._inner = inner
        self._emit = emit
        self._file_name = file_name
        self._total = total
        self._done = 0

    def add_task(self, description: str, total: float | None = None, **kwargs: Any) -> TaskID:
        """Delegate sub-bar creation."""
        return self._inner.add_task(description, total=total, **kwargs)

    def advance(self, task_id: TaskID, advance: float = 1) -> None:
        """Delegate one tick and emit it as a ``progress`` frame."""
        self._inner.advance(task_id, advance)
        self._done += int(advance)
        self._emit(
            EVENT_PROGRESS,
            IngestProgressEvent(
                stage="contextualize",
                file=self._file_name,
                current=self._done,
                total=self._total,
            ),
        )

    def remove_task(self, task_id: TaskID) -> None:
        """Delegate sub-bar removal."""
        self._inner.remove_task(task_id)

    def __getattr__(self, name: str) -> Any:
        """Delegate everything else to the real progress display."""
        return getattr(self._inner, name)


def _clear_corpus_stale() -> None:
    """Clear the persisted corpus-stale flag after a completed reingest.

    That run re-processed every discovered file under the current settings,
    so the "Re-ingest to apply" affordance can retire. Unreachability is
    logged, never raised — the run itself succeeded.
    """
    try:
        with AppSettingsStore() as store:
            store.set_corpus_stale(False)
    except psycopg.OperationalError:
        logger.warning("could not clear the corpus-stale flag — postgres unreachable")


class IngestRunner:
    """Owner of the (single) background ingest run and its event feed."""

    def __init__(
        self,
        flow: Callable[..., IngestSummary] | None = None,
        *,
        base_stages: IngestStages | None = None,
        on_reingest_complete: Callable[[], None] | None = None,
        gate: CorpusGate | None = None,
    ) -> None:
        """Wire the runner's collaborators, each defaulting to the real one.

        All are injectable so tests run without stores, models or Prefect.
        """
        self._flow = flow if flow is not None else ingest_flow
        self._gate = gate if gate is not None else get_corpus_gates()["rag"]
        self._base_stages = base_stages if base_stages is not None else TASK_STAGES
        self._on_reingest_complete = (
            on_reingest_complete if on_reingest_complete is not None else _clear_corpus_stale
        )
        self._lock = threading.Lock()
        self._run: _RunState | None = None
        self._events: list[Feed] = []
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[Feed | None]]] = []

    def start(self, *, reingest: bool) -> IngestRunOut:
        """Start a background ingest run.

        Args:
            reingest: Delete each discovered document's previous ingest and
                re-process it (the stale-corpus action).

        Raises:
            IngestAlreadyRunning: If a run is already in flight.
            CorpusBusy: If a backup export or restore holds the corpus.
        """
        with self._lock:
            if self._run is not None and self._run.state == "running":
                raise IngestAlreadyRunning(f"run {self._run.run_id} is still running")
            # After the single-flight check, so a second ingest keeps its own
            # ingest_already_running answer; corpus_busy means a backup.
            self._gate.claim("ingest")
            run = _RunState(run_id=uuid4().hex[:12], reingest=reingest)
            self._run = run
            self._events = []
        # Snapshot before the thread starts: the caller's handle (and the
        # feed's first frame) deterministically says "running" even if the
        # run finishes faster than this function returns.
        started = run.to_out()
        self._emit(EVENT_STATUS, IngestStatusEvent(run=started))
        thread = threading.Thread(
            target=self._execute, args=(run,), name=f"ingest-{run.run_id}", daemon=True
        )
        try:
            thread.start()
        except RuntimeError as error:  # no thread to run it: end the run, free the corpus
            self._settle(run, error=f"{type(error).__name__}: {error}")
            self._emit(EVENT_STATUS, IngestStatusEvent(run=run.to_out()))
            self._close_feed()
            raise
        return started

    def snapshot(self) -> IngestRunOut | None:
        """Report the current or last run, ``None`` when nothing ever ran."""
        with self._lock:
            return self._run.to_out() if self._run is not None else None

    async def subscribe(self) -> AsyncIterator[Feed]:
        """Yield the run's backlog, then its live events until the terminal frame."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Feed | None] = asyncio.Queue()
        with self._lock:
            backlog = list(self._events)
            live = self._run is not None and self._run.state == "running"
            if live:
                self._subscribers.append((loop, queue))
        if not backlog:
            yield (EVENT_STATUS, IngestStatusEvent(run=self.snapshot()))
            return
        try:
            for item in backlog:
                yield item
            if not live:
                return
            while (live_item := await queue.get()) is not None:
                yield live_item
        finally:
            with self._lock:
                self._subscribers = [entry for entry in self._subscribers if entry[1] is not queue]

    def _emit(self, event: str, payload: BaseModel) -> None:
        """Append one event and fan it out to live subscribers (any thread)."""
        item: Feed = (event, payload)
        with self._lock:
            self._events.append(item)
            subscribers = list(self._subscribers)
        for loop, queue in subscribers:
            loop.call_soon_threadsafe(queue.put_nowait, item)

    def _close_feed(self) -> None:
        """Signal end-of-stream to every live subscriber."""
        with self._lock:
            subscribers, self._subscribers = self._subscribers, []
        for loop, queue in subscribers:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    def _execute(self, run: _RunState) -> None:
        """Run the flow with emitting stages, then publish the terminal state."""
        relay = _RelayHandler(self._emit)
        ingest_logger = logging.getLogger(_RELAY_LOGGER)
        # The per-file outcome lines (skips, no-text, failures) log at INFO;
        # the feed must carry them regardless of the process LOG_LEVEL, so
        # the namespace is pinned to INFO for the run (records still pass
        # root handlers' own level filters, so the console stays quiet).
        previous_level = ingest_logger.level
        ingest_logger.setLevel(logging.INFO)
        ingest_logger.addHandler(relay)
        try:
            summary = self._flow(
                reingest=run.reingest,
                verbose=0,
                stages=self._wrap_stages(run),
                on_file=self._make_on_file(run),
            )
        except Exception as error:
            logger.exception("ingest run %s failed", run.run_id)
            self._settle(run, error=f"{type(error).__name__}: {error}")
        else:
            self._settle(run, summary=summary)
        finally:
            ingest_logger.removeHandler(relay)
            ingest_logger.setLevel(previous_level)
            # Whatever got past both arms (a BaseException) still ends the
            # run and frees the corpus; a settled run is left as it is.
            self._settle(run, error="the ingest run was interrupted")
            self._emit(EVENT_STATUS, IngestStatusEvent(run=run.to_out()))
            self._close_feed()
            if run.state == "completed":
                self._record_run_metrics(run)
                if run.reingest:
                    self._on_reingest_complete()

    def _settle(
        self,
        run: _RunState,
        *,
        summary: IngestSummary | None = None,
        error: str | None = None,
    ) -> None:
        """Make the run terminal and free the corpus, together and once.

        ``error`` wins over ``summary``. A no-op on a run already terminal, so
        a second call can never release a claim a newer run has since made.
        """
        with self._lock:
            if run.state != "running":
                return
            run.finished_at = datetime.now(UTC)
            if error is None:
                run.state = "completed"
                run.summary = summary
            else:
                run.state = "failed"
                run.error = error
            self._gate.release()

    @staticmethod
    def _record_run_metrics(run: _RunState) -> None:
        """Publish the completed run's headline facts as gauges."""
        assert run.finished_at is not None and run.summary is not None  # completed run
        metrics.set_last_ingest_run(
            finished_at=run.finished_at.timestamp(),
            duration_seconds=(run.finished_at - run.started_at).total_seconds(),
            documents=run.summary.ingested,
        )

    def _make_on_file(self, run: _RunState) -> Callable[[Path, str, int], None]:
        """Build the loader's per-file observer, which emits ``file_done`` frames."""

        def on_file(path: Path, outcome: str, n_chunks: int) -> None:
            with self._lock:
                run.files_done += 1
                done, total = run.files_done, run.files_total
            self._emit(
                EVENT_PROGRESS,
                IngestProgressEvent(
                    stage="file_done",
                    file=path.name,
                    outcome=outcome,
                    total=n_chunks or None,
                    files_done=done,
                    files_total=total,
                ),
            )

        return on_file

    def _wrap_stages(self, run: _RunState) -> IngestStages:
        """Wrap the base stages with progress emitters.

        The wrappers call straight through to the Prefect tasks, so their
        tracking, retries and metrics are untouched.
        """
        base = self._base_stages

        def discover(docs_path: str, verbose: int | None = None) -> Any:
            buckets = base.discover(docs_path, verbose=verbose)
            with self._lock:
                run.files_total = buckets.total
            self._emit(EVENT_PROGRESS, IngestProgressEvent(stage="discover", total=buckets.total))
            return buckets

        def parse(parser: Parser, path: Path, *, verbose: int) -> RawDocument:
            with self._lock:
                run.current_file = path.name
            self._emit(EVENT_PROGRESS, IngestProgressEvent(stage="parse", file=path.name))
            return base.parse(parser, path, verbose=verbose)

        def chunk(raw: RawDocument, *, verbose: int) -> list[Document]:
            chunks = base.chunk(raw, verbose=verbose)
            file_name = raw.source_meta.get("file_name")
            self._emit(
                EVENT_PROGRESS,
                IngestProgressEvent(stage="chunk", file=file_name, total=len(chunks)),
            )
            return chunks

        def contextualize(
            *,
            document_text: str,
            chunk_texts: list[str],
            llm: LLMClient | None,
            file_name: str,
            progress: Progress,
            verbose: int,
        ) -> list[str | None]:
            self._emit(
                EVENT_PROGRESS,
                IngestProgressEvent(
                    stage="contextualize", file=file_name, current=0, total=len(chunk_texts)
                ),
            )
            proxy = _EmittingProgress(progress, self._emit, file_name, len(chunk_texts))
            return base.contextualize(
                document_text=document_text,
                chunk_texts=chunk_texts,
                llm=llm,
                file_name=file_name,
                progress=proxy,
                verbose=verbose,
            )

        def embed(
            texts: list[str], *, embeddings: EmbeddingsClient, verbose: int
        ) -> list[list[float]]:
            with self._lock:
                file_name = run.current_file
            self._emit(
                EVENT_PROGRESS,
                IngestProgressEvent(stage="embed", file=file_name, total=len(texts)),
            )
            return base.embed(texts, embeddings=embeddings, verbose=verbose)

        def store(
            records: list[ChunkRecord],
            vectors: list[list[float]],
            *,
            store: ContextualVectorDB,
            bm25: ElasticsearchBM25,
        ) -> Any:
            result = base.store(records, vectors, store=store, bm25=bm25)
            self._emit(
                EVENT_PROGRESS,
                IngestProgressEvent(stage="store", file=records[0].file_name, total=len(records)),
            )
            return result

        return IngestStages(
            discover=discover,
            parse=parse,
            chunk=chunk,
            contextualize=contextualize,
            embed=embed,
            store=store,
        )


_default_runner: IngestRunner | None = None


def get_ingest_runner() -> IngestRunner:
    """Provide the process-wide runner (FastAPI dependency, override seam)."""
    global _default_runner
    if _default_runner is None:
        _default_runner = IngestRunner()
    return _default_runner
