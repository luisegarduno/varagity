"""Background graph builds with a replayable live event feed.

``POST /api/graph/build`` must return a run handle immediately: a real
archive indexes at ADR-017's measured 7.17 s/message, so a full backfill is
*hours to days* of extraction on the single llama.cpp slot. This module is
``varagity.api.ingest_runner``'s shape applied to that job, with the three
differences a multi-day job forces:

* **Resume is the normal case, not an error path.** The engine enqueues
  documents into a durable status store and re-selects every in-flight or
  failed one at the top of each batch, so a killed build is finished by
  starting another (the runner reports what it inherited as ``resumed``).
  Nothing here needs to checkpoint; the discipline is simply not to wipe
  unless asked.
* **Progress comes from two clocks.** Scanning and parsing the corpus
  directory takes seconds and emits per-file frames; the engine's own
  extraction takes hours and is sampled — ``_SAMPLE_INTERVAL_S`` apart —
  from its document-status counts, on a second thread, while the build call
  is still blocked inside the flow.
* **Bounds are applied before the engine sees anything.** ``message_limit``
  and ``since`` narrow the merged message stream so a spot check costs
  minutes; a bounded run then tells the session **not** to prune, because
  its render is partial by construction and pruning on its say-so would
  delete the rest of the archive.

The build itself runs through
``varagity.pipeline.graph_flow.graph_build_flow``, so every attempt is a
tracked Prefect flow run, and through
``varagity.graph.service.GraphService``, so the API stays the single
writer of the graph working directory. A run also claims the graph corpus's
``CorpusGate``, so a build and a graph backup never overlap. The reserved
``varagity-exports/`` folder, where the graph's bundles live, is never part
of the scanned corpus.
"""

import asyncio
import dataclasses
import logging
import shutil
import threading
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4

import psycopg
from pydantic import BaseModel

from varagity.api.corpus_gate import CorpusGate, get_corpus_gates
from varagity.api.schemas import (
    GraphBuildLogEvent,
    GraphBuildProgressEvent,
    GraphBuildRunOut,
    GraphBuildStatusEvent,
    GraphBuildSummaryOut,
    GraphParseSummary,
)
from varagity.config import get_settings
from varagity.graph.records import BuildReport
from varagity.graph.service import GraphService, get_graph_service
from varagity.graph.sources.base import (
    MessageBatch,
    SourceMessage,
    batch_for_path,
    find_message_source,
)
from varagity.paths import is_exports_path
from varagity.pipeline.graph_flow import GraphBatches, graph_build_flow
from varagity.stores.app_settings_store import AppSettingsStore

logger = logging.getLogger(__name__)

EVENT_STATUS = "status"
EVENT_PROGRESS = "progress"
EVENT_LOG = "log"

# The parser's per-file summaries, the session's build diff and the adapter's
# per-document failures all log under it.
_RELAY_LOGGER = "varagity.graph"

# The counts move on the order of minutes per document, so this interval is
# about the browser feeling alive, not about resolution.
_SAMPLE_INTERVAL_S = 2.0

# What a killed build left owing work and a new one inherits, in the engine's
# own vocabulary (matched case-insensitively).
_INFLIGHT_STATUSES = frozenset({"pending", "processing", "parsing", "analyzing", "failed"})

Feed = tuple[str, BaseModel]
"""One feed item: ``(sse_event_name, payload_model)``."""


class GraphBuildAlreadyRunning(RuntimeError):
    """Raised by ``GraphBuildRunner.start`` while a build is in flight."""


class ScannedDocument(BaseModel):
    """One graph source file as the last build's scan found it.

    Attributes:
        doc_id: Derived from the relative path and the file's byte hash.
    """

    relative_path: str
    doc_id: str
    parse: GraphParseSummary


def scan_graph_corpus(root: Path) -> list[Path]:
    """List every file under ``GRAPH_DOCS_PATH``, in stable path order.

    Files no registered source claims are included (a contacts list, a
    ``chat.db``'s ``-wal`` sidecar): the corpus listing shows the user
    everything they dropped in. The reserved ``varagity-exports/`` folder is
    left out, because its backup bundles are never corpus.
    """
    if not root.is_dir():
        return []
    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and not is_exports_path(path.relative_to(root))
        ),
        key=lambda p: p.as_posix(),
    )


def parse_summary(batch: MessageBatch) -> GraphParseSummary:
    """Summarize one parsed source file for the corpus listing."""
    timestamps = [message.timestamp for message in batch.messages]
    return GraphParseSummary(
        messages=len(batch.messages),
        threads=len({message.thread_id for message in batch.messages}),
        first=min(timestamps, default=None),
        last=max(timestamps, default=None),
    )


def apply_bounds(
    batches: Sequence[MessageBatch],
    *,
    message_limit: int | None,
    since: date | None,
) -> list[MessageBatch]:
    """Narrow parsed batches to the messages a bounded build should index.

    ``since`` is a date floor and ``message_limit`` keeps the **newest**
    messages — both bound toward the recent end, which is what a spot check
    on a decade-long archive wants to look at. The cap applies to the
    batches' *merged* timestamp order, so it means "N messages", not "N per
    file"; batch identity survives, because a build's document ids and the
    manifest diff are derived from it. A batch left with no messages is
    dropped: handing the engine an empty document would claim the
    conversation is empty.
    """
    if message_limit is None and since is None:
        return list(batches)

    def in_range(message: SourceMessage) -> bool:
        return since is None or message.timestamp.date() >= since

    kept: set[str] | None = None
    if message_limit is not None:
        ordered = sorted(
            (message for batch in batches for message in batch.messages if in_range(message)),
            key=lambda message: (message.timestamp, message.guid),
        )
        kept = {message.guid for message in ordered[-message_limit:]}
    narrowed: list[MessageBatch] = []
    for batch in batches:
        messages = [
            message
            for message in batch.messages
            if in_range(message) and (kept is None or message.guid in kept)
        ]
        if messages:
            narrowed.append(batch.model_copy(update={"messages": messages}))
    return narrowed


@dataclasses.dataclass
class _RunState:
    """Mutable state of one graph build run, guarded by the runner's lock.

    Attributes:
        messages_parsed: Messages recovered before the bounds were applied.
        messages_indexed: Messages left after them.
        resumed: Documents already owing work when this run started.
    """

    run_id: str
    reingest: bool
    message_limit: int | None = None
    since: date | None = None
    state: str = "running"
    started_at: datetime = dataclasses.field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    summary: GraphBuildSummaryOut | None = None
    error: str | None = None
    files_scanned: int = 0
    files_parsed: int = 0
    files_failed: int = 0
    messages_parsed: int = 0
    messages_indexed: int = 0
    resumed: int = 0

    @property
    def bounded(self) -> bool:
        """Whether a message cap or date floor makes the render partial, so it must never prune."""
        return self.message_limit is not None or self.since is not None

    def to_out(self) -> GraphBuildRunOut:
        return GraphBuildRunOut(
            run_id=self.run_id,
            state=self.state,
            reingest=self.reingest,
            bounded=self.bounded,
            message_limit=self.message_limit,
            since=self.since,
            started_at=self.started_at,
            finished_at=self.finished_at,
            summary=self.summary,
            error=self.error,
        )


class _RelayHandler(logging.Handler):
    """Forward ``varagity.graph`` log records into the event feed."""

    def __init__(self, emit: Callable[[str, BaseModel], None]) -> None:
        super().__init__(level=logging.INFO)
        self._emit = emit

    def emit(self, record: logging.LogRecord) -> None:
        """Relay one record's message as a ``log`` event; tracebacks stay in the server log."""
        try:
            self._emit(
                EVENT_LOG, GraphBuildLogEvent(level=record.levelname, message=record.getMessage())
            )
        except Exception:  # logging must never raise into the build
            self.handleError(record)


def _clear_graph_stale() -> None:
    """Clear the persisted graph-stale flag after a completed rebuild.

    That build re-indexed the corpus from scratch, so the graph no longer
    holds messages whose source file is gone and the "Re-build to apply"
    affordance can retire. Unreachability is logged, never raised — the
    build itself succeeded.
    """
    try:
        with AppSettingsStore() as store:
            store.set_graph_stale(False)
    except psycopg.OperationalError:
        logger.warning("could not clear the graph-stale flag — postgres unreachable")


class GraphBuildRunner:
    """Owner of the (single) background graph build and its event feed."""

    def __init__(
        self,
        flow: Callable[..., BuildReport] | None = None,
        *,
        service: GraphService | None = None,
        on_reingest_complete: Callable[[], None] | None = None,
        gate: CorpusGate | None = None,
    ) -> None:
        """Wire the runner's collaborators, each defaulting to the real one.

        All are injectable so tests run without Prefect or an engine.
        """
        self._flow = flow if flow is not None else graph_build_flow
        self._gate = gate if gate is not None else get_corpus_gates()["graph"]
        self._service = service
        self._on_reingest_complete = (
            on_reingest_complete if on_reingest_complete is not None else _clear_graph_stale
        )
        self._lock = threading.Lock()
        self._run: _RunState | None = None
        self._events: list[Feed] = []
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[Feed | None]]] = []
        self._scanned: dict[str, ScannedDocument] = {}

    @property
    def service(self) -> GraphService:
        """The graph service this runner builds through.

        The process singleton is resolved lazily, so constructing a runner
        never touches the registry.
        """
        if self._service is None:
            self._service = get_graph_service()
        return self._service

    def start(
        self,
        *,
        reingest: bool = False,
        message_limit: int | None = None,
        since: date | None = None,
    ) -> GraphBuildRunOut:
        """Start a background graph build.

        Args:
            reingest: Wipe the engine's working directory first and index
                from scratch (the only thing that clears the graph-stale
                flag).
            message_limit: Index at most this many messages, newest first.
            since: Ignore messages older than this date.

        Raises:
            GraphBuildAlreadyRunning: If a build is already in flight.
            CorpusBusy: If a graph backup holds the corpus.
        """
        with self._lock:
            if self._run is not None and self._run.state == "running":
                raise GraphBuildAlreadyRunning(f"build {self._run.run_id} is still running")
            # After the single-flight check, so a second build keeps its own
            # graph_build_running answer; corpus_busy means a backup.
            self._gate.claim("build")
            run = _RunState(
                run_id=uuid4().hex[:12],
                reingest=reingest,
                message_limit=message_limit,
                since=since,
            )
            self._run = run
            self._events = []
        # Snapshot before the thread starts: the caller's handle (and the
        # feed's first frame) deterministically says "running" even if the
        # build finishes faster than this function returns.
        started = run.to_out()
        self._emit(EVENT_STATUS, GraphBuildStatusEvent(run=started))
        thread = threading.Thread(
            target=self._execute, args=(run,), name=f"graph-build-{run.run_id}", daemon=True
        )
        try:
            thread.start()
        except RuntimeError as error:  # no thread to run it: end the run, free the corpus
            self._settle(run, summary=None, error=f"{type(error).__name__}: {error}")
            self._emit(EVENT_STATUS, GraphBuildStatusEvent(run=run.to_out()))
            self._close_feed()
            raise
        return started

    def snapshot(self) -> GraphBuildRunOut | None:
        """Report the current or last build, ``None`` when nothing ever ran."""
        with self._lock:
            return self._run.to_out() if self._run is not None else None

    @property
    def building(self) -> bool:
        """Whether a build is in flight in this process."""
        with self._lock:
            return self._run is not None and self._run.state == "running"

    def scanned_documents(self) -> dict[str, ScannedDocument]:
        """Report what the last build's scan parsed, keyed by relative path.

        Empty before any build has scanned the corpus: parsing a
        multi-gigabyte database is a build's job, not a list request's.
        """
        with self._lock:
            return dict(self._scanned)

    async def subscribe(self) -> AsyncIterator[Feed]:
        """Yield the run's backlog, then its live events until the terminal frame.

        A client connecting hours into a backfill renders the same picture.
        """
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Feed | None] = asyncio.Queue()
        with self._lock:
            backlog = list(self._events)
            live = self._run is not None and self._run.state == "running"
            if live:
                self._subscribers.append((loop, queue))
        if not backlog:
            yield (EVENT_STATUS, GraphBuildStatusEvent(run=self.snapshot()))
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
        """Scan, bound, optionally reset, build; publish the terminal state.

        This thread is the run's only writer, so its counters are read here
        without the lock and written under it: the feed's readers see whole
        snapshots.
        """
        relay = _RelayHandler(self._emit)
        graph_logger = logging.getLogger(_RELAY_LOGGER)
        # The per-file parse summaries and the build diff log at INFO; the
        # feed must carry them regardless of the process LOG_LEVEL, so the
        # namespace is pinned to INFO for the run (records still pass root
        # handlers' own level filters, so the console stays quiet).
        previous_level = graph_logger.level
        graph_logger.setLevel(logging.INFO)
        graph_logger.addHandler(relay)
        try:
            report = self._run_build(run)
        except Exception as error:
            logger.exception("graph build %s failed", run.run_id)
            self._settle(
                run, summary=self._summary(run, None), error=f"{type(error).__name__}: {error}"
            )
        else:
            self._settle(run, summary=self._summary(run, report))
        finally:
            graph_logger.removeHandler(relay)
            graph_logger.setLevel(previous_level)
            # Whatever got past both arms (a BaseException) still ends the
            # run and frees the corpus; a settled run is left as it is.
            self._settle(run, summary=None, error="the graph build was interrupted")
            self._emit(EVENT_STATUS, GraphBuildStatusEvent(run=run.to_out()))
            self._close_feed()
            if run.state == "completed" and run.reingest:
                self._on_reingest_complete()

    def _settle(
        self,
        run: _RunState,
        *,
        summary: GraphBuildSummaryOut | None,
        error: str | None = None,
    ) -> None:
        """Make the run terminal and free the corpus, together and once.

        ``summary`` is kept for a failed build too. A no-op on a run already
        terminal, so a second call can never release a claim a newer build
        has since made.
        """
        with self._lock:
            if run.state != "running":
                return
            run.finished_at = datetime.now(UTC)
            run.summary = summary
            if error is None:
                run.state = "completed"
            else:
                run.state = "failed"
                run.error = error
            self._gate.release()

    def _run_build(self, run: _RunState) -> BuildReport:
        """Do the run's work on the worker thread."""
        batches = self._scan(run)
        bounded = apply_bounds(batches, message_limit=run.message_limit, since=run.since)
        indexed = sum(len(batch.messages) for batch in bounded)
        with self._lock:
            run.messages_indexed = indexed
        if run.bounded:
            self._emit(
                EVENT_PROGRESS,
                GraphBuildProgressEvent(stage="bound", current=indexed, total=run.messages_parsed),
            )
        if run.reingest:
            self._reset_workdir()
        resumed = self._inflight_documents()
        with self._lock:
            run.resumed = resumed
        if resumed:
            logger.info("resuming %d document(s) an earlier build left in flight", resumed)
        self._emit(EVENT_PROGRESS, GraphBuildProgressEvent(stage="index", total=indexed))
        stop = threading.Event()
        sampler = threading.Thread(
            target=self._sample_statuses,
            args=(stop,),
            name=f"graph-sample-{run.run_id}",
            daemon=True,
        )
        sampler.start()
        try:
            # Boxed so the archive never serializes into the flow-run record
            # (Prefect's server caps parameters at 512 KB).
            return self._flow(
                self.service, GraphBatches(bounded), prune_removed=not run.bounded, verbose=0
            )
        finally:
            stop.set()
            sampler.join(timeout=_SAMPLE_INTERVAL_S * 2)

    def _scan(self, run: _RunState) -> list[MessageBatch]:
        """Parse every claimable file under ``GRAPH_DOCS_PATH``.

        A file that raises is counted and skipped rather than failing the
        build: one corrupt export must not cost the rest of an archive.
        """
        root = Path(get_settings().GRAPH_DOCS_PATH)
        paths = scan_graph_corpus(root)
        with self._lock:
            run.files_scanned = len(paths)
            self._scanned = {}
        self._emit(EVENT_PROGRESS, GraphBuildProgressEvent(stage="scan", total=len(paths)))
        batches: list[MessageBatch] = []
        for index, path in enumerate(paths, start=1):
            if find_message_source(path) is None:
                continue  # sidecars, contacts files — listed, never parsed
            self._emit(
                EVENT_PROGRESS,
                GraphBuildProgressEvent(
                    stage="parse", file=path.name, current=index, total=len(paths)
                ),
            )
            try:
                batch = batch_for_path(path, root)
            except Exception as error:
                logger.warning("could not parse graph source %s: %s", path, error)
                with self._lock:
                    run.files_failed += 1
                continue
            batches.append(batch)
            scanned = ScannedDocument(
                relative_path=batch.relative_path,
                doc_id=batch.doc_id,
                parse=parse_summary(batch),
            )
            with self._lock:
                run.files_parsed += 1
                run.messages_parsed += len(batch.messages)
                self._scanned[batch.relative_path] = scanned
        return batches

    def _reset_workdir(self) -> None:
        """Drop the engine's working directory so the build starts clean.

        The session is closed first (the engine holds open handles on the
        files about to be removed) and reopened straight after, which both
        recreates the directory and keeps the window in which a concurrent
        *read* could see a half-removed workdir as short as an open takes.
        Concurrent writes cannot race this: the run holds the graph corpus's
        gate, so no backup export can be copying the files being removed,
        and the wipe itself runs under the service's write lock, like every
        other change to the workdir.
        """
        workdir = self.service.workdir
        logger.info("reingest: wiping the graph working directory %s", workdir)
        self._emit(EVENT_PROGRESS, GraphBuildProgressEvent(stage="reset"))
        with self.service.writing():
            self.service.close()
            shutil.rmtree(workdir, ignore_errors=True)
            self.service.session()

    def _document_statuses(self) -> dict[str, int]:
        """Read the engine's document counts, tolerating an unopenable graph.

        Empty when the engine would not say, which a progress reader treats
        as "no news", never as "zero documents".
        """
        try:
            return self.service.document_statuses()
        except Exception:
            logger.debug("graph document statuses unavailable", exc_info=True)
            return {}

    def _inflight_documents(self) -> int:
        """Count documents a previous build left owing work.

        That is the ``resumed`` number, which makes a kill/restart visible
        rather than mysterious.
        """
        statuses = self._document_statuses()
        return sum(count for name, count in statuses.items() if name.lower() in _INFLIGHT_STATUSES)

    def _sample_statuses(self, stop: threading.Event) -> None:
        """Emit engine document-status progress, when it moves, until ``stop`` is set.

        A sample that repeats the last one is dropped, because the feed keeps
        every frame for replay: a 112-hour build is 201,600 samples, which
        held 131 MB and sent 25 MB to each page that opened. The stream stays
        alive without them (FastAPI pings an idle one every 15 s).
        """
        last: tuple[int, int] | None = None
        while not stop.wait(_SAMPLE_INTERVAL_S):
            statuses = self._document_statuses()
            if not statuses:
                continue
            counts = (statuses.get("processed", 0), sum(statuses.values()))
            if counts == last:
                continue
            last = counts
            self._emit(
                EVENT_PROGRESS,
                GraphBuildProgressEvent(stage="process", docs_done=counts[0], docs_total=counts[1]),
            )

    def _summary(self, run: _RunState, report: BuildReport | None) -> GraphBuildSummaryOut:
        """Fold the run's counters and the engine's report into the wire summary.

        ``report`` is ``None`` when the run failed before the engine
        returned; a failed run still reports what it scanned, which is what
        makes "it never found the file" diagnosable.
        """
        return GraphBuildSummaryOut(
            files_scanned=run.files_scanned,
            files_parsed=run.files_parsed,
            files_failed=run.files_failed,
            messages_parsed=run.messages_parsed,
            messages_indexed=run.messages_indexed,
            messages_seen=report.messages_seen if report is not None else 0,
            wall_clock_s=report.wall_clock_s if report is not None else 0.0,
            resumed=run.resumed,
            documents=self._document_statuses(),
            failures=list(report.failures) if report is not None else [],
        )


_default_runner: GraphBuildRunner | None = None
_default_runner_lock = threading.Lock()


def get_graph_build_runner() -> GraphBuildRunner:
    """Provide the process-wide graph build runner (FastAPI dependency, override seam).

    Construction resolves nothing: the service, and through it the engine
    registry, is looked up on the first build.
    """
    global _default_runner
    with _default_runner_lock:
        if _default_runner is None:
            _default_runner = GraphBuildRunner()
        return _default_runner
