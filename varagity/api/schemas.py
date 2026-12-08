"""The HTTP wire contract — pydantic request/response models (spec_v2 §4.1).

Every request and response body is a model here; FastAPI renders them into
the OpenAPI schema the web app's TypeScript types are generated from
(``openapi-typescript``), so the contract cannot drift by hand-editing.
SSE event payloads (spec_v2 §4.3) are models too — one per event type —
because they cross the same wire.
"""

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from varagity.backup.bundle import BundleManifest
from varagity.stores.records import RetrievedChunk

# The JSON scalar types a setting value can take on the wire (spec_v2 §4.7).
# bool precedes int so pydantic's smart union keeps True/False boolean.
SettingValue = bool | int | float | str


class ErrorBody(BaseModel):
    """The machine-readable error inside the envelope (spec_v2 §4.1).

    Attributes:
        code: Stable, machine-readable code (e.g. ``"es_unreachable"``) the
            GUI maps to an actionable banner.
        message: Human-readable detail.
    """

    code: str
    message: str


class ErrorResponse(BaseModel):
    """The structured error envelope every non-2xx response carries.

    Attributes:
        error: The error body.
    """

    error: ErrorBody


class ChatOverrides(BaseModel):
    """Per-request overrides of query-time settings (spec_v2 §4.2).

    Unknown fields are rejected so a typo'd override fails loudly instead
    of silently running with defaults.

    Attributes:
        retrieval_method: Registry name of the retrieval method for this
            question only (``semantic`` | ``bm25`` | ``hybrid`` |
            ``reranked`` | ``hyde``).
        top_k: Number of chunks retrieved for this question only.
        chat_engine: Registry name of the chat engine for this question
            only (``simple`` | ``condense_context`` — spec_v3 §4.2).
    """

    model_config = ConfigDict(extra="forbid")

    retrieval_method: str | None = None
    top_k: int | None = Field(default=None, ge=1)
    chat_engine: str | None = None


class ChatRequest(BaseModel):
    """Body of ``POST /api/chat`` (spec_v2 §4.2, spec_graphrag §4.2).

    Attributes:
        query: The user's question.
        conversation_id: Existing conversation to append the turn to; a new
            conversation is created when omitted.
        overrides: Optional per-request setting overrides.
        corpus: Which corpus to answer from — ``"rag"`` (the chunk corpus,
            the default when omitted) or ``"graph"`` (the message archive).
            The **router-fillable** field: automatic routing is out of scope
            (spec_graphrag §6), so today the composer sets it and later a
            router fills the same field, changing no contract.
    """

    query: str = Field(min_length=1)
    conversation_id: str | None = None
    overrides: ChatOverrides | None = None
    corpus: Literal["rag", "graph"] | None = None


class GraphEntityOut(BaseModel):
    """One entity the graph retrieval surfaced (spec_graphrag §10.2).

    Attributes:
        name: The entity's canonical name, as the engine resolved it.
        type: The engine's entity type/category (``None`` when untyped) —
            what the evidence chips and the graph view color by, LightRAG
            having no community tier (ADR-017).
        summary: The engine's description of the entity.
    """

    name: str
    type: str | None = None
    summary: str | None = None


class GraphRelationOut(BaseModel):
    """One relation the graph retrieval surfaced (spec_graphrag §10.2).

    Attributes:
        source: Name of the edge's source entity.
        target: Name of the edge's target entity.
        label: Short relation label/keywords (``None`` when unlabelled).
        description: The engine's longer description — the *fact* the answer
            grounds on.
    """

    source: str
    target: str
    label: str | None = None
    description: str | None = None


class GraphTranscriptOut(BaseModel):
    """One cited transcript day of a graph answer (spec_graphrag §4.3).

    Evidence is **day-grain, not message-grain**: that is what the engines
    can honestly attribute (ADR-017's priced regret), so this is the card
    the evidence panel draws and the label the answer cites.

    Attributes:
        doc_key: The transcript document key — the join back to the corpus.
        thread_name: Human-facing thread label.
        span: The document's day span (``YYYY-MM-DD`` or ``first..last``).
        excerpt: The retrieved passage, capped for the wire.
        message_count: Messages the graph's manifest accounts for in that
            document (``0`` when it cannot say — never a claim of empty).
    """

    doc_key: str
    thread_name: str
    span: str
    excerpt: str
    message_count: int = 0


class GraphRetrievalPayload(BaseModel):
    """The graph half of the SSE ``retrieval`` event (spec_graphrag §4.3).

    Attributes:
        mode: The engine query mode the turn retrieved with
            (``GRAPH_QUERY_MODE``).
        entities: Entities the retrieval surfaced.
        relations: Relations the retrieval surfaced.
        transcripts: The cited transcript days, best first — the cards a
            citation chip resolves to, labelled ``"{thread} ({span})"``.
    """

    mode: str
    entities: list[GraphEntityOut] = []
    relations: list[GraphRelationOut] = []
    transcripts: list[GraphTranscriptOut] = []


class RetrievalEvent(BaseModel):
    """Payload of the SSE ``retrieval`` event — the provenance panel's data.

    Emitted once retrieval (+rerank) completes, **before** any answer token
    (spec_v2 §4.3): the browser gets the evidence before the prose. One
    event name covers both corpora (spec_graphrag §4.3): a graph turn fills
    ``graph`` and leaves ``chunks`` empty, and a graph turn that *degraded*
    to a chunk answer is visibly exactly that — ``corpus="graph"`` with
    ``graph=null`` and chunks present (ADR-017's degrade semantics).

    Attributes:
        chunks: The retrieved chunks, best first, each carrying its full
            metadata record and (when the method fills it) the
            :class:`~varagity.stores.records.RetrievalTrace`. Empty for a
            graph turn.
        method: What actually retrieved, in the corpus's own vocabulary: the
            retrieval-method registry name for a chunk turn, the engine
            query mode for a graph one (also in ``graph.mode``).
        top_k: Chunks requested from the retriever — a chunk-retrieval knob,
            reported unchanged on a graph turn, which bounds its evidence
            engine-side instead.
        reranked_to: ``RERANK_TOP_N`` when the ``reranked`` method narrowed
            the list; ``None`` otherwise.
        condensed_query: The standalone search query the chat engine
            rewrote this turn into (spec_v3 §4.7) — retrieval metadata,
            like ``method``: it names what was actually searched.
            ``None`` whenever the search used the user's words verbatim
            (the ``simple`` engine, a first turn, the kill switch, or the
            condense fallback). Applies to both corpora: the condensed
            words are what the graph engine searched too.
        corpus: The corpus the turn asked for (``"rag"`` | ``"graph"``).
        graph: The graph evidence, present only on a graph turn that the
            engine actually answered.
    """

    chunks: list[RetrievedChunk]
    method: str
    top_k: int
    reranked_to: int | None = None
    condensed_query: str | None = None
    corpus: str = "rag"
    graph: GraphRetrievalPayload | None = None


class DeltaEvent(BaseModel):
    """Payload of the SSE ``reasoning`` and ``token`` events.

    Attributes:
        delta: The next text fragment, in stream order.
    """

    delta: str


class StatsEvent(BaseModel):
    """Payload of the SSE ``stats`` event — live decode throughput.

    Emitted while generation runs, interleaved with the ``reasoning``/
    ``token`` deltas and throttled server-side (the model server reports
    these counters on *every* chunk; a frame per token would be noise).
    Purely additive to the protocol: the event only exists when the model
    server reports its own timings — llama.cpp does, so the readout is
    llama.cpp-only by construction rather than by configuration.

    Attributes:
        tokens_per_second: Decode throughput so far, averaged over the
            whole generation (cumulative, not instantaneous — it settles
            rather than jitters).
        completion_tokens: Tokens decoded so far, the denominator behind
            that average.
    """

    tokens_per_second: float
    completion_tokens: int


class UsageInfo(BaseModel):
    """Token usage and per-stage latency reported by the ``done`` event.

    Attributes:
        prompt_tokens: Server-reported prompt tokens (``None`` when the
            model server reports no usage).
        completion_tokens: Server-reported completion tokens (``None`` when
            unreported).
        latency_ms: Wall-clock milliseconds per stage: ``retrieval``,
            ``generation``, ``total``.
        tokens_per_second: Final decode throughput as the model server
            measured it, or ``None`` when it reports no timings. Distinct
            from ``completion_tokens / latency_ms["generation"]``, which
            would smear queueing and prompt eval into the rate.
    """

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: dict[str, int]
    tokens_per_second: float | None = None


class DoneEvent(BaseModel):
    """Payload of the terminal SSE ``done`` event (spec_v2 §4.3).

    Attributes:
        message_id: Persisted assistant message id.
        conversation_id: The conversation the turn was persisted into (the
            one just created, when the request named none).
        answer: The full, ``<think>``-stripped answer (authoritative — the
            streamed deltas are best-effort display).
        usage: Token usage and per-stage latency.
    """

    message_id: str
    conversation_id: str
    answer: str
    usage: UsageInfo


class ErrorEvent(BaseModel):
    """Payload of the in-band SSE ``error`` event.

    Emitted when the pipeline fails after the stream already opened (the
    200 headers are gone — status can't change; spec_v2 plan decision #7).

    Attributes:
        code: Stable, machine-readable code.
        message: Human-readable detail.
    """

    code: str
    message: str


class ConversationCreateRequest(BaseModel):
    """Body of ``POST /api/conversations``.

    Attributes:
        title: Optional explicit title; defaults to the placeholder the
            first chat turn auto-replaces.
    """

    title: str | None = Field(default=None, min_length=1, max_length=200)


class ConversationUpdateRequest(BaseModel):
    """Body of ``PATCH /api/conversations/{conversation_id}``.

    Unknown fields are rejected so a typo'd patch fails loudly instead of
    silently doing nothing.

    Attributes:
        group_id: Sidebar group to file the conversation under, or ``None``
            to ungroup it. Required — it is the route's only mutable field,
            so an empty patch is a validation error, not a silent no-op.
    """

    model_config = ConfigDict(extra="forbid")

    group_id: str | None


class ConversationSummaryOut(BaseModel):
    """One conversation in the ``GET /api/conversations`` list.

    Attributes:
        conversation_id: The app-generated id.
        title: Current title.
        created_at: Creation timestamp.
        updated_at: Last-turn timestamp (list ordering key).
        message_count: Number of persisted messages.
        group_id: Sidebar group the conversation is filed under (``None``
            = ungrouped).
    """

    conversation_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int
    group_id: str | None = None


class MessageSourceOut(BaseModel):
    """One snapshotted evidence row of a persisted assistant turn.

    Attributes:
        rank: Final rank in the answer's evidence (1-based).
        chunk_id: Soft reference to the producing chunk — or, on a graph
            turn, the cited transcript day's ``doc_key``.
        trace: The spec_v2 §9.1 snapshot: score, content, context, source
            provenance, and the serialized retrieval trace. A graph turn's
            rows carry the other shape (``kind="graph_transcript"`` plus
            thread/span/excerpt/guids), so clients branch on ``kind``.
    """

    rank: int
    chunk_id: str
    trace: dict[str, Any]


class MessageOut(BaseModel):
    """One persisted message in a transcript.

    Attributes:
        message_id: The app-generated id.
        role: ``"user"`` or ``"assistant"``.
        content: The question or the generated answer.
        created_at: Persistence timestamp.
        retrieval_method: Retrieval method of an assistant turn.
        latency_ms: Per-stage timings of an assistant turn.
        reasoning: Captured ``<think>`` stream, if any.
        condensed_query: The standalone search query that drove an
            assistant turn's retrieval (spec_v3 §8 — snapshot semantics,
            like the sources: it explains a historical answer). ``None``
            when the search used the user's words verbatim.
        chat_engine: Registry name of the chat engine that produced an
            assistant turn (``None`` for user turns and pre-v3 history).
        target_corpus: The corpus the turn asked for (``"rag"`` |
            ``"graph"``); ``None`` for user turns and pre-stage-2 history,
            which clients read as chunk RAG. Recorded even when the graph
            turn degraded — the request is part of the record (ADR-017).
        graph_evidence: The graph retrieval's ``mode``/``entities``/
            ``relations`` snapshot; ``None`` for chunk turns and for a
            degraded graph turn, whose evidence is chunk-shaped in
            ``sources``.
        sources: The turn's snapshotted evidence, rank order.
    """

    message_id: str
    role: str
    content: str
    created_at: datetime
    retrieval_method: str | None = None
    latency_ms: dict[str, Any] | None = None
    reasoning: str | None = None
    condensed_query: str | None = None
    chat_engine: str | None = None
    target_corpus: str | None = None
    graph_evidence: dict[str, Any] | None = None
    sources: list[MessageSourceOut] = []


class ConversationDetailOut(BaseModel):
    """Response of ``GET /api/conversations/{id}`` — the full transcript.

    Attributes:
        conversation_id: The app-generated id.
        title: Current title.
        created_at: Creation timestamp.
        updated_at: Last-turn timestamp.
        messages: All messages, oldest first, each with its sources.
    """

    conversation_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[MessageOut]


class GroupCreateRequest(BaseModel):
    """Body of ``POST /api/groups``.

    Attributes:
        name: Display name of the new group.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)


class GroupOut(BaseModel):
    """One sidebar conversation group (a user-created folder).

    Attributes:
        group_id: The app-generated id.
        name: Display name.
        created_at: Creation timestamp.
    """

    group_id: str
    name: str
    created_at: datetime


class ServiceHealth(BaseModel):
    """Reachability of one backing service (spec_v2 §4.2).

    Attributes:
        ok: Whether the service answered its probe.
        detail: Failure detail when it didn't (``None`` when healthy).
    """

    ok: bool
    detail: str | None = None


class HealthResponse(BaseModel):
    """Response of ``GET /api/health``.

    The endpoint answers ``200`` whenever the API process itself is alive —
    per-dependency state lives in the body, so a flapping backing service
    doesn't mark the ``api`` container unhealthy.

    Attributes:
        ok: ``True`` when every dependency probe succeeded.
        services: Probe result per service name (``llamacpp``,
            ``infinity``, ``postgres``, ``elasticsearch``, ``prefect``).
    """

    ok: bool
    services: dict[str, ServiceHealth]


class NumericRange(BaseModel):
    """Valid range of one numeric setting, for GUI control generation.

    Attributes:
        min: Inclusive lower bound (``None`` = unbounded).
        max: Inclusive upper bound (``None`` = unbounded).
    """

    min: float | None = None
    max: float | None = None


class ConfigResponse(BaseModel):
    """Response of ``GET /api/config`` — static capabilities (spec_v2 §4.2).

    The GUI builds its settings controls from this, so a newly registered
    implementation (one file + one import) appears in the UI automatically.

    Attributes:
        retrievers: Registered retrieval method names.
        chunkers: Registered chunking strategy names.
        ocr_engines: Available OCR engine names.
        model_types: Valid ``get_model`` types.
        llm_model_types: The chat-capable subset of ``model_types`` — the
            ``CHAT_MODEL_TYPE`` vocabulary the composer quick-toggle offers.
        ranges: Valid ranges for the numeric query-time knobs, keyed by
            setting name (lowercase).
        upload_max_mb: Effective per-file upload cap (``UPLOAD_MAX_MB``) —
            the dropzone validates against it client-side.
        allowed_extensions: Effective ingestable extensions
            (``ALLOWED_EXTENSIONS``, normalized with leading dots), sorted.
        preview_enabled: Whether the page-preview endpoints are on
            (``PREVIEW_ENABLED``, read-only here — the knob is env-only) —
            off, the GUI skips preview eligibility entirely.
    """

    retrievers: list[str]
    chunkers: list[str]
    ocr_engines: list[str]
    model_types: list[str]
    llm_model_types: list[str]
    ranges: dict[str, NumericRange]
    upload_max_mb: int
    allowed_extensions: list[str]
    preview_enabled: bool


class SettingOut(BaseModel):
    """One effective setting in the ``GET /api/settings`` catalog (spec_v2 §4.7).

    Attributes:
        name: The ``Settings`` field name (e.g. ``"RETRIEVAL_METHOD"``).
        value: The effective value (env defaults merged with any override).
        group: Drawer group — ``retrieval`` | ``generation`` | ``ingestion``.
        overridden: Whether a persisted runtime override is in effect (the
            drawer shows a reset affordance).
        reingest_affecting: Whether changing it marks the corpus stale (it
            doesn't change content hashes — the surfaced v1 footgun).
        choices: Valid values for enum-like settings (registry-derived, so a
            new implementation appears automatically); ``None`` for numeric
            and free-form settings (ranges live in ``GET /api/config``).
    """

    name: str
    value: SettingValue
    group: str
    overridden: bool
    reingest_affecting: bool
    choices: list[str] | None = None


class SettingsResponse(BaseModel):
    """Response of ``GET /api/settings`` and ``PATCH /api/settings``.

    Attributes:
        settings: The full overridable catalog with effective values.
        corpus_stale: Whether a reingest-affecting setting changed since the
            corpus was last (re)ingested — the "Re-ingest to apply" banner.
        graph_stale: Whether the graph corpus changed since the graph was
            last (re)built — the graph tab's "Re-build to apply" banner
            (stage-2 decision #16).
    """

    settings: list[SettingOut]
    corpus_stale: bool
    graph_stale: bool = False


class SettingsPatchRequest(BaseModel):
    """Body of ``PATCH /api/settings``.

    Attributes:
        overrides: Setting name → new value, or ``None`` to clear that
            override (reverting to the env value). Linked settings (the
            fusion weight pair) must be patched together — validation runs
            on the merged whole.
    """

    model_config = ConfigDict(extra="forbid")

    overrides: dict[str, SettingValue | None] = Field(min_length=1)


class DocumentOut(BaseModel):
    """One corpus document in the ``GET /api/documents`` list (spec_v2 §4.2).

    Attributes:
        doc_id: The document's stable id.
        file_name: Base name of the source file.
        source: Absolute file path recorded at ingest time.
        relative_path: The source's path relative to the corpus directory
            (``DOCS_PATH``), POSIX-separated — folder uploads (spec_v3
            §5.2) keep their structure, and this is the GUI's grouping key
            for folding the corpus table back into those folders. ``None``
            when the source doesn't resolve inside ``DOCS_PATH`` (a
            document ingested from elsewhere lists flat).
        file_type: File extension without the dot (``pdf``, ``docx``, …).
        content_hash: sha256 of the source file's bytes at ingest time.
        n_chunks: Chunks ingested (``0`` = no extractable text).
        ingested_at: When the document (last) landed in the stores.
        extraction_mix: Chunk count per extraction method (``text`` /
            ``ocr`` / ``ocr_fallback``).
    """

    doc_id: str
    file_name: str
    source: str
    relative_path: str | None = None
    file_type: str
    content_hash: str
    n_chunks: int
    ingested_at: datetime
    extraction_mix: dict[str, int]


class PreviewRect(BaseModel):
    """One highlight rectangle, normalized to the page (``[0, 1]``, top-left origin).

    Y-flipped from PDF coordinates server-side, so the client positions
    overlay divs with bare percentages and no coordinate math.

    Attributes:
        x0: Left edge.
        y0: Top edge.
        x1: Right edge (``> x0``).
        y1: Bottom edge (``> y0``).
    """

    x0: float
    y0: float
    x1: float
    y1: float


class PreviewLocateRequest(BaseModel):
    """Body of ``POST /api/documents/{doc_id}/preview/locate`` (ADR-010).

    Attributes:
        text: The chunk content to locate — both wire shapes (the live
            ``retrieval`` event and persisted ``message_sources`` snapshots)
            already deliver it to the client, so history previews work
            without any migration.
    """

    text: str = Field(min_length=1, max_length=20_000)


class PreviewLocateResponse(BaseModel):
    """Where a chunk's text lives in its source document (ADR-010).

    ``available=False`` + ``reason`` covers every degradable condition
    (``preview_disabled`` | ``unsupported_type`` | ``file_missing`` |
    ``file_changed`` | ``conversion_unavailable`` | ``conversion_failed`` |
    ``no_match``) — the GUI falls back to the full-text view on any of
    them, never a dead panel.

    Attributes:
        available: Whether a page was located (the fields below are set).
        reason: The degradable condition when ``available`` is false.
        page: Best-matching page, 1-based.
        page_count: Total pages in the document (also set on ``no_match``).
        rects: Highlight rectangles for the chunk's text on that page.
        coverage: The winning page's containment score in ``[0, 1]`` (also
            set on ``no_match`` — the score that stayed below the floor).
    """

    available: bool
    reason: str | None = None
    page: int | None = None
    page_count: int | None = None
    rects: list[PreviewRect] = []
    coverage: float | None = None


class UploadedFileOut(BaseModel):
    """Outcome for one file of a ``POST /api/documents`` upload.

    Attributes:
        file_name: The stored (sanitized) file name (rejections echo the
            client-supplied name/path they rejected).
        size_bytes: Bytes written (``0`` when rejected).
        stored: Whether the file landed in ``DOCS_PATH``.
        replaced: Whether an existing file at the same target was
            overwritten (a re-upload; the next ingest re-processes it under
            a new hash).
        reason: Rejection reason when ``stored`` is false
            (``extension_not_allowed`` | ``file_too_large`` |
            ``invalid_filename`` | ``invalid_path`` | ``path_too_deep`` |
            ``write_failed`` — the last is a server-side problem, escalated
            to a structured ``500`` when no file in the batch landed).
            Graph corpus uploads add ``unsupported_graph_source``: the file
            landed, no registered message source claimed it, and it was
            removed again (spec_graphrag §10.2). Both corpora refuse
            ``reserved_path``: a path under — or a flat file named — the
            reserved ``varagity-exports`` backup folder (ADR-019).
        relative_path: The stored path relative to ``DOCS_PATH`` when the
            upload declared one (folder uploads, spec_v3 §5.2); ``None``
            for flat uploads and rejections.
    """

    file_name: str
    size_bytes: int
    stored: bool
    replaced: bool = False
    reason: str | None = None
    relative_path: str | None = None


class UploadResponse(BaseModel):
    """Response of ``POST /api/documents``.

    Attributes:
        files: Per-file outcomes, in upload order.
    """

    files: list[UploadedFileOut]


class DocumentDeleteResponse(BaseModel):
    """Response of ``DELETE /api/documents/{doc_id}`` (spec_v2 §4.2).

    Also one entry of a bulk delete's ``deleted`` list.

    Attributes:
        doc_id: The deleted document.
        chunks_deleted: Chunks removed (the pgvector count; the
            Elasticsearch ``delete_by_query`` removes the same identity-
            addressed set).
        file_removed: Whether the source file was also deleted from
            ``DOCS_PATH`` (requested via ``?remove_file=true`` and only
            honored inside the corpus directory).
    """

    doc_id: str
    chunks_deleted: int
    file_removed: bool


class DocumentBulkDeleteRequest(BaseModel):
    """Body of ``POST /api/documents/delete`` (spec_v2 §4.2).

    Attributes:
        doc_ids: The documents to remove, at least one. Duplicates collapse
            and unknown ids are reported rather than fatal, so the corpus
            table's selection can be posted as-is.
    """

    model_config = ConfigDict(extra="forbid")

    doc_ids: list[str] = Field(min_length=1)


class DocumentBulkDeleteResponse(BaseModel):
    """Response of ``POST /api/documents/delete`` (spec_v2 §4.2).

    Attributes:
        deleted: Per-document outcomes, in requested order (duplicates
            collapsed) — the same shape a single delete returns.
        not_found: Requested ids that no longer had a ``documents`` row.
            Reported, never fatal: a concurrent delete (another tab, a
            reingest) must not fail the rest of the batch.
    """

    deleted: list[DocumentDeleteResponse]
    not_found: list[str]


class IngestStartRequest(BaseModel):
    """Body of ``POST /api/ingest``.

    Attributes:
        reingest: Delete each discovered document's previous ingest and
            re-process it (required after reingest-affecting setting
            changes — content hashes don't change, so unchanged files are
            otherwise skipped).
    """

    reingest: bool = False


class IngestSummaryOut(BaseModel):
    """The ingest run counters (mirrors the loader's ``IngestSummary``).

    Attributes:
        discovered: Files found in the corpus buckets.
        ingested: Files parsed, chunked, embedded, and stored this run.
        skipped: Unchanged files skipped via the idempotency check.
        no_text: Files with no extractable text.
        unsupported: Files whose bucket has no registered parser.
        failed: Files that raised during ingestion (run continued).
        chunks: Total chunks stored this run.
    """

    discovered: int
    ingested: int
    skipped: int
    no_text: int
    unsupported: int
    failed: int
    chunks: int


class IngestRunOut(BaseModel):
    """One ingest run's state (``POST /api/ingest`` + the status stream).

    Attributes:
        run_id: The run handle.
        state: ``running`` | ``completed`` | ``failed``.
        reingest: Whether the run re-processes unchanged files.
        started_at: When the run started.
        finished_at: When it reached a terminal state (``None`` while
            running).
        summary: The final counters (terminal states only; ``failed`` runs
            may carry ``None`` when the flow died before summarizing).
        error: The flow-level failure (``failed`` only; per-file failures
            ride in ``summary.failed`` and the ``log`` events instead).
    """

    run_id: str
    state: str
    reingest: bool
    started_at: datetime
    finished_at: datetime | None = None
    summary: IngestSummaryOut | None = None
    error: str | None = None


class IngestStatusEvent(BaseModel):
    """Payload of the ingest-status SSE ``status`` event.

    The stream's first frame (a snapshot on connect) and its last (the
    terminal state). ``run=None`` means no ingest has run in this API
    process — the stream closes immediately after.

    Attributes:
        run: The current (or last) run, if any.
    """

    run: IngestRunOut | None = None


class IngestProgressEvent(BaseModel):
    """Payload of the ingest-status SSE ``progress`` event.

    One frame per pipeline stage transition, mirroring the CLI's ``rich``
    display: ``discover`` (with ``total`` files), then per file ``parse`` →
    ``chunk`` → ``contextualize`` (with per-chunk ``current``/``total``
    ticks) → ``embed`` → ``store``, and a ``file_done`` frame carrying the
    file's outcome plus the run-level progress counters.

    Attributes:
        stage: ``discover`` | ``parse`` | ``chunk`` | ``contextualize`` |
            ``embed`` | ``store`` | ``file_done``.
        file: The file being processed (``None`` for ``discover``).
        outcome: ``file_done`` only — ``ingested`` | ``skipped`` |
            ``no_text`` | ``failed``.
        current: Intra-stage progress (contextualized chunks so far).
        total: Stage denominator (files for ``discover``, chunks for
            ``chunk``/``contextualize``, texts for ``embed``).
        files_done: Files finished so far (``file_done`` only).
        files_total: Files discovered (``file_done`` only).
    """

    stage: str
    file: str | None = None
    outcome: str | None = None
    current: int | None = None
    total: int | None = None
    files_done: int | None = None
    files_total: int | None = None


class IngestLogEvent(BaseModel):
    """Payload of the ingest-status SSE ``log`` event.

    Relayed ``varagity.ingest`` log records (the per-file outcome lines the
    terminal shows: skipped-unchanged, no-text, failure tracebacks' heads),
    so the browser progress view mirrors the CLI run.

    Attributes:
        level: The log level name (``INFO`` | ``WARNING`` | ``ERROR``).
        message: The formatted log message.
    """

    level: str
    message: str


class GraphParseSummary(BaseModel):
    """What the last build's scan found inside one graph source file.

    Attributes:
        messages: Recoverable messages parsed from the file.
        threads: Distinct conversations they belong to.
        first: Oldest message timestamp (``None`` for an empty parse).
        last: Newest message timestamp (``None`` for an empty parse).
    """

    messages: int
    threads: int
    first: datetime | None = None
    last: datetime | None = None


class GraphDocumentOut(BaseModel):
    """One file in the ``GET /api/graph/documents`` list (spec_graphrag §10.2).

    Unlike the chunk-RAG corpus list — which reports the ``documents``
    *table* — this is a directory listing: the graph's own record of what it
    indexed lives in the engine's workdir, and the tab's job is to show what
    has been dropped in. Non-source files (a contacts list, the ``-wal`` /
    ``-shm`` sidecars a ``chat.db`` needs) are listed too, with a ``None``
    ``doc_id``: they are on disk and the user put them there.

    Attributes:
        name: Base name of the file.
        relative_path: Its POSIX path relative to ``GRAPH_DOCS_PATH`` (the
            delete route's key).
        size_bytes: Size on disk.
        modified_at: The file's mtime.
        doc_id: The stable id a build derives for it (path relative to
            ``GRAPH_DOCS_PATH`` + byte hash), or ``None`` when no build has
            scanned this file yet — or when no registered message source
            claims it.
        parse: What the last scan parsed out of it, or ``None`` when no
            build has scanned it (parsing a multi-gigabyte database is a
            build's job, not a list request's).
    """

    name: str
    relative_path: str
    size_bytes: int
    modified_at: datetime
    doc_id: str | None = None
    parse: GraphParseSummary | None = None


class GraphUploadResponse(BaseModel):
    """Response of ``POST /api/graph/documents``.

    Attributes:
        files: Per-file outcomes, in upload order (the corpus upload's
            shape, plus its ``unsupported_graph_source`` rejection).
    """

    files: list[UploadedFileOut]


class GraphDocumentDeleteResponse(BaseModel):
    """Response of ``DELETE /api/graph/documents/{name}``.

    Attributes:
        relative_path: The removed file's path under ``GRAPH_DOCS_PATH``.
        graph_stale: Whether the graph is now flagged stale — it keeps the
            deleted file's messages until the next rebuild, and saying so is
            the honest alternative to silently diverging (stage-2 decision
            #16). ``False`` only when the flag could not be persisted.
    """

    relative_path: str
    graph_stale: bool


class GraphBuildRequest(BaseModel):
    """Body of ``POST /api/graph/build`` (spec_graphrag §5.2).

    Attributes:
        reingest: Wipe the engine's working directory and index from
            scratch. The **only** thing that clears the graph-stale flag
            (stage-2 decision #16) — and the only reason to pay a full
            backfill twice.
        message_limit: Index at most this many messages, newest first — the
            bounded escape hatch that makes a minutes-long spot check
            possible on an archive whose full build runs for days. A bounded
            build never prunes: its render is partial by construction, so
            documents it does not mention are kept, not deleted.
        since: Ignore messages older than this date (the other half of the
            bound; same no-prune rule).
    """

    model_config = ConfigDict(extra="forbid")

    reingest: bool = False
    message_limit: int | None = Field(default=None, ge=1)
    since: date | None = None


class GraphBuildSummaryOut(BaseModel):
    """The graph build's counters (terminal runs only).

    Attributes:
        files_scanned: Files found under ``GRAPH_DOCS_PATH``.
        files_parsed: Of those, files a registered message source claimed.
        files_failed: Files that raised while parsing (the run continued).
        messages_parsed: Messages recovered from every parsed file.
        messages_indexed: Messages handed to the engine after the bounds
            were applied (equal to ``messages_parsed`` for an unbounded
            build, before guid-merging collapses overlaps).
        messages_seen: What the engine reported after guid-merging the
            batches — the upsert grain.
        wall_clock_s: Seconds the engine spent indexing.
        resumed: Documents already in flight (or failed) when this run
            started — the work a killed build left behind and this one
            picked up.
        documents: The engine's document counts by status when the run
            finished.
        failures: Per-step failures the build caught and continued past.
    """

    files_scanned: int
    files_parsed: int
    files_failed: int
    messages_parsed: int
    messages_indexed: int
    messages_seen: int
    wall_clock_s: float
    resumed: int
    documents: dict[str, int] = {}
    failures: list[str] = []


class GraphBuildRunOut(BaseModel):
    """One graph build run's state (``POST /api/graph/build`` + its stream).

    Attributes:
        run_id: The run handle.
        state: ``running`` | ``completed`` | ``failed``.
        reingest: Whether the run wiped the working directory first.
        bounded: Whether ``message_limit``/``since`` narrowed the render (a
            bounded run deliberately skips the removal pass).
        message_limit: The requested message cap, if any.
        since: The requested date floor, if any.
        started_at: When the run started.
        finished_at: When it reached a terminal state (``None`` while
            running).
        summary: The final counters (terminal states only; a run that died
            before the engine returned carries ``None``).
        error: The run-level failure (``failed`` only; per-document failures
            ride in ``summary.failures`` and the document statuses).
    """

    run_id: str
    state: str
    reingest: bool
    bounded: bool
    message_limit: int | None = None
    since: date | None = None
    started_at: datetime
    finished_at: datetime | None = None
    summary: GraphBuildSummaryOut | None = None
    error: str | None = None


class GraphStatusOut(BaseModel):
    """Response of ``GET /api/graph/status`` — the graph tab's poll surface.

    Every size field is optional because "nothing has been built here yet"
    and "the engine would not say" are both real states, and reporting them
    as ``0`` would read like an empty graph (the honesty rule
    :class:`~varagity.graph.records.GraphStats` sets).

    Attributes:
        enabled: The ``GRAPH_ENABLED`` kill switch.
        stale: Whether a source file was deleted since the last rebuild.
        building: Whether a build is running in this API process.
        documents: The engine's document counts by status (its own
            vocabulary: ``pending``, ``processing``, ``processed``,
            ``failed``, …); empty when nothing has been indexed.
        entities: Entity count from the workdir's summary sidecar.
        relations: Relation count from the same.
        message_guids: Messages the workdir's manifest accounts for.
        workdir_files: Files in the engine's working directory that a
            backup would copy (ADR-019) — ``0`` when nothing has been built.
            The backup panel's "nothing built yet": the export route's own
            ``nothing_to_export`` rule, so the two can never disagree (an
            unopenable graph, or a first build killed before its summary,
            still has files to back up and to replace).
        last_build: The current (or last) build run in this API process.
    """

    enabled: bool
    stale: bool
    building: bool
    documents: dict[str, int] = {}
    entities: int | None = None
    relations: int | None = None
    message_guids: int | None = None
    workdir_files: int = 0
    last_build: GraphBuildRunOut | None = None


class GraphBuildStatusEvent(BaseModel):
    """Payload of the graph-build SSE ``status`` event.

    The stream's first frame (a snapshot on connect) and its last (the
    terminal state). ``run=None`` means no build has run in this API
    process — the stream closes immediately after.

    Attributes:
        run: The current (or last) run, if any.
    """

    run: GraphBuildRunOut | None = None


class GraphBuildProgressEvent(BaseModel):
    """Payload of the graph-build SSE ``progress`` event.

    Two phases, because a graph build has two very different clocks:
    ``scan``/``parse`` walk the corpus directory in seconds, then
    ``index``/``process`` hand the merged messages to the engine and sample
    its own document statuses for hours (the extraction pass — ADR-017's
    7.17 s/message).

    Attributes:
        stage: ``scan`` | ``parse`` | ``bound`` | ``reset`` | ``index`` |
            ``process``.
        file: The file being parsed (``None`` outside ``parse``).
        current: Intra-stage progress (files parsed so far; messages kept by
            ``bound``).
        total: Stage denominator (files found, messages parsed).
        docs_done: Documents the engine reports as processed (``process``).
        docs_total: Documents the engine holds in any status (``process``).
    """

    stage: str
    file: str | None = None
    current: int | None = None
    total: int | None = None
    docs_done: int | None = None
    docs_total: int | None = None


class GraphBuildLogEvent(BaseModel):
    """Payload of the graph-build SSE ``log`` event.

    Relayed ``varagity.graph`` log records (the parse summaries, the build
    diff's new/changed/unchanged counts, per-document failures), so the
    browser sees what the server log would show.

    Attributes:
        level: The log level name (``INFO`` | ``WARNING`` | ``ERROR``).
        message: The formatted log message.
    """

    level: str
    message: str


class GraphExportNodeOut(BaseModel):
    """One entity in the drawable graph slice (spec_graphrag §4.4).

    Attributes:
        id: The entity's canonical name — also the node's identity in the
            view and the key the entity-detail route takes.
        entity_type: The engine's type/category. **This is what the view
            colors and groups by**: LightRAG builds no community tier, so
            type is the honest clustering rather than a faked one (ADR-017).
            ``None`` for an untyped node.
        description: The engine's merged description of the entity.
        degree: How many of *this slice's* edges touch the node — the size
            channel in the view. A subgraph degree, not a whole-graph one:
            the export is capped, so the number describes the picture drawn.
    """

    id: str
    entity_type: str | None = None
    description: str | None = None
    degree: int = 0


class GraphExportEdgeOut(BaseModel):
    """One relation in the drawable graph slice (spec_graphrag §4.4).

    Attributes:
        id: Stable edge identity within the slice (``source-target``).
        source: Name of the edge's source entity.
        target: Name of the edge's target entity.
        label: Short relation label/keywords (``None`` when unlabelled).
        description: The engine's longer description of the relation.
    """

    id: str
    source: str
    target: str
    label: str | None = None
    description: str | None = None


class GraphExportOut(BaseModel):
    """Response of ``GET /api/graph/export`` — what the graph view draws.

    Attributes:
        nodes: The exported entities, engine order (degree-descending for a
            whole-graph export, so the cap keeps the most connected).
        edges: Every edge between exported nodes.
        truncated: Whether the cap hid nodes the graph actually holds. The
            view **must** surface this rather than implying it drew
            everything — an honest partial picture, per §4.4's scale ceiling.
    """

    nodes: list[GraphExportNodeOut] = []
    edges: list[GraphExportEdgeOut] = []
    truncated: bool = False


class GraphTranscriptRefOut(BaseModel):
    """One transcript day an entity was extracted from (the drill-down).

    The evidence panel's :class:`GraphTranscriptOut` without the retrieved
    text: this is a *pointer* into the corpus ("Bob was talked about on
    these days"), not a retrieval hit, so there is no excerpt to show.

    Attributes:
        doc_key: The transcript document key — the join back to the corpus.
        thread_name: Human-facing thread label, resolved through the
            workdir manifest (falling back to the key's own thread id).
        span: The document's day span (``YYYY-MM-DD`` or ``first..last``).
        message_count: Messages the manifest accounts for in that document
            (``0`` when the manifest does not know the key — never a claim
            that the day was empty).
    """

    doc_key: str
    thread_name: str
    span: str
    message_count: int = 0


class GraphEntityDetailOut(BaseModel):
    """Response of ``GET /api/graph/entities/{name}`` — the inspect panel.

    Attributes:
        entity: The entity itself, with the summary the engine merged from
            every mention.
        relations: Every edge touching it in a depth-1 slice, i.e. its
            immediate neighbourhood.
        sources: The transcript days it was extracted from — the drill-down
            from a name in the graph back to the conversations behind it.
            Empty when the engine recorded no document provenance.
    """

    entity: GraphExportNodeOut
    relations: list[GraphExportEdgeOut] = []
    sources: list[GraphTranscriptRefOut] = []


class BundleManifestOut(BundleManifest):
    """A backup bundle's ``bundle.json``, as the backups list reports it (ADR-019).

    The file format's own model (:class:`varagity.backup.bundle.BundleManifest`)
    on the wire unchanged — the panel shows what a bundle holds (``counts``)
    and what it was made under (the embedding model and dimension, a RAG
    bundle's ingest settings, a graph bundle's engine format, the stale
    flag) straight from the manifest.
    """


class BundleOut(BaseModel):
    """One bundle file in ``GET /api/backups/{corpus}`` (ADR-019).

    The verdict fields are the *cheap* check — the zip's directory and its
    manifest, never a hash (a restore hashes every member as it loads it,
    before anything takes effect). A bundle damaged inside an intact zip
    therefore lists as restorable until a restore fails on it; from then
    on, until its size or mtime changes, it lists as damaged (and a
    restore of it is refused up front).

    Attributes:
        name: The bundle's file name in the corpus's ``varagity-exports/``
            folder — the key the download and restore routes take.
        size_bytes: Its size on disk.
        modified_at: Its mtime (UTC).
        manifest: Its ``bundle.json``, or ``None`` when the file has none or
            it is unreadable — a zip copied into the folder by hand is
            listed, never hidden.
        restorable: Whether nothing the cheap check sees refuses a restore.
        reason: Why the bundle can't be restored (``None`` when it can): an
            unreadable manifest, another format version or corpus, another
            embedding model or dimension, a graph bundle another engine (or
            another major.minor version of this one) wrote, an unsafe or
            unexpected member, a member whose recorded size differs from the
            zip's, or a damage a restore already found.
        drift: The reingest-affecting settings the bundle's rows were made
            under that differ from this stack's — restoring it flags the
            corpus stale. Empty when they match (or there is no manifest).
    """

    name: str
    size_bytes: int
    modified_at: datetime
    manifest: BundleManifestOut | None = None
    restorable: bool
    reason: str | None
    drift: list[str]


class BackupRestoreRequest(BaseModel):
    """Body of ``POST /api/backups/{corpus}/restore`` (ADR-019).

    Attributes:
        name: The bundle to restore — a file name in the corpus's
            ``varagity-exports/`` folder, as the backups list reports it.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)


class BackupSummaryOut(BaseModel):
    """What a completed backup run did (terminal runs only).

    Attributes:
        counts: An export's: what the bundle holds — ``documents`` and
            ``chunks`` for a RAG bundle; ``thread_days``, ``messages`` and
            (when the graph reported them) ``entities`` and ``relations``
            for a graph bundle. A RAG restore's: what it wrote —
            ``documents``, ``chunks``, and ``bm25`` (the chunks the rebuilt
            index holds). A graph restore's: what the restored graph holds,
            by its bundle's counts.
        size_bytes: The bundle's size on disk.
        wall_clock_s: Seconds from the snapshot to the published bundle (an
            export), from validation to a searchable index (a RAG restore),
            or from validation to an open graph (a graph restore).
        stale: A restore's: whether it left the corpus flagged stale — for
            RAG, the bundle was stale at export or its rows were made under
            other ingest settings; for the graph, the bundle was stale at
            export. ``None`` for an export.
    """

    counts: dict[str, int]
    size_bytes: int
    wall_clock_s: float
    stale: bool | None = None


class BackupRunOut(BaseModel):
    """One backup run's state (``POST /api/backups/{corpus}/export`` or ``/restore``).

    Attributes:
        run_id: The run handle.
        corpus: The corpus being backed up or restored.
        operation: What the run does — ``export`` writes a new bundle,
            ``restore`` replaces the corpus with one.
        state: ``running`` | ``completed`` | ``failed``.
        bundle: An export's: the file it wrote (set once it is published —
            an export names nothing until its bundle is whole). A restore's:
            the bundle it restores, from the start.
        saved_to: Where an export's bundle landed, relative to the checkout
            (``docs/varagity-exports/<name>``, or
            ``graph-docs/varagity-exports/<name>`` for the graph) — the path
            "Copy path" copies, right in both host and compose mode.
            ``None`` for a restore.
        started_at: When the run started.
        finished_at: When it reached a terminal state (``None`` while
            running).
        error: The run-level failure (``failed`` only).
        summary: The final counters (``completed`` only).
    """

    run_id: str
    corpus: Literal["rag", "graph"]
    operation: Literal["export", "restore"]
    state: Literal["running", "completed", "failed"]
    bundle: str | None = None
    saved_to: str | None = None
    started_at: datetime
    finished_at: datetime | None = None
    error: str | None = None
    summary: BackupSummaryOut | None = None


class BackupStatusEvent(BaseModel):
    """Payload of the backup-status SSE ``status`` event.

    The stream's first frame (a snapshot on connect) and its last (the
    terminal state). ``run=None`` means no backup run has run for this
    corpus in this API process — the stream closes immediately after.

    Attributes:
        run: The current (or last) run, if any.
    """

    run: BackupRunOut | None = None


class BackupProgressEvent(BaseModel):
    """Payload of the backup-status SSE ``progress`` event.

    A RAG export walks ``snapshot`` (open one consistent read of the corpus)
    → ``documents`` → ``chunks`` (rows written, with ``current``/``total``) →
    ``finalize`` (the vector matrix, the manifest, the atomic rename). A
    graph export walks ``snapshot`` (take the graph's write lock, list its
    workdir) → ``pack`` (the workdir's files copied in, counted in **bytes**)
    → ``finalize``. A RAG restore walks ``validate`` (the bundle's verdict
    again) → ``load`` (the replacing transaction's binary COPY, chunks
    loaded so far) → ``index`` (the vector index rebuild and the commit —
    the restore takes effect) → ``bm25`` (the BM25 index refilled from the
    restored rows, chunks so far). A graph restore walks ``validate`` →
    ``extract`` (the bundle's files into a staging folder beside the
    workdir, counted in **bytes**) → ``swap`` (the session closed, the
    folders renamed) → ``open`` (the restored graph opened and checked).

    Attributes:
        stage: ``snapshot`` | ``documents`` | ``chunks`` | ``finalize`` (a
            RAG export), ``snapshot`` | ``pack`` | ``finalize`` (a graph
            export), ``validate`` | ``load`` | ``index`` | ``bm25`` (a RAG
            restore), or ``validate`` | ``extract`` | ``swap`` | ``open`` (a
            graph restore).
        current: Rows (``pack``, ``extract``: bytes) done so far in a counted
            stage.
        total: The stage's row (``pack``, ``extract``: byte) count.
    """

    stage: Literal[
        "snapshot",
        "documents",
        "chunks",
        "pack",
        "finalize",
        "validate",
        "load",
        "index",
        "bm25",
        "extract",
        "swap",
        "open",
    ]
    current: int | None = None
    total: int | None = None


class BackupLogEvent(BaseModel):
    """Payload of the backup-status SSE ``log`` event.

    Relayed ``varagity.backup`` log records (what was exported or restored,
    a swept partial, an embedding-model drift warning, a graph workdir entry
    the export had to skip, a graph restore undone because the restored
    graph would not open), so the panel shows what the server log would.

    Attributes:
        level: The log level name (``INFO`` | ``WARNING`` | ``ERROR``).
        message: The formatted log message.
    """

    level: str
    message: str


class EvalRunOut(BaseModel):
    """One saved eval run in ``GET /api/evals`` — a row of the ``/evals`` picker.

    Mirrors :class:`varagity.eval.runs.RunSummary` field for field: the
    route reads each file in ``data/eval/results/`` through
    :func:`varagity.eval.runs.list_runs` and returns what it found, so a run
    the evals saved a moment ago lists at once, and one caught half-written
    lists too (as ``unreadable``) instead of going missing.

    Attributes:
        name: The file's stem (``20261203T224004Z-cookbook``) — the run's id
            in the page's URL.
        kind: The document's own ``kind`` (``retrieval_matrix``,
            ``cookbook_retrieval``, ``chat_eval``, ``ocr_benchmark``,
            ``graph_eval``); ``unreadable`` when the file is not a JSON
            object the API can send (opening it answers
            ``422 eval_run_unreadable``), ``unknown`` when it is one that
            names no kind.
        timestamp: When the run was saved (UTC): the document's
            ``timestamp``, else the stamp in its name.
        corpus: What the run measured, when the file says: a cookbook run's
            dataset as ``repo@commit``, else the corpus path, else the
            conversation fixtures folder, else a graph run's corpus stem.
        n_queries: How many questions it asked: ``n_queries``, else a chat
            run's ``n_turns``, else an OCR run's ``n_scanned_queries``.
        chartable: Whether the page can chart it — a matrix or cookbook run
            whose every config carries its label and index group, and whose
            ``k_values`` hold a k the page reads: a finite number.
        size_bytes: The file's size.
    """

    name: str
    kind: str
    timestamp: datetime
    corpus: str | None
    n_queries: int | None
    chartable: bool
    size_bytes: int


class EvalRunResponse(BaseModel):
    """One saved eval run in ``GET /api/evals/{run}``: its list row and its file.

    The document is the run file as written, returned whole and typed no
    deeper than its top level, as ``MessageSourceOut.trace`` is: the file
    stays the source of truth, each eval kind has its own shape (and older
    files lack fields newer ones carry), and ``web/lib/evals.ts`` reads it
    the way the CLI's ``_show_*`` renderers do. A field a future eval adds
    reaches the page with no API change.

    Attributes:
        run: The run's summary — the same row ``GET /api/evals`` lists for
            it.
        document: The run file's JSON object, as written.
    """

    run: EvalRunOut
    document: dict[str, Any]
