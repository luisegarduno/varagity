"""Engine-independent graph records.

Every adapter normalizes its engine's native payloads into these models —
which is what let the ADR-017 bake-off score three very different engines
through one shape, and what keeps the seam benchmark-revisitable now that
one of them won. They are pydantic (not dataclasses) because they go on the
wire (graph evidence in the SSE stream, the graph-export endpoint) and into
persisted eval results.

Two deliberate honesty rules run through the models:

* **Optional counts mean "the engine cannot report this"**, not zero —
  ``GraphStats`` fields are ``None`` when an engine exposes no way to ask.
* **``GraphEvidence.raw`` keeps the engine-native payload** so an autopsy
  can look at what an adapter *couldn't* map, rather than at a silently
  lossy projection.
"""

from typing import Any

from pydantic import BaseModel


class GraphEntity(BaseModel):
    """One node the engine surfaced as evidence for an answer.

    Attributes:
        type: The engine's entity type/category (``None`` when the engine
            does not type its nodes).
        summary: The engine's description of the entity (``None`` when it
            surfaces bare names).
    """

    name: str
    type: str | None = None
    summary: str | None = None


class GraphRelation(BaseModel):
    """One edge the engine surfaced as evidence for an answer.

    Attributes:
        description: The engine's longer description of the relation — the
            *fact* our synthesis grounds on (``varagity.graph.answer.facts_block``).
    """

    source: str
    target: str
    label: str | None = None
    description: str | None = None


class GraphCommunity(BaseModel):
    """One community (cluster) summary the engine surfaced.

    Only an engine with a community tier ever populates this, and the
    shipped one has none (LightRAG builds no community layer at all, which
    is why the graph view clusters by ``entity_type`` instead). The model
    stays because the seam does: an engine that *does* summarize clusters
    slots in without a record change.
    """

    id: str
    title: str | None = None
    summary: str


class TranscriptExcerpt(BaseModel):
    """One retrieved transcript passage, normalized across engines.

    The document-grain unit of graph evidence: the engine retrieves *text*
    alongside its entities and relations, and that text is what a grounded
    answer is actually written from — the shipped query path grounds on the
    full retrieval payload, so the ``eval graph`` gate measures the same
    diet.

    Grain is the transcript day-span, not the message: that is what the
    engine can honestly attribute, which is why ``message_guids`` is a
    *span* of guids rather than one.

    Attributes:
        doc_key: The ``varagity.graph.render.TranscriptDoc.doc_key``
            the passage came from — the join key back to the corpus.
        thread_name: Human-facing thread label, for the answer's citation —
            resolved from the workdir manifest when it knows the key, so a
            chunk-grain hit carries the same label as a doc-grain hit of the
            same document (falls back to the passage's transcript header,
            then to the thread id).
        span: The document's day span (``YYYY-MM-DD`` or ``first..last``),
            parsed from the key.
        message_guids: Per-message provenance for the passage's document, or
            ``[]`` when the workdir manifest does not know the key.
    """

    doc_key: str
    thread_name: str
    span: str
    text: str
    message_guids: list[str] = []


class GraphEvidence(BaseModel):
    """What the engine retrieved to support one answer.

    Attributes:
        message_guids: Source-message provenance — ``[]`` when the engine
            surfaced nothing mappable back to a message. Empty is a
            *result*, not a failure: provenance recall is scored ``None``
            for such engines rather than 0.
        raw: The engine-native payload the mapping was derived from, verbatim
            (``None`` when the engine returned nothing structured).
    """

    entities: list[GraphEntity] = []
    relations: list[GraphRelation] = []
    communities: list[GraphCommunity] = []
    message_guids: list[str] = []
    raw: dict[str, Any] | None = None


class GraphRetrieval(BaseModel):
    """What one graph retrieval found, before any answer is written.

    The unit the retrieval-only design turns on: the engine finds
    entities, relations, and transcript passages, and *this repo* writes the
    answer over them — non-streaming for the harness
    (``varagity.graph.answer.synthesize``), streamed for a chat turn
    (``varagity.pipeline.graph_flow.graph_query_stream_flow``). Both
    paths therefore ground on the same payload, which is what keeps the
    ``eval graph`` harness a regression guard for the shipped query path.

    Attributes:
        excerpts: The retrieved transcript passages, in the engine's own
            relevance order.
        mode: The engine query mode that produced it, as the caller named it
            (a ``+synthesis`` suffix included — it records what ran).
    """

    evidence: GraphEvidence
    excerpts: list[TranscriptExcerpt] = []
    mode: str


class GraphAnswer(BaseModel):
    """One engine's answer to one question, with its evidence.

    Attributes:
        answer: The generated answer text, ``<think>``-stripped. On a
            ``+synthesis`` mode it is ``varagity.graph.answer``'s
            grounded answer over the retrieval (the shipped design); on an
            unsuffixed mode it is the engine's own answer pipeline, kept so
            the bake-off's numbers stay reproducible.
        mode: The engine query mode actually used (an ``eval graph --mode``
            pass is recorded under its own mode name).
        latency_s: Wall-clock seconds for the whole query, retrieval and
            generation together.
    """

    answer: str
    evidence: GraphEvidence
    mode: str
    latency_s: float


class BuildReport(BaseModel):
    """What one ``varagity.graph.base.GraphSession.build`` call did.

    Attributes:
        messages_seen: Messages handed to the engine after guid-merging the
            batches (the upsert grain — a second build over an overlapping
            batch sees the union, not the sum).
        failures: Human-readable failures the adapter caught and continued
            past (a rejected document, an extraction call that never
            returned). Empty means a clean build; the count is data the
            ``eval graph`` harness reports, so failures are collected rather
            than raised.
    """

    messages_seen: int
    wall_clock_s: float
    failures: list[str] = []


class GraphExportNode(BaseModel):
    """One entity in a graph export, flattened for the wire.

    Attributes:
        id: The entity's canonical name — LightRAG's node id *is* the name.
        entity_type: The engine's type/category, which is what the view
            colors and clusters by (LightRAG builds no community tier, so
            type is the honest grouping).
        degree: How many of **this export's** edges touch the node. It is a
            subgraph degree, not a whole-graph one: an export is capped and
            degree-ordered, so the number describes the picture being drawn.
        doc_keys: The transcript documents the entity was extracted from —
            the drill-down join back to the corpus (a name in the graph view
            resolves to the days it was said on, resolved through
            ``varagity.graph.manifest``). Empty when the engine does not
            record document provenance on its nodes. Deliberately *not* on
            the export wire schema: a whole-graph export would carry tens of
            keys per node for a picture that draws none of them, so only the
            entity-detail route projects it.
    """

    id: str
    entity_type: str | None = None
    description: str | None = None
    degree: int = 0
    doc_keys: list[str] = []


class GraphExportEdge(BaseModel):
    """One relation in a graph export, flattened for the wire.

    Attributes:
        id: Stable edge identity within the export (``source-target``).
    """

    id: str
    source: str
    target: str
    label: str | None = None
    description: str | None = None


class GraphExport(BaseModel):
    """A renderable slice of the whole graph.

    Attributes:
        nodes: The exported entities, engine order (degree-descending for a
            whole-graph export).
        truncated: Whether the cap hid nodes the graph actually holds — the
            honesty flag the view must surface rather than silently
            pretending it drew everything.
    """

    nodes: list[GraphExportNode] = []
    edges: list[GraphExportEdge] = []
    truncated: bool = False


class GraphStats(BaseModel):
    """Size of the graph an engine holds, as far as it will say.

    Every field is optional because "the engine exposes no count API" is a
    real and reportable state — the incremental re-index check reads these
    before and after a delta build, and a ``None`` there is honest data
    rather than a zero that reads like an empty graph. ``communities`` is
    ``None`` for an engine with no community layer at all.
    """

    entities: int | None = None
    relations: int | None = None
    communities: int | None = None


class EngineFormat(BaseModel):
    """Which engine wrote a graph's working directory, in which version of its files.

    A graph backup is the workdir verbatim, so it is only as portable as
    the engine's on-disk format: a bundle records this beside its files, and
    a restore holds it to the running engine's.

    Attributes:
        name: The engine's registry name, which also names its working
            directory (``lightrag``).
        package: The distribution whose code reads and writes the files
            (``lightrag-hku``).
    """

    name: str
    package: str
    version: str
