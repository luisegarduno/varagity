"""Graph-engine protocol and registry.

Each engine module defines one adapter decorated with ``@register("name")``;
callers resolve one by name from ``varagity.config.Settings.GRAPH_ENGINE``
via ``get_graph_engine``. ADR-017 chose ``lightrag`` and the losing
bake-off adapters were deleted; **the seam is what stays**, so the decision
remains benchmark-revisitable.

The family is split in two on purpose:

* ``GraphEngine`` is the registered singleton — stateless, zero-arg
  constructible, and cheap to import (adapters import their heavy engine libs
  *inside* ``GraphEngine.session``).
* ``GraphSession`` holds every piece of per-run state — the engine
  handle, its working directory, its event loop, the transcript→guid index —
  behind a context manager, because teardown is not optional.

``GraphSession.build`` takes a **sequence of batches and upserts at
message grain**: adapters guid-merge across source files
(``varagity.graph.render.merge_batches``) before rendering, so an
overlapping ``chat.db`` upload or a re-export of a grown database never
duplicates a message. A second ``build`` call with an overlapping batch must
not duplicate either, and — the harder half — a *changed* document must not
be silently kept: the shipped adapter diffs rendered content hashes against
``varagity.graph.manifest`` and deletes before re-inserting.

The rest of the protocol is what an application needs beyond a benchmark:
``GraphSession.resume`` to finish a killed build,
``GraphSession.retrieve`` to feed a *streamed* answer the app writes
itself, ``GraphSession.export`` to draw the graph,
``GraphSession.delete_documents`` to retract sources, and
``GraphSession.document_statuses`` to report progress.
"""

from collections.abc import Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Protocol, runtime_checkable

from varagity.graph.records import (
    BuildReport,
    EngineFormat,
    GraphAnswer,
    GraphExport,
    GraphRetrieval,
    GraphStats,
)
from varagity.graph.sources.base import MessageBatch
from varagity.registry import Registry


class GraphSession(Protocol):
    """One engine's open working session over one working directory.

    Sessions are handed out by ``GraphEngine.session`` and are valid only
    inside its ``with`` block.
    """

    def build(
        self,
        batches: Sequence[MessageBatch],
        *,
        verbose: int = 0,
        prune_removed: bool = True,
    ) -> BuildReport:
        """Index (or re-index) messages into the graph — an upsert, not an append.

        Re-callable by design: a build killed halfway through resumes by
        being called again, and one over an unchanged corpus costs no
        extraction at all. Failures the adapter catches are reported in the
        result, and the build continues past them.

        Args:
            batches: Parsed source files. Messages are guid-merged across
                them before rendering, so overlapping exports of the same
                conversation collapse to one message stream.
            prune_removed: Whether ``batches`` render the **whole** corpus,
                making a document the graph holds but the render omits a
                deleted source. A bounded build (message cap, date floor)
                passes ``False``: its render is partial on purpose, so only
                removed keys whose every recorded message the render
                re-indexes under new spans (re-span casualties of the greedy
                day-span packing) may be pruned on its behalf.
        """
        ...

    def resume(self, *, verbose: int = 0) -> BuildReport:
        """Finish whatever a killed build left in flight, without re-rendering.

        The report's ``messages_seen`` describes the corpus already indexed,
        not a fresh hand-off.
        """
        ...

    def retrieve(
        self, question: str, *, mode: str | None = None, verbose: int = 0
    ) -> GraphRetrieval:
        """Find the evidence for one question, writing no answer at all.

        The shipped query path's first half (the retrieval-only design): the
        app streams its own grounded answer over what this
        returns, so an engine must be able to retrieve *without* spending its
        own answer call. ``query`` is this composed with an answer stage,
        which is what keeps the harness measuring the shipped diet. Empty
        when the engine could not retrieve: a graph turn degrades to "no
        facts", it does not raise.

        Args:
            question: The search query, verbatim — already condensed by the
                chat engine when the turn needed it (the answer prompt still
                gets the user's own words).
            mode: Engine query mode; ``None`` uses the adapter's primary.
        """
        ...

    def query(self, question: str, *, mode: str | None = None, verbose: int = 0) -> GraphAnswer:
        """Answer one question from the graph, recording the mode actually used.

        Args:
            question: The user's question, verbatim (golden ``kind`` metadata
                is never shown to an engine).
            mode: Engine query mode; ``None`` uses the adapter's primary mode
                (``eval graph --mode`` overrides it for extra passes).
        """
        ...

    def stats(self) -> GraphStats:
        """Report the current graph size, as far as the engine will say.

        Each count is ``None`` where the engine exposes no way to ask. The
        ``eval graph`` incremental re-index check reads this before and
        after a delta build.
        """
        ...

    def document_statuses(self) -> dict[str, int]:
        """Count the engine's documents by processing status, in the engine's own vocabulary.

        Empty when the engine would not say, which a progress reader must
        treat as "no news", never as "zero documents".
        """
        ...

    def export(
        self,
        label: str = "*",
        *,
        max_depth: int = 3,
        max_nodes: int = 5000,
    ) -> GraphExport:
        """Read a renderable slice of the graph (empty when the graph cannot be read).

        Args:
            label: Entity name to centre the slice on; ``"*"`` takes the whole
                graph, ordered so the cap keeps the most connected nodes.
            max_nodes: Node cap; the engine may clamp it further and says so
                through ``varagity.graph.records.GraphExport.truncated``.
        """
        ...

    def delete_documents(self, doc_keys: Sequence[str]) -> int:
        """Remove documents, and whatever the graph derived from them.

        Returns how many deletions the engine accepted.
        """
        ...


@runtime_checkable
class GraphEngine(Protocol):
    """Opens working sessions against a graph engine.

    It also names the format its working-directory files are in
    (``storage_format``), which is what lets a graph backup refuse a
    bundle another engine version wrote rather than hand it the wrong files.
    ``runtime_checkable`` so the registry tests can ``isinstance``-check an
    adapter against it.
    """

    def session(self, workdir: Path) -> AbstractContextManager[GraphSession]:
        """Open a session whose state lives under ``workdir``.

        Engines self-store: every byte an engine writes — graph, vectors,
        KV, caches — belongs under ``workdir`` (created if absent), so wiping
        it is a clean slate and no compose service is involved. Exiting the
        context tears down whatever the engine started (subprocesses, event
        loops, stores).
        """
        ...

    def carry_over(self, workdir: Path) -> dict[str, str]:
        """Pick what a rebuild may start from, as file name → content.

        Called with no session open, just before everything under ``workdir``
        is deleted; the files it names are then written back. That is for work
        only the same input could repeat, the LLM's replies above all, and
        never for anything that describes the graph being thrown away.
        """
        ...

    def storage_format(self) -> EngineFormat:
        """Name the format this engine's working-directory files are in.

        What a graph backup records beside the workdir it copies, and what a
        restore holds a bundle to — the files are only as portable as the
        engine version that wrote them. Must stay **import-light**, like the
        rest of the registered surface: read the installed version from
        package metadata, never by importing the engine library.
        """
        ...


GRAPH_ENGINE_REGISTRY: Registry[GraphEngine] = Registry("graph engine")
register = GRAPH_ENGINE_REGISTRY.register
get_graph_engine = GRAPH_ENGINE_REGISTRY.lookup
