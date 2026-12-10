"""Rich-rendered console helpers backing the ``verbose=`` parameter convention.

Console output is the first of Varagity's three output channels; stdlib
``logging`` (configured only in ``varagity.logging_setup``) and Prefect run
logs are the other two. It has three levels:

* ``0`` — off: render nothing.
* ``1`` — low: names and counts.
* ``2`` — high: full metadata, rich panels.

All rendering lives here as ``v_<name>`` helpers (e.g. ``v_discover``,
``v_chunk``, ``v_retrieve``), keeping presentation out of business logic;
each renders nothing at level ``0``.
"""

from typing import TYPE_CHECKING

from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.text import Text

if TYPE_CHECKING:  # imported for annotations only — avoids a runtime cycle
    from collections.abc import Sequence

    from langchain_core.documents import Document

    from varagity.ingest.discovery import Buckets
    from varagity.stores.records import RetrievalTrace, RetrievedChunk

VERBOSE_LEVELS: tuple[int, ...] = (0, 1, 2)

console = Console()


def check_verbose(verbose: int) -> int:
    """Validate a ``verbose`` level: 0 (off), 1 (low) or 2 (high).

    Called where a ``verbose`` level enters, so an invalid level fails fast
    instead of silently rendering nothing. A ``verbose`` of ``None``, where a
    function allows one, means ``settings.DEFAULT_VERBOSE``.

    Raises:
        ValueError: If ``verbose`` is not one of ``VERBOSE_LEVELS``.
    """
    if verbose not in VERBOSE_LEVELS:
        raise ValueError(
            f"verbose must be one of {VERBOSE_LEVELS} (0=off, 1=low, 2=high); got {verbose!r}"
        )
    return verbose


def v_discover(buckets: "Buckets", verbose: int) -> None:
    """Render discovery results (for ``varagity.ingest.discovery.discover_documents``)."""
    check_verbose(verbose)
    if verbose == 0:
        return
    counts = ", ".join(
        f"{len(paths)} {name.replace('_', '-')}" for name, paths in buckets.by_bucket()
    )
    console.print(f"[bold]Discovered[/] {buckets.total} document(s) ({counts})")
    if verbose == 2:
        for bucket_name, paths in buckets.by_bucket():
            for path in paths:
                console.print(f"  [dim]{bucket_name}[/dim] {path}")


def trace_badges(trace: "RetrievalTrace") -> str:
    """Format a retrieval trace as one-line rank badges.

    The terminal counterpart of the provenance panel's ``RankBadges``:
    ``sem #1 · bm25 #3 · fused 0.94 · rerank +2``. An arm that never
    surfaced the chunk shows ``—``; the rerank badge appears only when the
    rerank stage ran.
    """
    semantic = f"sem #{trace.semantic_rank}" if trace.semantic_rank is not None else "sem —"
    bm25 = f"bm25 #{trace.bm25_rank}" if trace.bm25_rank is not None else "bm25 —"
    parts = [semantic, bm25, f"fused {trace.fused_score:.2f}"]
    if trace.rerank_delta is not None:
        parts.append(f"rerank {trace.rerank_delta:+d}")
    return " · ".join(parts)


def v_retrieve(chunks: "Sequence[RetrievedChunk]", verbose: int) -> None:
    """Render retrieval results (for a retriever's ``retrieve``)."""
    check_verbose(verbose)
    if verbose == 0:
        return
    console.print(f"[bold]Retrieved[/] {len(chunks)} chunk(s)")
    if verbose == 2:
        for rank, chunk in enumerate(chunks, start=1):
            source = str(chunk.metadata.get("source", "<unknown>"))
            page = chunk.metadata.get("page")
            renderables: list[RenderableType] = []
            if chunk.trace is not None:
                renderables.append(Text(trace_badges(chunk.trace), style="bold dim"))
            if chunk.context:
                renderables.append(Panel(Text(chunk.context), title="context", style="dim"))
            renderables.append(Text(chunk.content))
            body: RenderableType = renderables[0] if len(renderables) == 1 else Group(*renderables)
            console.print(
                Panel(
                    body,
                    title=f"match {rank} · score {chunk.score:.4f} · {chunk.chunk_id}",
                    subtitle=source if page is None else f"{source} · page {page}",
                    subtitle_align="left",
                )
            )


def v_condensed(original: str, condensed: str, verbose: int) -> None:
    """Render the condensed search query (for ``CondenseContextEngine.prepare``).

    The terminal counterpart of the evidence panel's "Searched for: …" line:
    whenever retrieval ran on something other than the user's words, the
    rewrite is shown rather than silently applied.
    """
    check_verbose(verbose)
    if verbose == 0:
        return
    if verbose == 1:
        console.print(Text.assemble(("Searching with ", "bold"), (condensed, "italic")))
        return
    console.print(
        Panel(
            Text(condensed, style="italic"),
            title="condensed search query",
            subtitle=f"asked: {original}",
            subtitle_align="left",
            style="dim",
        )
    )


def v_hyde(query: str, passage: str, verbose: int) -> None:
    """Render the hypothetical passage (for ``HydeRetriever``, ADR-016).

    The ``v_condensed`` counterpart for the HyDE stage: whenever the
    dense arm is about to search with generated text rather than the
    user's words, the substitution is shown rather than silently applied.
    """
    check_verbose(verbose)
    if verbose == 0:
        return
    if verbose == 1:
        head = passage if len(passage) <= 80 else passage[:79] + "…"
        notice = ("Dense arm searching with hypothetical passage ", "bold")
        console.print(Text.assemble(notice, (head, "italic")))
        return
    console.print(
        Panel(
            Text(passage, style="italic"),
            title="HyDE hypothetical passage",
            subtitle=f"query: {query}",
            subtitle_align="left",
            style="dim",
        )
    )


def v_situate_context(chunk_text: str, context: str, verbose: int) -> None:
    """Render one situating blurb (for ``varagity.context.contextual.situate_context``).

    Level 1 stays quiet — the loader's contextualization sub-progress bar is
    the per-chunk signal there; level 2 shows each blurb next to a snippet of
    the chunk it situates.
    """
    check_verbose(verbose)
    if verbose < 2:
        return
    snippet = " ".join(chunk_text.split())
    if len(snippet) > 70:
        snippet = snippet[:69] + "…"
    console.print(
        Panel(
            Text(context) if context else Text("<empty blurb>", style="italic red"),
            title="context blurb",
            subtitle=f"chunk: {snippet}",
            subtitle_align="left",
            style="dim",
        )
    )


def v_chunk(chunks: "Sequence[Document]", verbose: int) -> None:
    """Render chunking results (for a chunking strategy's ``split``)."""
    check_verbose(verbose)
    if verbose == 0 or not chunks:
        return
    file_name = chunks[0].metadata.get("file_name", "<unknown>")
    console.print(f"[bold]{file_name}[/] → {len(chunks)} chunk(s)")
    if verbose == 2:
        for chunk in chunks:
            meta = ", ".join(f"{key}={value}" for key, value in sorted(chunk.metadata.items()))
            console.print(
                Panel(
                    Text(chunk.page_content),
                    title=f"chunk {chunk.metadata.get('chunk_index', '?')}",
                    subtitle=meta,
                    subtitle_align="left",
                )
            )
