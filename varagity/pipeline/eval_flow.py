"""Prefect evaluation flows: tracked runs of the spec §16 harness.

Thin ``@flow`` shells over :func:`varagity.eval.evaluate.run_matrix`,
:func:`varagity.eval.evaluate.run_chat_eval`,
:func:`varagity.eval.ocr_benchmark.run_ocr_benchmark` and
:func:`varagity.eval.graph_eval.run_graph_eval`, passing the tracked
:func:`~varagity.pipeline.ingest_flow.ingest_flow` through the harness's
ingest seam — every eval ingest (one per index and one per further swept
chunker for the matrix, one each for the chat eval and per OCR engine) is
a subflow with per-stage task runs at the Prefect UI, and the eval run
itself is one flow run. The graph
bake-off has no ingest seam to thread: graph engines self-store, so its
flow is a pure tracking shell.

:func:`varagity.eval.cookbook.run_cookbook_eval` gets the seam one level
down. Its dataset is already chunked, so it has no ingest flow to hand
over; it takes the ingest's task-wrapped stages
(:data:`~varagity.pipeline.ingest_flow.TASK_STAGES`) instead, and each
document's embed and store calls are task runs of the eval flow run itself.
So is each document's blurb fill, through
:func:`fill_document_blurbs_task`, the one task defined here.

Like the other flows, parameter validation is off (duck-typed internals)
and the measurement work carries no Prefect-level retries: an unreachable
GPU service or Docker daemon should fail the run loudly, not back off —
the clients already retry transient HTTP failures internally. The
cookbook's blurb fill is generation, not measurement, and it does carry
retries: three, 15, 30 and 60 s after each failure, so they outlast a
llama.cpp model load (the ingest's model tasks wait 2 s, then 4 s). A fill
takes hours, and a retry loses none of it, because it starts at the first
chunk the cache file still lacks.
"""

from collections.abc import Sequence
from typing import Any

from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from prefect.logging import get_run_logger

from varagity.eval.blurbs import BlurbCache
from varagity.eval.cookbook import CookbookDocument, fill_document_blurbs, run_cookbook_eval
from varagity.eval.evaluate import run_chat_eval, run_matrix
from varagity.eval.graph_eval import run_graph_eval
from varagity.eval.ocr_benchmark import run_ocr_benchmark
from varagity.models.llm import LLMClient
from varagity.pipeline.ingest_flow import TASK_STAGES, ingest_flow


@task(
    name="fill_document_blurbs",
    retries=3,
    retry_delay_seconds=[15, 30, 60],
    cache_policy=NO_CACHE,
)
def fill_document_blurbs_task(
    document: CookbookDocument,
    cache: BlurbCache,
    llm: LLMClient,
    *,
    verbose: int | None = None,
) -> int:
    """Task wrapper over one cookbook document's blurb fill.

    Retried three times, 15, 30 and 60 s after each failure, as a second
    layer over the LLM client's own retries: it re-runs the document after
    the client has given up, as when llama.cpp restarts in the middle of a
    fill. The client gives up within about 3.5 s, and a model load takes
    about 30 s: the waits, 105 s in all, outlast one with margin. The
    ingest's model tasks wait 2 s, then 4 s, which would spend every
    attempt inside one load. A fit
    that gets no served token count fails its attempt the same way, since
    the fill refuses the byte cut it would otherwise fall back to. Every
    blurb is in the cache file as soon as it is generated, so the retry
    generates only what is still missing. A server that comes back with
    another model fails every attempt at that model's first blurb, which
    is never written (:func:`~varagity.eval.cookbook.fill_document_blurbs`
    checks the served model after each generation).

    Args:
        document: The document to fill.
        cache: The blurb cache to read and append to.
        llm: The chat client that writes the blurbs.
        verbose: Console verbosity (0–2); defaults to
            ``settings.DEFAULT_VERBOSE``.

    Returns:
        The number of blurbs this attempt generated.
    """
    generated = fill_document_blurbs(document, cache, llm, verbose=verbose)
    get_run_logger().info("situated %d chunk(s) of %s", generated, document.label)
    return generated


@flow(name="eval-matrix", validate_parameters=False)
def eval_flow(verbose: int | None = None) -> dict[str, Any]:
    """Run the retrieval matrix and the chunker sweep as a tracked flow run.

    Args:
        verbose: Console verbosity (0–2); defaults to
            ``settings.DEFAULT_VERBOSE``.

    Returns:
        The results document (see
        :func:`varagity.eval.evaluate.run_matrix`).
    """
    return run_matrix(ingest=ingest_flow, verbose=verbose)


@flow(name="eval-chat", validate_parameters=False)
def chat_eval_flow(verbose: int | None = None) -> dict[str, Any]:
    """Run the multi-turn chat-engine eval as a tracked flow run.

    Args:
        verbose: Console verbosity (0–2); defaults to
            ``settings.DEFAULT_VERBOSE``.

    Returns:
        The results document (see
        :func:`varagity.eval.evaluate.run_chat_eval`).
    """
    return run_chat_eval(ingest=ingest_flow, verbose=verbose)


@flow(name="eval-cookbook", validate_parameters=False)
def cookbook_eval_flow(verbose: int | None = None) -> dict[str, Any]:
    """Run the cookbook retrieval eval as a tracked flow run.

    Each document that still needs blurbs is a ``fill_document_blurbs``
    task run, and each document's embed and store, on each index, an
    ``embed_chunks`` and a ``store_chunks`` one.

    Args:
        verbose: Console verbosity (0–2); defaults to
            ``settings.DEFAULT_VERBOSE``.

    Returns:
        The results document (see
        :func:`varagity.eval.cookbook.run_cookbook_eval`).
    """
    return run_cookbook_eval(
        stages=TASK_STAGES, fill_document=fill_document_blurbs_task, verbose=verbose
    )


@flow(name="eval-graph", validate_parameters=False)
def graph_eval_flow(
    profile: str = "smoke",
    engines: Sequence[str] | None = None,
    mode: str | None = None,
    skip_build: bool = False,
    message_target: int | None = None,
    verbose: int | None = None,
) -> dict[str, Any]:
    """Run the graph bake-off as a tracked flow run (spec_graphrag §12).

    Args:
        profile: Fixture corpus profile (``smoke`` or ``full``).
        engines: Engine names to run; ``None`` runs every registered engine.
        mode: Engine query mode override for every question.
        skip_build: Reuse the existing corpus and working directories
            instead of re-indexing.
        message_target: Cap the corpus at this many messages instead of the
            profile's own size (a capped run gets its own corpus and working
            directories); ``None`` uses the profile's size.
        verbose: Console verbosity (0–2); defaults to
            ``settings.DEFAULT_VERBOSE``.

    Returns:
        The results document (see
        :func:`varagity.eval.graph_eval.run_graph_eval`).
    """
    return run_graph_eval(
        profile=profile,
        engines=engines,
        mode=mode,
        skip_build=skip_build,
        message_target=message_target,
        verbose=verbose,
    )


@flow(name="eval-ocr", validate_parameters=False)
def ocr_benchmark_flow(verbose: int | None = None) -> dict[str, Any]:
    """Run the OCR engine benchmark as a tracked flow run.

    Args:
        verbose: Console verbosity (0–2); defaults to
            ``settings.DEFAULT_VERBOSE``.

    Returns:
        The results document (see
        :func:`varagity.eval.ocr_benchmark.run_ocr_benchmark`).
    """
    return run_ocr_benchmark(ingest=ingest_flow, verbose=verbose)
