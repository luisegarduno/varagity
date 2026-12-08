"""Eval routes: the saved runs behind the ``/evals`` page.

``GET /api/evals`` lists the runs the evals saved in ``data/eval/results/``,
newest first, and ``GET /api/evals/{run}`` returns one of them: its list row
and its file as written. The folder is the host's, seen by the container
through a read-only bind, so a run saved a moment ago lists without
rebuilding an image — and nothing here writes to it.

The handlers are synchronous thin adapters (FastAPI runs them in its
threadpool) over :mod:`varagity.eval.runs`, and read the folder on every
request, as the graph-source and backup listings do: a few dozen small
files, and no cache to go stale.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from varagity.api.deps import get_results_dir
from varagity.api.schemas import ErrorResponse, EvalRunOut, EvalRunResponse
from varagity.eval.runs import RunUnreadableError, list_runs, load_run, run_path, summarize_run

router = APIRouter(tags=["evals"])

ResultsDirDep = Annotated[Path, Depends(get_results_dir)]


@router.get("/api/evals")
def list_eval_runs(results_dir: ResultsDirDep) -> list[EvalRunOut]:
    """List every saved eval run, newest first.

    A file that is not a JSON object the API can send still lists, as kind
    ``unreadable`` and never chartable (a run caught half-written stays
    visible): exactly the runs ``GET /api/evals/{run}`` answers 422 for.
    Only files named like a run (``{YYYYMMDDTHHMMSSZ}-{tag}.json``) list
    at all.

    Args:
        results_dir: The folder the evals save their runs in.

    Returns:
        One entry per run, newest first (empty when the folder is missing).
    """
    return [EvalRunOut(**asdict(summary)) for summary in list_runs(results_dir)]


@router.get(
    "/api/evals/{run}",
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
def get_eval_run(run: str, results_dir: ResultsDirDep) -> EvalRunResponse:
    """Return one saved eval run: its list row and its file as written.

    The document comes back whole and uninterpreted — the run file is the
    source of truth, and the page reads it the way the CLI's renderers do.
    A name opens exactly when the list would show it
    (:func:`~varagity.eval.runs.run_path`).

    Args:
        run: The run's name (``20261203T224004Z-cookbook``), as the list
            gives it.
        results_dir: The folder the evals save their runs in.

    Returns:
        The run's summary (the row the list shows for it) and its document.

    Raises:
        HTTPException: ``404 eval_run_not_found`` for any name that is not a
            run saved in the folder — names not shaped like a run, and names
            or symlinks leading out of the folder, included;
            ``422 eval_run_unreadable`` when the run's file is there but is
            not a JSON object the API can send — a run caught half-written,
            damaged by hand, or holding text that isn't UTF-8 or nesting too
            deep (:func:`~varagity.eval.runs.load_run`) — the runs the list
            shows as ``unreadable``.
    """
    path = run_path(results_dir, run)
    if path is None:
        raise _run_not_found(run, results_dir)
    try:
        size_bytes = path.stat().st_size
        document = load_run(path)
    except FileNotFoundError as error:  # removed since run_path found it
        raise _run_not_found(run, results_dir) from error
    except RunUnreadableError as error:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "eval_run_unreadable",
                "message": f"Eval run {run!r} can't be read: its file is not a JSON object "
                "the API can send (a run caught half-written, damaged by hand, "
                "or holding text that isn't UTF-8 or nesting too deep)",
            },
        ) from error
    summary = summarize_run(run, document, size_bytes=size_bytes)
    return EvalRunResponse(run=EvalRunOut(**asdict(summary)), document=document)


def _run_not_found(run: str, results_dir: Path) -> HTTPException:
    """Build the ``404 eval_run_not_found`` for a name that opens no run.

    Args:
        run: The requested name.
        results_dir: The folder it was looked for in.

    Returns:
        The exception to raise.
    """
    return HTTPException(
        status_code=404,
        detail={
            "code": "eval_run_not_found",
            "message": f"No eval run named {run!r} in {results_dir.as_posix()}/",
        },
    )
