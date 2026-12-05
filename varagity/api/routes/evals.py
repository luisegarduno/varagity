"""Eval routes: the saved runs behind the ``/evals`` page.

``GET /api/evals`` lists the runs the evals saved in ``data/eval/results/``,
newest first. The folder is the host's, seen by the container through a
read-only bind, so a run saved a moment ago lists without rebuilding an
image — and nothing here writes to it.

The handler is a synchronous thin adapter (FastAPI runs it in its
threadpool) over :mod:`varagity.eval.runs`, and reads the folder on every
request, as the graph-source and backup listings do: a few dozen small
files, and no cache to go stale.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends

from varagity.api.deps import get_results_dir
from varagity.api.schemas import EvalRunOut
from varagity.eval.runs import list_runs

router = APIRouter(tags=["evals"])

ResultsDirDep = Annotated[Path, Depends(get_results_dir)]


@router.get("/api/evals")
def list_eval_runs(results_dir: ResultsDirDep) -> list[EvalRunOut]:
    """List every saved eval run, newest first.

    A file that is not a JSON object still lists, as kind ``unreadable``
    (a run caught half-written stays visible); only files named like a run
    (``{YYYYMMDDTHHMMSSZ}-{tag}.json``) list at all.

    Args:
        results_dir: The folder the evals save their runs in.

    Returns:
        One entry per run, newest first (empty when the folder is missing).
    """
    return [EvalRunOut(**asdict(summary)) for summary in list_runs(results_dir)]
