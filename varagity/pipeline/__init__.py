"""Prefect orchestration layer: thin ``@flow``/``@task`` adapters.

Business logic lives in the plain modules (``ingest.loader``, ``retrieval``,
``generation``, ``graph``, ``backup``, ``eval``); this package wraps their
stages as tracked Prefect runs. The CLI and the API call the flows
in-process, so no worker or deployment is needed. Every flow sets
``validate_parameters=False``: callers pass live store, client and service
handles, and tests pass duck-typed fakes, which pydantic would reject.

Importing this package exports ``settings.PREFECT_API_URL`` into the process
environment **before** ``prefect`` is imported: Prefect captures its
environment at import time, so a later export would be silently ignored and
runs would never reach the compose ``prefect`` service. In-container the
variable is already set (``env_file``) and the export is a no-op; on the
host it carries the ``.env`` value into Prefect. With no server reachable,
Prefect 3 falls back to an ephemeral in-process API, so flows still run
without the stack (untracked once the process exits).
"""

import os

from varagity.config import get_settings

# Must precede the prefect import chain below.
os.environ.setdefault("PREFECT_API_URL", get_settings().PREFECT_API_URL)

from varagity.pipeline.backup_flow import (
    graph_export_flow,
    graph_restore_flow,
    rag_export_flow,
    rag_restore_flow,
)
from varagity.pipeline.eval_flow import (
    chat_eval_flow,
    cookbook_eval_flow,
    eval_flow,
    graph_eval_flow,
    ocr_benchmark_flow,
)
from varagity.pipeline.graph_flow import (
    GraphBatches,
    graph_build_flow,
    graph_query_stream_flow,
)
from varagity.pipeline.ingest_flow import ingest_flow
from varagity.pipeline.query_flow import query_flow, query_stream_flow

__all__ = [
    "GraphBatches",
    "chat_eval_flow",
    "cookbook_eval_flow",
    "eval_flow",
    "graph_build_flow",
    "graph_eval_flow",
    "graph_export_flow",
    "graph_query_stream_flow",
    "graph_restore_flow",
    "ingest_flow",
    "ocr_benchmark_flow",
    "query_flow",
    "query_stream_flow",
    "rag_export_flow",
    "rag_restore_flow",
]
