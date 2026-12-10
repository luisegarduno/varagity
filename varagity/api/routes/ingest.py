"""``POST /api/ingest`` and its replaying ``GET /api/ingest/status`` stream."""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent

from varagity.api.corpus_gate import CorpusBusy
from varagity.api.deps import corpus_busy_error, get_ingest_preflight
from varagity.api.ingest_runner import IngestAlreadyRunning, IngestRunner, get_ingest_runner
from varagity.api.schemas import ErrorResponse, IngestRunOut, IngestStartRequest

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ingest"])

RunnerDep = Annotated[IngestRunner, Depends(get_ingest_runner)]


@router.post(
    "/api/ingest",
    status_code=202,
    responses={409: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def start_ingest(
    payload: IngestStartRequest,
    runner: RunnerDep,
    preflight: Annotated[Callable[[], Awaitable[None]], Depends(get_ingest_preflight)],
) -> IngestRunOut:
    """Trigger a background ingest run and return its handle.

    Args:
        payload: ``reingest=true`` re-processes unchanged files; settings
            changes don't change content hashes, so this is how they apply.

    Raises:
        HTTPException: ``409 ingest_already_running`` while a run is in
            flight; ``409 corpus_busy`` while a backup export or restore
            holds the corpus; ``503 <service>_unreachable`` when a backing
            service is down.
    """
    await preflight()
    try:
        return runner.start(reingest=payload.reingest)
    except IngestAlreadyRunning as error:
        raise HTTPException(
            status_code=409,
            detail={"code": "ingest_already_running", "message": str(error)},
        ) from error
    except CorpusBusy as error:
        raise corpus_busy_error(error) from error


@router.get("/api/ingest/status", response_class=EventSourceResponse)
async def ingest_status(runner: RunnerDep) -> AsyncIterator[ServerSentEvent]:
    """Stream the current (or last) ingest run's progress as SSE."""
    async for event, payload in runner.subscribe():
        yield ServerSentEvent(event=event, data=payload)
