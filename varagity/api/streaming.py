"""SSE event framing and the flow→stream bridge.

Two concerns live here:

* **Typed framing** — one constructor per event in the chat protocol
  (``retrieval``, ``reasoning``, ``token``, ``stats``, ``done``,
  ``error``), each pairing the event name with its
  ``varagity.api.schemas`` payload, so routes can't emit a misnamed or
  mistyped frame.
* **The bridge** — the query pipeline is synchronous and runs in a worker
  thread (async at the edge, sync flows underneath), while the SSE response
  is an async generator on the event loop. ``EventBridge`` carries frames
  from the flow's callbacks to the generator (thread-safe, order-preserving)
  and carries the client's disconnect back to the flow as an abort flag
  polled between tokens.
"""

import asyncio
import logging
import threading
from collections.abc import AsyncIterator

from fastapi.sse import ServerSentEvent
from pydantic import BaseModel

from varagity.api.schemas import (
    DeltaEvent,
    DoneEvent,
    ErrorEvent,
    RetrievalEvent,
    StatsEvent,
)

logger = logging.getLogger(__name__)

EVENT_RETRIEVAL = "retrieval"
EVENT_REASONING = "reasoning"
EVENT_TOKEN = "token"
EVENT_STATS = "stats"
EVENT_DONE = "done"
EVENT_ERROR = "error"


def retrieval_event(payload: RetrievalEvent) -> ServerSentEvent:
    """Frame the provenance payload as the ``retrieval`` event."""
    return ServerSentEvent(event=EVENT_RETRIEVAL, data=payload)


def delta_event(kind: str, text: str) -> ServerSentEvent:
    """Frame one splitter fragment: ``"reasoning"`` as ``reasoning``, ``"answer"`` as ``token``."""
    event = EVENT_REASONING if kind == "reasoning" else EVENT_TOKEN
    return ServerSentEvent(event=event, data=DeltaEvent(delta=text))


def stats_event(payload: StatsEvent) -> ServerSentEvent:
    """Frame one live-throughput reading as the ``stats`` event."""
    return ServerSentEvent(event=EVENT_STATS, data=payload)


def done_event(payload: DoneEvent) -> ServerSentEvent:
    """Frame the terminal ``done`` event."""
    return ServerSentEvent(event=EVENT_DONE, data=payload)


def error_event(code: str, message: str) -> ServerSentEvent:
    """Frame an in-band ``error`` event (mid-stream failure)."""
    return ServerSentEvent(event=EVENT_ERROR, data=ErrorEvent(code=code, message=message))


class EventBridge:
    """Order-preserving conduit between a worker-thread flow and an SSE stream.

    Built on the running event loop; the flow's callbacks call ``emit``
    from their thread (marshalled with ``call_soon_threadsafe``), the async
    generator drains ``events``, and the stream side signals the flow to
    stop with ``abort`` (polled via ``should_abort`` between tokens — how a
    closed tab frees the GPU).

    Must be constructed on the event loop thread.
    """

    def __init__(self) -> None:
        """Capture the running loop and start with an empty queue."""
        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue[ServerSentEvent | None] = asyncio.Queue()
        self._abort = threading.Event()

    def emit(self, event: str, payload: BaseModel) -> None:
        """Enqueue one frame from any thread."""
        self._send(ServerSentEvent(event=event, data=payload))

    def emit_frame(self, frame: ServerSentEvent) -> None:
        """Enqueue an already-framed event from any thread."""
        self._send(frame)

    def close(self) -> None:
        """Signal end-of-stream; ``events`` finishes after the backlog."""
        self._send(None)

    def abort(self) -> None:
        """Ask the producing flow to stop at its next between-tokens check."""
        self._abort.set()

    def should_abort(self) -> bool:
        """Whether ``abort`` was called (the flow's poll seam)."""
        return self._abort.is_set()

    async def events(self) -> AsyncIterator[ServerSentEvent]:
        """Drain frames in emission order until ``close``."""
        while (frame := await self._queue.get()) is not None:
            yield frame

    def _send(self, item: ServerSentEvent | None) -> None:
        """Marshal one frame, or the ``None`` sentinel, onto the loop; tolerate shutdown races."""
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, item)
        except RuntimeError:  # loop already closed (shutdown) — nothing to deliver to
            logger.debug("dropped an SSE frame emitted after the event loop closed")
