"""Chat-engine protocol and registry.

An engine decides **what string the retriever searches with**, given the
turn and its conversation history. It is deliberately not a
``varagity.retrieval.base.Retriever``: condensing needs chat history,
which doesn't fit ``Retriever.retrieve(query, k, …)`` — widening that
signature would force a parameter on every retriever, none of which would
use it.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from varagity.models.llm import LLMClient
from varagity.registry import Registry


@dataclass(frozen=True)
class Turn:
    """One prior conversation turn, as chat engines consume it.

    Attributes:
        role: ``"user"`` or ``"assistant"``.
    """

    role: str
    content: str


@dataclass(frozen=True)
class PreparedQuery:
    """A chat engine's decision about what to search with.

    The two-string split is the design's core invariant: the retriever gets
    ``search_query`` while the answer prompt always gets ``original_query``
    — the user's own words and emphasis are never rewritten for generation.

    Attributes:
        search_query: What the retriever searches with (drives both the
            query embedding and BM25).
        condensed: ``False`` means ``search_query`` is ``original_query``
            verbatim (no rewrite happened).
        condense_latency_s: Wall-clock seconds the condense LLM call took,
            or ``None`` when no call was made.
    """

    search_query: str
    original_query: str
    condensed: bool
    condense_latency_s: float | None


@runtime_checkable
class ChatEngine(Protocol):
    """Decides what string the retriever searches with, given a turn and its history.

    ``runtime_checkable`` for the same reason
    ``varagity.retrieval.base.Retriever`` is: the protocol appears in
    Prefect flow signatures (``varagity.pipeline.query_flow``), and Prefect
    builds a pydantic parameter schema from the annotations at decoration
    time, which requires types usable with ``isinstance``.
    """

    def prepare(
        self,
        query: str,
        *,
        history: Sequence[Turn],
        llm: LLMClient | None,
        verbose: int,
    ) -> PreparedQuery:
        """Prepare the retrieval query for one chat turn.

        Args:
            history: Prior turns, oldest first (empty on a first turn).
            llm: ``None`` lets an engine that condenses resolve one via the
                model registry. Engines that never call a model ignore it.
        """
        ...


CHAT_ENGINE_REGISTRY: Registry[ChatEngine] = Registry("chat engine")
register = CHAT_ENGINE_REGISTRY.register
get_chat_engine = CHAT_ENGINE_REGISTRY.lookup
