"""The ``simple`` chat engine: search with the user's words, ignoring history."""

from collections.abc import Sequence

from varagity.chat.base import PreparedQuery, Turn, register
from varagity.models.llm import LLMClient


@register("simple")
class SimpleChatEngine:
    """Pass-through engine: search with the user's words, ignore history.

    Registering the stateless behavior as an engine of its own keeps the
    registry from being a special case built for one implementation —
    ``simple`` is a peer of every engine that follows it, not the absence of
    one.
    """

    def prepare(
        self,
        query: str,
        *,
        history: Sequence[Turn],
        llm: LLMClient | None,
        verbose: int,
    ) -> PreparedQuery:
        """Return the identity split, with no model call: a ``simple`` turn costs no round trip."""
        return PreparedQuery(
            search_query=query,
            original_query=query,
            condensed=False,
            condense_latency_s=None,
        )
