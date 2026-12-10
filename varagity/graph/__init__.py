"""The graph corpus — a peer of chunk RAG, not a sixth retriever.

Structured messages (an iMessage ``chat.db``) become a knowledge graph with
per-message provenance: ``varagity.graph.engines.lightrag`` behind
``varagity.graph.service``'s single-writer session, with
``varagity.graph.manifest`` making builds diffing upserts and
``varagity.graph.answer`` writing the grounded answers.

This package re-exports the message-source surface for convenience; the family
lives under ``varagity.graph.sources``.
"""

from varagity.graph.sources import (
    MESSAGE_SOURCE_REGISTRY,
    MessageBatch,
    MessageSource,
    SourceMessage,
    Tapback,
    batch_for_path,
    find_message_source,
    get_message_source,
    register,
)

__all__ = [
    "MESSAGE_SOURCE_REGISTRY",
    "MessageBatch",
    "MessageSource",
    "SourceMessage",
    "Tapback",
    "batch_for_path",
    "find_message_source",
    "get_message_source",
    "register",
]
