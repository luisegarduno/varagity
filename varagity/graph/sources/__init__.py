"""Message sources — one implementation per file, discovered via registry."""

from varagity.graph.sources import imessage as _imessage  # noqa: F401
from varagity.graph.sources.base import (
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
