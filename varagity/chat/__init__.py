"""Chat engines — one implementation per file, discovered via registry."""

from varagity.chat import condense as _condense  # noqa: F401
from varagity.chat import simple as _simple  # noqa: F401
from varagity.chat.base import (
    CHAT_ENGINE_REGISTRY,
    ChatEngine,
    PreparedQuery,
    Turn,
    get_chat_engine,
    register,
)

__all__ = [
    "CHAT_ENGINE_REGISTRY",
    "ChatEngine",
    "PreparedQuery",
    "Turn",
    "get_chat_engine",
    "register",
]
