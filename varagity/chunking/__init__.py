"""Chunking strategies — one implementation per file, discovered via registry."""

from varagity.chunking import docling_hybrid as _docling_hybrid  # noqa: F401
from varagity.chunking import markdown_aware as _markdown_aware  # noqa: F401
from varagity.chunking import recursive_character as _recursive_character  # noqa: F401
from varagity.chunking import semantic as _semantic  # noqa: F401
from varagity.chunking import token_based as _token_based  # noqa: F401
from varagity.chunking.base import CHUNKER_REGISTRY, ChunkingStrategy, get_chunker, register

__all__ = ["CHUNKER_REGISTRY", "ChunkingStrategy", "get_chunker", "register"]
