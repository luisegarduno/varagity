"""Parser protocol and registry."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from varagity.registry import Registry


@dataclass
class RawDocument:
    """A parsed source document, before chunking.

    Attributes:
        source_meta: Provenance seeded into every chunk's metadata:
            ``source`` (absolute path), ``file_name``, ``file_type``, and
            ``page`` (``None`` for non-paginated formats).
    """

    text: str
    source_meta: dict[str, Any]


class Parser(Protocol):
    """Interface every parser implements."""

    def extract(self, path: Path, verbose: int | None = None) -> RawDocument:
        """Extract text and provenance from a source file."""
        ...


PARSER_REGISTRY: Registry[Parser] = Registry("parser")
register = PARSER_REGISTRY.register
get_parser = PARSER_REGISTRY.lookup
