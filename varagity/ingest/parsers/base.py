"""Parser protocol and registry (the spec §5.1 registry pattern).

Each parser module defines one implementation decorated with
``@register("name")``; callers resolve implementations with
:func:`get_parser` and never import concrete parsers directly.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from varagity.registry import Registry


@dataclass
class RawDocument:
    """A parsed source document, before chunking.

    Attributes:
        text: The full extracted text (normalized by the parser).
        source_meta: Provenance seeded into every chunk's metadata:
            ``source`` (absolute path), ``file_name``, ``file_type``, and
            ``page`` (``None`` for non-paginated formats).
    """

    text: str
    source_meta: dict[str, Any]


class Parser(Protocol):
    """Interface every parser implements."""

    def extract(self, path: Path, verbose: int | None = None) -> RawDocument:
        """Extract text and provenance from a source file.

        Args:
            path: The file to parse.
            verbose: Console verbosity (0–2); defaults to
                ``settings.DEFAULT_VERBOSE``.

        Returns:
            The extracted document.
        """
        ...


PARSER_REGISTRY: Registry[Parser] = Registry("parser")
register = PARSER_REGISTRY.register
get_parser = PARSER_REGISTRY.lookup
