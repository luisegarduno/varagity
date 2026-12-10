"""Document parsers — one implementation per file, discovered via registry."""

from varagity.ingest.parsers import image as _image  # noqa: F401
from varagity.ingest.parsers import office as _office  # noqa: F401
from varagity.ingest.parsers import pdf as _pdf  # noqa: F401
from varagity.ingest.parsers import text as _text  # noqa: F401
from varagity.ingest.parsers import web as _web  # noqa: F401
from varagity.ingest.parsers.base import (
    PARSER_REGISTRY,
    Parser,
    RawDocument,
    get_parser,
    register,
)

__all__ = ["PARSER_REGISTRY", "Parser", "RawDocument", "get_parser", "register"]
