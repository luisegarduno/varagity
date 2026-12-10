"""Web-document parser: ``.html`` / ``.htm`` / ``.xhtml``.

A thin registration over the shared Docling core: web pages carry digital
text, so a single no-OCR conversion suffices, and HTML has no pagination,
so ``page`` stays ``None``. Docling's HTML backend is lightweight
(``beautifulsoup4``) — no layout-model downloads.
"""

from varagity.ingest.parsers.base import register
from varagity.ingest.parsers.docling_base import DoclingParser


@register("web")
class WebParser(DoclingParser):
    """Parser for the ``web`` bucket (``.html`` / ``.htm`` / ``.xhtml``)."""
