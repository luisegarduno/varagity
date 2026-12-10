"""Office-document parser: the OOXML families, CSV, and OpenDocument.

A thin registration over the shared Docling core: office formats carry
digital text, so a single no-OCR conversion suffices. All backends are
lightweight (``python-docx`` / ``python-pptx`` / ``openpyxl`` / ``odfdo``)
— no layout-model downloads.

``.pptx`` maps each slide to a Docling page and ``.xlsx``/``.ods`` map each
sheet to one, so ``page`` carries the slide/sheet identity; ``.docx``,
``.csv``, ``.odt``, and ``.odp`` expose no per-item pagination, so ``page``
stays ``None``.
"""

from varagity.ingest.parsers.base import register
from varagity.ingest.parsers.docling_base import DoclingParser


@register("office")
class OfficeParser(DoclingParser):
    """Parser for the ``office`` bucket (OOXML families / CSV / OpenDocument)."""
