"""Corpus discovery: scan the docs directory and bucket files by parser.

Extensions outside the ``ALLOWED_EXTENSIONS`` whitelist are ignored (logged
at DEBUG). The reserved ``<DOCS_PATH>/varagity-exports/`` folder is skipped
whole: it holds backup bundles, never sources, and the rule must hold even
if an ``ALLOWED_EXTENSIONS`` edit ever admitted a bundle's suffix. The CLI's
ingest runs this same discovery, so it skips the folder too.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

from varagity.config import get_settings
from varagity.debug.show import check_verbose, v_discover
from varagity.paths import EXPORTS_DIRNAME, is_exports_path

logger = logging.getLogger(__name__)

# The whitelist decides *if* a file is ingested; these decide *which* parser
# family handles it.
_TEXT_LIKE_EXTENSIONS = frozenset({".txt", ".md", ".rst"})
_PDF_EXTENSIONS = frozenset({".pdf"})
_OFFICE_EXTENSIONS = frozenset(
    {
        # OOXML families, incl. macro-enabled and template variants
        # (Docling's backends open them like their base formats).
        ".docx",
        ".docm",
        ".dotx",
        ".dotm",
        ".pptx",
        ".pptm",
        ".potx",
        ".potm",
        ".ppsx",
        ".ppsm",
        ".xlsx",
        ".xlsm",
        # Single-table CSV rides the same tables-to-markdown path.
        ".csv",
        # OpenDocument (Docling's odfdo-backed backends).
        ".odt",
        ".ods",
        ".odp",
    }
)
_WEB_EXTENSIONS = frozenset({".html", ".htm", ".xhtml"})
_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"})


@dataclass
class Buckets:
    """Discovered corpus files, grouped by extraction path (one parser per bucket)."""

    text_like: list[Path] = field(default_factory=list)
    pdf: list[Path] = field(default_factory=list)
    office: list[Path] = field(default_factory=list)
    web: list[Path] = field(default_factory=list)
    image: list[Path] = field(default_factory=list)

    def by_bucket(self) -> tuple[tuple[str, list[Path]], ...]:
        """List every bucket as ``(bucket_name, paths)``, in a stable order.

        The single enumeration point renderers iterate, so a future bucket
        added here appears everywhere without caller edits.
        """
        return (
            ("text_like", self.text_like),
            ("pdf", self.pdf),
            ("office", self.office),
            ("web", self.web),
            ("image", self.image),
        )

    @property
    def total(self) -> int:
        """Total number of bucketed files."""
        return sum(len(paths) for _name, paths in self.by_bucket())


def discover_documents(docs_path: str, verbose: int | None = None) -> Buckets:
    """Recursively scan ``docs_path`` and bucket ingestable files.

    A missing directory is not an error: the app re-scans on every start,
    so an empty/unmounted corpus logs a warning and yields empty buckets
    rather than crashing. Each bucket is sorted for determinism.
    """
    settings = get_settings()
    verbose = check_verbose(settings.DEFAULT_VERBOSE if verbose is None else verbose)
    buckets = Buckets()

    root = Path(docs_path)
    if not root.is_dir():
        logger.warning("docs directory %s does not exist — nothing to ingest", docs_path)
        v_discover(buckets, verbose=verbose)
        return buckets

    allowed = settings.allowed_extension_set
    for path in sorted(root.rglob("*")):
        if is_exports_path(path.relative_to(root)):
            logger.debug("ignoring %s (inside the reserved %s/ folder)", path, EXPORTS_DIRNAME)
            continue
        if not path.is_file():
            continue
        extension = path.suffix.lower()
        if extension not in allowed:
            logger.debug("ignoring %s (extension %r not in ALLOWED_EXTENSIONS)", path, extension)
            continue
        if extension in _TEXT_LIKE_EXTENSIONS:
            buckets.text_like.append(path)
        elif extension in _PDF_EXTENSIONS:
            buckets.pdf.append(path)
        elif extension in _OFFICE_EXTENSIONS:
            buckets.office.append(path)
        elif extension in _WEB_EXTENSIONS:
            buckets.web.append(path)
        elif extension in _IMAGE_EXTENSIONS:
            buckets.image.append(path)
        else:
            logger.warning(
                "%s is allowed by ALLOWED_EXTENSIONS but has no ingestion bucket; skipping", path
            )

    v_discover(buckets, verbose=verbose)
    return buckets
