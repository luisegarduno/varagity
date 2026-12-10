"""Chunking-strategy protocol and registry."""

import logging
from collections.abc import Sequence
from typing import Any, Protocol

from langchain_core.documents import Document

from varagity.registry import Registry
from varagity.tokens import count_tokens

logger = logging.getLogger(__name__)


class ChunkingStrategy(Protocol):
    """Interface every chunking strategy implements."""

    def split(
        self, text: str, *, source_meta: dict[str, Any], verbose: int | None = None
    ) -> list[Document]:
        """Split a document's text into chunks, in document order.

        Each chunk's metadata is its own copy of ``source_meta`` plus its
        ``chunk_index``, so a per-chunk field never bleeds into a sibling.
        """
        ...


CHUNKER_REGISTRY: Registry[ChunkingStrategy] = Registry("chunking strategy")
register = CHUNKER_REGISTRY.register
get_chunker = CHUNKER_REGISTRY.lookup


def warn_near_token_ceiling(chunks: Sequence[Document], *, strategy: str) -> None:
    """Warn for chunks whose content nears e5's 512-token ceiling.

    The ingest-time warning ``varagity.models.embeddings.EmbeddingsClient``
    fires per *contextualized* passage, carried forward to chunking time:
    a chunk already ≥ the threshold **before** its situating
    blurb is prepended is guaranteed to truncate at embedding time, and the
    strategy's sizing knobs — not the blurb length — are what to fix.
    """
    from varagity.models.embeddings import TOKEN_WARN_THRESHOLD

    for chunk in chunks:
        n_tokens = count_tokens(chunk.page_content)
        if n_tokens >= TOKEN_WARN_THRESHOLD:
            logger.warning(
                "chunk %s is ~%d tokens (≥%d) before contextualization: e5 truncates "
                "at 512 — check the %r sizing (CHUNK_SIZE / CHUNK_OVERLAP)",
                chunk.metadata.get("chunk_index", "?"),
                n_tokens,
                TOKEN_WARN_THRESHOLD,
                strategy,
            )
