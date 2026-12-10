"""Approximate token counting.

Uses tiktoken's ``cl100k_base`` encoding as a **documented approximation**:
the e5 embedding model actually tokenizes with an XLM-RoBERTa SentencePiece
vocabulary, but a portable approximation is enough for the two consumers
here — the ``n_tokens`` provenance field on
``varagity.stores.records.ChunkRecord`` and the near-512-token ingest
warning in ``varagity.models.embeddings.EmbeddingsClient``.

It is **not** the served chat model's count. That model gives every digit
its own token where cl100k packs up to three, so digit-dense text runs far
over its cl100k estimate — 1.45× on a timestamp-and-coordinate export, 3×
on bare digit runs. Anything that must fit the llama.cpp window exactly
asks the server instead
(``varagity.models.llm.LLMClient.count_served_tokens``).

tiktoken downloads its BPE ranks file on first use (cached afterwards). If
that download fails (offline host), counting falls back to a chars/4 estimate
with a one-time warning instead of failing ingestion.
"""

import logging
from functools import lru_cache

import tiktoken

logger = logging.getLogger(__name__)

# Rule-of-thumb English average used only when the tiktoken encoding cannot
# be loaded (e.g. offline first run).
_FALLBACK_CHARS_PER_TOKEN = 4


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding | None:
    """Load the cl100k_base encoding once, or ``None`` when it can't be loaded."""
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # any load failure (network, cache perms) degrades the same way
        logger.warning(
            "tiktoken cl100k_base unavailable (offline?); token counts fall back to "
            "a chars/%d approximation",
            _FALLBACK_CHARS_PER_TOKEN,
            exc_info=True,
        )
        return None


def count_tokens(text: str) -> int:
    """Count tokens in ``text`` (approximate; see module docstring)."""
    encoding = _encoding()
    if encoding is None:
        return len(text) // _FALLBACK_CHARS_PER_TOKEN
    return len(encoding.encode(text))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate ``text`` to at most ``max_tokens`` tokens (approximate).

    The contextualizer's cheap first cut of an oversized document preamble;
    the served tokenizer then has the last word on whether the cut fits
    (``varagity.context.contextual.fit_document_preamble``).

    Raises:
        ValueError: If ``max_tokens`` is negative.
    """
    if max_tokens < 0:
        raise ValueError(f"max_tokens must be non-negative; got {max_tokens}")
    encoding = _encoding()
    if encoding is None:
        return text[: max_tokens * _FALLBACK_CHARS_PER_TOKEN]
    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return encoding.decode(tokens[:max_tokens])
