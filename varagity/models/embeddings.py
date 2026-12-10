r"""Infinity embeddings client with the two e5-instruct modes.

``multilingual-e5-large-instruct`` formats **asymmetrically**, and getting
it wrong degrades recall *silently*:

* **Passages** (ingestion) are embedded as raw text — no prefix. The model
  card is explicit: "No need to add instruction for retrieval documents."
* **Queries** are wrapped as ``Instruct: {task}\nQuery: {query}``.

Both modes live here so no caller can format inconsistently.
"""

import logging

import openai
from tenacity import retry_if_exception_type

from varagity.config import get_settings
from varagity.debug.show import check_verbose
from varagity.retry_policy import transient_retry
from varagity.tokens import count_tokens

logger = logging.getLogger(__name__)

# The e5-large-instruct model card's default retrieval task, used verbatim.
E5_QUERY_TASK = "Given a web search query, retrieve relevant passages that answer the query"

# e5 truncates at 512 tokens; warn near the limit so config drift (bigger
# chunks, long context blurbs) is visible at ingest time.
TOKEN_WARN_THRESHOLD = 480

_RETRYABLE_ERRORS = (
    openai.APIConnectionError,  # includes APITimeoutError
    openai.InternalServerError,
    openai.RateLimitError,
)


def format_query(query: str) -> str:
    """Wrap a query in the e5-instruct format (query mode), with the model card's default task."""
    return f"Instruct: {E5_QUERY_TASK}\nQuery: {query}"


class EmbeddingsClient:
    """Client for the infinity ``/v1/embeddings`` endpoint, batched by ``EMBEDDING_BATCH_SIZE``."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        """Create the client; omitted arguments default to the ``EMBEDDING_*`` settings."""
        settings = get_settings()
        self.model = model or settings.EMBEDDING_MODEL
        self.batch_size = batch_size or settings.EMBEDDING_BATCH_SIZE
        self._client = openai.OpenAI(
            base_url=base_url or settings.EMBEDDING_API_URL,
            api_key=api_key or settings.EMBEDDING_API_KEY,
            max_retries=0,  # transient_retry retries; SDK retries would multiply them
        )

    def embed_passages(self, texts: list[str], verbose: int | None = None) -> list[list[float]]:
        """Embed passages for indexing, exactly as given (e5 **passage mode** — no prefix).

        Raises:
            openai.APIError: If a request still fails after retries.
        """
        check_verbose(get_settings().DEFAULT_VERBOSE if verbose is None else verbose)
        for i, text in enumerate(texts):
            n_tokens = count_tokens(text)
            if n_tokens >= TOKEN_WARN_THRESHOLD:
                logger.warning(
                    "passage %d is ~%d tokens (≥%d): e5 truncates at 512 — "
                    "check CHUNK_SIZE / context blurb length",
                    i,
                    n_tokens,
                    TOKEN_WARN_THRESHOLD,
                )
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            embeddings.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return embeddings

    def embed_query(self, query: str, verbose: int | None = None) -> list[float]:
        """Embed a search query (e5 **query mode** — wrapped by ``format_query``).

        Raises:
            openai.APIError: If the request still fails after retries.
        """
        check_verbose(get_settings().DEFAULT_VERBOSE if verbose is None else verbose)
        return self._embed_batch([format_query(query)])[0]

    @transient_retry(retry_if_exception_type(_RETRYABLE_ERRORS), logger)
    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Send one embeddings request; the response is re-sorted by ``index`` into input order."""
        response = self._client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
