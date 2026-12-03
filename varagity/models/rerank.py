"""infinity cross-encoder rerank client (spec_v2 §5.4).

infinity's ``/rerank`` route is **not** an OpenAI-SDK method, so this client
posts with ``httpx`` directly (the other model clients' ``tenacity`` retry
posture, minus read timeouts — see below). The wire contract is infinity's
Cohere-protocol schema, verified from its ``pymodels.py``: request
``{model, query, documents, return_documents, top_n}``; response
``{"results": [{"index": i, "relevance_score": s}, …]}`` where ``index`` is
the 0-based position in the input ``documents`` list and results arrive
sorted by relevance.

Only a served **cross-encoder** (``bge-reranker-v2-m3``) can fulfill
``/rerank`` — infinity structurally rejects bi-encoders (e5, jina) with a
4xx, which this client surfaces as a clear :class:`ValueError` instead of a
bare HTTP error.

Two guards exist because of how the reranker fails. A pair long enough to
exhaust the card's memory ends infinity's rerank worker without failing the
request: nothing ever answers, and the container stays healthy.

- **A length cap.** :func:`truncate_rerank_tokens` cuts a text to a budget
  counted with the reranker's own tokenizer, so
  :func:`varagity.retrieval.reranked.rerank_document` can keep every pair
  inside the lengths infinity proves at startup.
- **Fail fast.** A read timeout is not retried — a stopped worker never
  answers, so retrying only waits longer. It surfaces as a
  :class:`RuntimeError` that names the fix.
"""

import logging
from functools import lru_cache
from typing import Any, Literal

import httpx
from pydantic import BaseModel
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)
from tokenizers import Tokenizer

from varagity.config import get_settings
from varagity.debug.show import check_verbose

logger = logging.getLogger(__name__)

# Cross-encoding a full RERANK_CANDIDATES pool on the batch-capped reranker
# card takes seconds, not milliseconds — well past httpx's 5 s default.
TIMEOUT_SECONDS = 120.0


@lru_cache(maxsize=1)
def _rerank_tokenizer() -> Tokenizer | None:
    """Load the reranker's own tokenizer once, tolerating failure.

    ``RERANK_MODEL`` is the served name, which is also the model's Hugging
    Face repository; its ``tokenizer.json`` (17 MB for bge-reranker-v2-m3)
    downloads on first use and is read from ``~/.cache/huggingface``
    afterwards. Truncation and padding are switched off, whatever the file
    configures: either one would change the token count the cap relies on.

    Returns:
        The tokenizer, or ``None`` when it cannot be loaded (the failure is
        logged once; :func:`truncate_rerank_tokens` then counts characters).
    """
    model = get_settings().RERANK_MODEL
    try:
        tokenizer = Tokenizer.from_pretrained(model)
        tokenizer.no_truncation()
        tokenizer.no_padding()
    except Exception:  # noqa: BLE001 — any load failure (offline, cache perms, no such repo) degrades the same way
        logger.warning(
            "reranker tokenizer for %r unavailable (offline?); the rerank document cap "
            "falls back to counting characters, which trims more than it needs to",
            model,
            exc_info=True,
        )
        return None
    return tokenizer


def truncate_rerank_tokens(text: str, max_tokens: int) -> str:
    """Cut ``text`` to at most ``max_tokens`` of the reranker's tokens.

    The cut falls at a token boundary, so the result is a prefix of
    ``text`` that ends where a token ends. Special tokens are not counted:
    a query–document pair adds 4 of its own.

    Token offsets alone don't guarantee the budget. A character that the
    tokenizer's normalizer expands (the one-character square-metre sign
    becomes ``m2``) yields several tokens that share one position in
    ``text``, so a cut there keeps all of them. The cut is therefore
    re-encoded, and moved back a token at a time until it fits.

    Args:
        text: The text to cut.
        max_tokens: Maximum tokens to keep (must be non-negative).

    Returns:
        ``text`` unchanged when it fits, otherwise its longest prefix
        ending at a token boundary that encodes to at most ``max_tokens``
        tokens. Without a tokenizer (it could not be loaded), the first
        ``max_tokens`` *characters*, which trims more than it needs to:
        text seldom has more tokens than characters.

    Raises:
        ValueError: If ``max_tokens`` is negative.
    """
    if max_tokens < 0:
        raise ValueError(f"max_tokens must be non-negative; got {max_tokens}")
    tokenizer = _rerank_tokenizer()
    if tokenizer is None:
        return text[:max_tokens]
    encoding = tokenizer.encode(text, add_special_tokens=False)
    if len(encoding.ids) <= max_tokens:
        return text
    offsets = encoding.offsets  # (start, end) character positions in `text`, one pair per token
    end = len(text)
    for kept in range(max_tokens, 0, -1):
        boundary = offsets[kept - 1][1]
        if boundary >= end:
            continue  # the same cut as the one just tried
        end = boundary
        head = text[:end]
        if len(tokenizer.encode(head, add_special_tokens=False).ids) <= max_tokens:
            return head
    return ""


def rerank_cap_unit() -> Literal["tokens", "chars"]:
    """Say what :func:`truncate_rerank_tokens` counts in, for this process.

    For a caller that reports how many documents the cap cut: the number
    means something else when the tokenizer could not load. The answer
    holds until the process ends, because the tokenizer loads once.

    Returns:
        ``"tokens"`` when the reranker's tokenizer is loaded (this loads it
        if nothing has yet), ``"chars"`` when it could not be.
    """
    return "chars" if _rerank_tokenizer() is None else "tokens"


def _is_retryable(error: BaseException) -> bool:
    """Whether an exception is a transient failure worth retrying.

    The other model clients' policy — connection trouble, 5xx, and 429 —
    with one exception: a read timeout. The request reached infinity and
    nothing came back within :data:`TIMEOUT_SECONDS`, which is what a
    stopped rerank worker looks like, and a stopped worker stays stopped.
    Other 4xx (bad model, bad auth) are permanent and surface immediately.

    Args:
        error: The exception raised by one request attempt.

    Returns:
        ``True`` for transport errors other than a read timeout, and for
        retryable HTTP statuses.
    """
    if isinstance(error, httpx.ReadTimeout):
        return False  # a TransportError too, so it is tested first
    if isinstance(error, httpx.TransportError):
        return True
    return isinstance(error, httpx.HTTPStatusError) and (
        error.response.status_code >= 500 or error.response.status_code == 429
    )


class RerankResult(BaseModel):
    """One document's cross-encoder relevance judgment.

    Attributes:
        index: 0-based position of the document in the request's
            ``documents`` list (the Cohere protocol — results come back
            sorted by relevance, so ``index`` is the join key back to the
            input order).
        relevance_score: The cross-encoder's query–document relevance.
    """

    index: int
    relevance_score: float


class RerankClient:
    """Client for the infinity ``/rerank`` endpoint.

    Retries transient failures with exponential backoff (``tenacity`` owns
    retries, mirroring the embeddings/LLM clients) — except a read timeout,
    which fails after one attempt (:func:`_is_retryable`). The whole
    candidate pool goes in one request — batching across the pool is the
    server's concern (infinity's ``'32;4'`` batch cap on the reranker).
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        """Create the client.

        Args:
            base_url: OpenAI-style base URL (the ``/v1`` prefix infinity
                serves under); defaults to ``settings.RERANK_API_URL``.
            api_key: Bearer token; defaults to ``settings.RERANK_API_KEY``.
            model: Served reranker name; defaults to
                ``settings.RERANK_MODEL``. Must be a cross-encoder — the
                server rejects bi-encoders at ``/rerank``.
        """
        settings = get_settings()
        self.model = model or settings.RERANK_MODEL
        self._base_url = (base_url or settings.RERANK_API_URL).rstrip("/")
        self._api_key = api_key or settings.RERANK_API_KEY

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
        verbose: int | None = None,
    ) -> list[RerankResult]:
        """Score documents against a query with the cross-encoder.

        Args:
            query: The user's query, unformatted (cross-encoders attend
                over the raw pair — no e5-style instruction wrapping).
            documents: Candidate texts to score, best-first order not
                required.
            top_n: Keep only the ``top_n`` most relevant results
                (server-side cut); ``None`` scores and returns every
                document.
            verbose: Console verbosity (0–2); defaults to
                ``settings.DEFAULT_VERBOSE``.

        Returns:
            Relevance results, sorted most-relevant first; each ``index``
            points back into ``documents``. Empty input returns ``[]``
            without a request.

        Raises:
            ValueError: If ``verbose`` is invalid, or the server rejected
                the request permanently (e.g. ``RERANK_MODEL`` is not a
                served cross-encoder).
            RuntimeError: If nothing answers within
                :data:`TIMEOUT_SECONDS`. Raised after one attempt: the
                likely cause is a rerank worker that stopped after a GPU
                out-of-memory error, which only a restart of
                ``infinity-embeddings`` brings back.
            httpx.HTTPError: If the request still fails after retries.
        """
        check_verbose(get_settings().DEFAULT_VERBOSE if verbose is None else verbose)
        if not documents:
            return []
        payload: dict[str, Any] = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "return_documents": False,
        }
        if top_n is not None:
            payload["top_n"] = top_n
        try:
            data = self._post(payload)
        except httpx.ReadTimeout as error:
            raise RuntimeError(
                f"no rerank response in {TIMEOUT_SECONDS:.0f} s — infinity's rerank worker may "
                "have stopped (GPU OOM); restart infinity-embeddings"
            ) from error
        except httpx.HTTPStatusError as error:
            if _is_retryable(error):  # transient, retries exhausted — not a misconfig
                raise
            raise ValueError(
                f"rerank request rejected (HTTP {error.response.status_code}) for model "
                f"{self.model!r}: {error.response.text}. Only a served cross-encoder "
                "(e.g. BAAI/bge-reranker-v2-m3) can fulfill /rerank — bi-encoders "
                "(e5, jina) are structurally rejected."
            ) from error
        return [RerankResult.model_validate(item) for item in data["results"]]

    @retry(
        retry=retry_if_exception(_is_retryable),
        wait=wait_exponential(multiplier=0.5, max=10),
        stop=stop_after_attempt(4),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one rerank request, retrying transient failures.

        Args:
            payload: The full request body.

        Returns:
            The parsed response body.

        Raises:
            httpx.HTTPStatusError: On a non-2xx response (retried for
                5xx/429, then reraised).
            httpx.ReadTimeout: When nothing answers within
                :data:`TIMEOUT_SECONDS` (not retried).
            httpx.TransportError: On other connection trouble, after
                retries.
        """
        response = httpx.post(
            f"{self._base_url}/rerank",
            json=payload,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        result: dict[str, Any] = response.json()
        return result
