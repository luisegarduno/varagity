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
  counted with the reranker's own tokenizer. The reranked retriever holds
  each document to ``RERANK_MAX_DOC_TOKENS`` with it
  (:func:`varagity.retrieval.reranked.rerank_document`) and the question to
  ``RERANK_MAX_QUERY_TOKENS``, so every pair stays inside the lengths
  infinity proves at startup.
- **Fail fast.** A read timeout is not retried — a stopped worker never
  answers, so retrying only waits longer. It surfaces as a
  :class:`RuntimeError` that names the fix.

The cap's tokenizer comes from ``RERANK_TOKENIZER``, or from
``RERANK_MODEL`` when that is unset: a Hugging Face repo id, whose
tokenizer downloads on first use, or the path of a ``tokenizer.json`` on
disk, read without a network. While it can't be loaded, the cap counts
characters instead, and every failed load logs a warning. Characters only
approximate tokens: the cut usually trims more than it needs to, but it is
no hard bound in tokens, because a character the tokenizer's normalizer
expands counts once and becomes several tokens. A failure is not final:
the first use of the cap :data:`TOKENIZER_COOLDOWN_SECONDS` after it tries
again, and each further failure in a row doubles that wait, up to
:data:`TOKENIZER_COOLDOWN_MAX_SECONDS`. An outage at startup then costs
token counting until it ends, not until the process restarts. A loaded
tokenizer is kept for the life of the process.
"""

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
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

# How long a failed tokenizer load holds off the next one (_TokenizerLoader):
# the first use of the cap this long after the failure tries again, and each
# further failure in a row doubles the wait, up to the maximum — 30 s, 60 s,
# 2 min, 4 min, then every 5 min. A load can take a while to fail (one waited
# 23 s on an unreachable Hugging Face) and the question that makes the
# attempt waits with it, so a long outage must not stall every question.
TOKENIZER_COOLDOWN_SECONDS = 30.0
TOKENIZER_COOLDOWN_MAX_SECONDS = 300.0


def _one_line(error: BaseException) -> str:
    """Name an exception in one line, for a warning that carries no traceback.

    Args:
        error: The exception.

    Returns:
        ``"Type: message"`` with the message's whitespace collapsed, or the
        type's name alone when there is no message.
    """
    message = " ".join(str(error).split())
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


def _likely_causes(*, on_disk: bool, named: bool) -> str:
    """Say why a tokenizer load most likely failed, for the warning about it.

    Args:
        on_disk: Whether the load read a file rather than asking Hugging
            Face.
        named: Whether ``RERANK_TOKENIZER`` named what to load; when it is
            unset, ``RERANK_MODEL`` did.

    Returns:
        The warning's last sentence, without its full stop. When
        ``RERANK_MODEL`` was asked for, it suggests ``RERANK_TOKENIZER``,
        in case the served name is an alias rather than a repo id.
    """
    if on_disk:
        return "Likely cause: the file is not a tokenizer.json this process can read"
    setting = (
        "RERANK_TOKENIZER is neither a Hugging Face repo id nor the path of an existing file"
        if named
        else "RERANK_MODEL is not a Hugging Face repo id (a renamed served alias, say: then set "
        "RERANK_TOKENIZER to the reranker's repo id, or to the path of its tokenizer.json)"
    )
    return (
        "Likely causes: no network, Hugging Face unreachable or rate-limiting, no write access "
        f"to the Hugging Face cache, or {setting}"
    )


class _TokenizerLoader:
    """Loads the reranker's tokenizer: keeps a success, retries a failure.

    A loaded tokenizer is kept for good. A failed load holds for a
    cool-down only (:data:`TOKENIZER_COOLDOWN_SECONDS`, doubled by each
    further failure in a row up to :data:`TOKENIZER_COOLDOWN_MAX_SECONDS`),
    during which :meth:`get` answers ``None`` at once; the first call after
    it tries again. Every failure logs a warning, with the traceback only
    the first time, and the first success after a failure logs that the
    cap counts tokens again.

    Thread-safe. The API runs flows in a threadpool, so concurrent questions
    can reach the cap together. One call loads at a time, under a lock that
    no other call waits on: a call that finds a load running answers
    ``None`` (the cap counts characters for it) rather than sit out a
    download or its timeout.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Start with nothing loaded and no failed load.

        Args:
            clock: Monotonic time source the cool-down is measured on
                (override seam for tests).
        """
        self._clock = clock
        self._lock = threading.Lock()
        self._tokenizer: Tokenizer | None = None
        self._failures = 0  # failed loads in a row
        self._cooldown = 0.0  # seconds the latest failure holds off the next load
        self._retry_at = 0.0  # after a failure, no load before this clock reading

    def get(self) -> Tokenizer | None:
        """Return the tokenizer, loading it when no cool-down or other load is in the way.

        Returns:
            The tokenizer. ``None`` while a failed load's cool-down runs,
            while another thread is loading it, or when this call's own
            load fails.
        """
        tokenizer = self._tokenizer
        if tokenizer is not None:
            return tokenizer  # loaded, and kept for good: no lock needed
        if not self._lock.acquire(blocking=False):
            return None  # another thread is loading: count characters, don't wait on it
        try:
            if self._tokenizer is not None:  # loaded before this call took the lock
                return self._tokenizer
            if self._failures and self._clock() < self._retry_at:
                return None  # a failed load is cooling down
            return self._load()
        finally:
            self._lock.release()

    def _load(self) -> Tokenizer | None:
        """Make one load attempt; the caller holds the lock.

        What it loads is ``RERANK_TOKENIZER``, or ``RERANK_MODEL`` when that
        is unset: read from disk when it is the path of an existing file,
        and fetched from Hugging Face as a repo id otherwise.

        Returns:
            The tokenizer, now kept, or ``None`` when the attempt failed
            (logged, and the next cool-down started).
        """
        settings = get_settings()
        source = settings.RERANK_TOKENIZER or settings.RERANK_MODEL
        on_disk = False
        try:
            on_disk = Path(source).is_file()
            if on_disk:  # a tokenizer.json: no Hugging Face, so no network
                tokenizer = Tokenizer.from_file(source)
            else:
                tokenizer = Tokenizer.from_pretrained(source)
            tokenizer.no_truncation()
            tokenizer.no_padding()
        except Exception as error:  # noqa: BLE001 — any load failure (network, rate limit, cache perms, no such repo, unreadable file) degrades the same way
            self._fail(source, error, on_disk=on_disk, named=bool(settings.RERANK_TOKENIZER))
            return None
        if self._failures:
            logger.info(
                "reranker tokenizer from %r loaded on attempt %d; the rerank length cap "
                "counts tokens again",
                source,
                self._failures + 1,
            )
        self._tokenizer = tokenizer
        return tokenizer

    def _fail(self, source: str, error: Exception, *, on_disk: bool, named: bool) -> None:
        """Record a failed load: start its cool-down and warn about it.

        Args:
            source: What the load asked for: a Hugging Face repo id, or the
                path of a ``tokenizer.json``.
            error: What the load raised.
            on_disk: Whether ``source`` is a file the load read.
            named: Whether ``source`` is ``RERANK_TOKENIZER``; when it is
                unset, ``source`` is ``RERANK_MODEL``.
        """
        self._failures += 1
        first = self._failures == 1
        self._cooldown = (
            TOKENIZER_COOLDOWN_SECONDS
            if first
            else min(2 * self._cooldown, TOKENIZER_COOLDOWN_MAX_SECONDS)
        )
        self._retry_at = self._clock() + self._cooldown
        logger.warning(
            "reranker tokenizer from %r did not load (attempt %d: %s). The rerank length "
            "cap counts characters until the next attempt, made at its first use %.0f s or "
            "more from now. Counting characters usually trims more than it needs to, but it "
            "is no hard bound in tokens: a character the tokenizer's normalizer expands "
            "becomes several. %s%s",
            source,
            self._failures,
            _one_line(error),
            self._cooldown,
            _likely_causes(on_disk=on_disk, named=named),
            "" if first else ". The traceback is with attempt 1's warning",
            exc_info=error if first else False,
        )


_loader = _TokenizerLoader()


def _rerank_tokenizer() -> Tokenizer | None:
    """Return the reranker's own tokenizer, loading it on first use.

    ``RERANK_TOKENIZER`` says where it comes from. Unset, it is
    ``RERANK_MODEL``: the served name, which is the model's Hugging Face
    repo id unless infinity serves the model under an alias. A repo's
    ``tokenizer.json`` (17 MB for bge-reranker-v2-m3) downloads on first
    use and is read from ``~/.cache/huggingface`` afterwards; the path of
    an existing file is read from disk instead, with no network. Truncation
    and padding are switched off, whatever the file configures: either one
    would change the token count the cap relies on.

    A loaded tokenizer is kept for the life of the process. A failed load
    is not: the first call after its cool-down tries again, and waits for
    that attempt. A call that finds another thread loading doesn't wait
    (:class:`_TokenizerLoader`). The cap reads the tokenizer only through
    this function, so tests replace it to keep off Hugging Face.

    Returns:
        The tokenizer, or ``None`` (and :func:`truncate_rerank_tokens`
        counts characters) while a failed load's cool-down runs, while
        another thread is loading it, or when this call's own load fails.
    """
    return _loader.get()


def _reset_rerank_tokenizer(clock: Callable[[], float] = time.monotonic) -> None:
    """Forget the tokenizer and every failed load, as a new process would.

    For tests: the next :func:`_rerank_tokenizer` call loads afresh.

    Args:
        clock: Time source the fresh loader's cool-down is measured on
            (override seam for tests); monotonic time by default.
    """
    global _loader
    _loader = _TokenizerLoader(clock)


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

    The first call loads the tokenizer (:func:`_rerank_tokenizer`), and so
    does the first call after a failed load's cool-down; that call waits
    for the load.

    Args:
        text: The text to cut.
        max_tokens: Maximum tokens to keep (must be non-negative).

    Returns:
        ``text`` unchanged when it fits, otherwise its longest prefix
        ending at a token boundary that encodes to at most ``max_tokens``
        tokens. Without a tokenizer, the first ``max_tokens``
        *characters*: an approximation, not a bound in tokens. Text
        seldom has more tokens than characters, so it usually trims more
        than it needs to, but text full of characters the normalizer
        expands has more (bge-reranker-v2-m3 makes 768 square-metre signs
        1,536 tokens). There is no tokenizer while a failed load's
        cool-down runs or another thread is loading it; once it loads,
        the cap counts tokens for the rest of the process.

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
    """Say what :func:`truncate_rerank_tokens` counts in, as of this call.

    For a caller that reports how many documents the cap cut: the number
    means something else when the tokenizer is not loaded. The answer can
    change from ``"chars"`` to ``"tokens"`` during a process, once a retried
    load succeeds, but never back: a loaded tokenizer is kept for good.

    Returns:
        ``"tokens"`` when the reranker's tokenizer is loaded (this call
        loads it when nothing has and no failed load is cooling down),
        ``"chars"`` when it is not.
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
