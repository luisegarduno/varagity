"""llama.cpp chat client and reasoning-model response cleanup (spec §12).

The llama.cpp server speaks the OpenAI ``/v1`` surface, so the ``openai`` SDK
pointed at ``BASE_MODEL_API_URL`` is the client. Responses from reasoning
models carry ``<think>…</think>`` blocks; callers strip them with
:func:`clean_response` (answers and context blurbs) or,
on the streaming path (spec_v2 §4.3), classify them delta-by-delta with
:class:`varagity.models.stream.ThinkStreamSplitter`.

The served model's own tokenizer is reachable too, through llama.cpp's
non-OpenAI ``/tokenize`` route (:meth:`LLMClient.count_served_tokens`) — for
the callers whose *content* has to fit the window exactly. And
:meth:`LLMClient.served_models` asks the server which model it has loaded,
for the callers that record which model wrote something.
"""

import logging
import re
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass

import httpx
import openai
from openai import Stream
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionChunk, ChatCompletionMessageParam
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from varagity.config import get_settings
from varagity.debug.show import check_verbose
from varagity.tokens import count_tokens

logger = logging.getLogger(__name__)

# Headroom subtracted when fitting a generation cap into the context window:
# the chat template's scaffolding tokens plus the cl100k approximation's
# drift vs the served model's own tokenizer (~2% measured on prose; plan
# decision #8 — digit-dense text drifts far more, see count_served_tokens).
_CTX_HEADROOM_TOKENS = 512

# llama.cpp serves its tokenizer at the server root, beside the OpenAI
# surface rather than under it (`/v1/tokenize` is a 404 on build b9935).
_TOKENIZE_PATH = "/tokenize"
# A tokenize is a vocabulary pass on the server's HTTP thread, not a slot
# task: ~25 ms for a 27k-character preamble, measured. The timeout only
# bounds a wedged server.
_TOKENIZE_TIMEOUT_SECONDS = 30.0


def _server_root(base_url: str) -> str:
    """Return the llama.cpp server root behind an OpenAI-style base URL.

    Args:
        base_url: The OpenAI-compatible base URL (``BASE_MODEL_API_URL``,
            conventionally ending in ``/v1``).

    Returns:
        The URL without a trailing slash or ``/v1`` suffix — where
        llama.cpp's own routes (``/tokenize``) live.
    """
    return base_url.rstrip("/").removesuffix("/v1")


def _is_retryable_http(error: BaseException) -> bool:
    """Whether a raw ``httpx`` failure is transient (the ``/tokenize`` call).

    The same policy as :data:`_RETRYABLE_ERRORS` applies to the SDK calls —
    connection/timeout trouble, 5xx, and 429 — for the one route the
    ``openai`` SDK cannot reach.

    Args:
        error: The exception raised by one request attempt.

    Returns:
        ``True`` for transport errors and retryable HTTP statuses.
    """
    if isinstance(error, httpx.TransportError):
        return True
    return isinstance(error, httpx.HTTPStatusError) and (
        error.response.status_code >= 500 or error.response.status_code == 429
    )


@dataclass(frozen=True)
class GenerationTimings:
    """One reading of llama.cpp's ``timings`` counters (spec_v3 §7).

    llama.cpp extends the OpenAI chunk with a top-level ``timings`` object —
    a sibling of ``choices``, *not* nested inside ``usage``. It is the
    server's own cumulative decode accounting, which is why the throughput
    figure here is the model's and not a guess from chunk arrival times
    (browser scheduling and network jitter would both taint that).

    The field is the **capability probe**: only llama.cpp emits it, so an
    absent ``timings`` means "this server can't report throughput" and the
    readout simply never appears. No version sniffing, no config flag.

    Attributes:
        predicted_n: Tokens decoded so far this generation (cumulative).
        predicted_ms: Milliseconds spent decoding them (cumulative).
    """

    predicted_n: int
    predicted_ms: float

    @property
    def tokens_per_second(self) -> float | None:
        """Decode throughput, or ``None`` when the counters can't support one.

        Computed from the raw counters rather than read from the server's
        own ``predicted_per_second`` — the same arithmetic llama.cpp's web
        UI does, and it keeps the parse tolerant of builds that omit the
        derived field.

        Returns:
            Tokens per second, or ``None`` if nothing has been decoded yet
            (``predicted_ms`` is 0 on the first chunk, which would divide
            by zero).
        """
        if self.predicted_n < 1 or self.predicted_ms <= 0:
            return None
        return self.predicted_n / self.predicted_ms * 1000.0


def _parse_timings(chunk: ChatCompletionChunk) -> GenerationTimings | None:
    """Read llama.cpp's ``timings`` off a chunk, if it carried one.

    Defensive by design: this is a non-standard extension read through
    pydantic's ``extra="allow"`` escape hatch, so every field is treated as
    untrusted shape rather than assumed present.

    Args:
        chunk: One streamed SDK chunk.

    Returns:
        The parsed counters, or ``None`` when the server sent no usable
        ``timings`` (any non-llama.cpp backend, every time).
    """
    raw = getattr(chunk, "timings", None)
    if not isinstance(raw, dict):
        return None
    predicted_n = raw.get("predicted_n")
    predicted_ms = raw.get("predicted_ms")
    if not isinstance(predicted_n, int) or not isinstance(predicted_ms, int | float):
        return None
    return GenerationTimings(predicted_n=predicted_n, predicted_ms=float(predicted_ms))


def _fit_max_tokens(messages: Sequence[ChatCompletionMessageParam], max_tokens: int) -> int:
    """Clamp a generation cap so prompt + generation fits the context window.

    llama.cpp builds have failed a request mid-decode with a hard 500
    ("Context size has been exceeded") once prompt + generated tokens
    reached ``--ctx-size``. Guarantee ``prompt + cap + headroom ≤
    LLM_CONTEXT_TOKENS`` instead: a clamped generation stops with
    ``finish_reason=length``, which callers already handle (an unclosed
    ``<think>`` cleans to an empty response, a cut answer stays an answer).

    The prompt is counted with the cl100k approximation, deliberately — not
    :meth:`LLMClient.count_served_tokens`, although cl100k undercounts
    digit-dense prompts. On the served build an exact count changes neither
    outcome: a generation that reaches the window stops there with
    ``finish_reason=length`` exactly as a clamped one would (b9935 with
    ``--parallel 1``, measured), and a prompt that alone overflows fails
    either way — the ``ValueError`` below, or the server's
    ``exceed_context_size_error`` 400. An exact count earns its round trip
    only where it changes *what is sent*: the contextualizer's document
    preamble (:func:`varagity.context.contextual.fit_document_preamble`).

    Args:
        messages: The chat messages about to be sent (string contents are
            counted; the headroom constant covers template scaffolding).
        max_tokens: The requested generation cap.

    Returns:
        The cap, reduced when needed to fit the window.

    Raises:
        ValueError: If the prompt alone (approximately) overflows the
            window — no generation cap can make the request completable.
    """
    ctx = get_settings().LLM_CONTEXT_TOKENS
    prompt_tokens = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            prompt_tokens += count_tokens(content)
    available = ctx - prompt_tokens - _CTX_HEADROOM_TOKENS
    if available <= 0:
        raise ValueError(
            f"prompt is ~{prompt_tokens} tokens — it cannot fit the model's "
            f"{ctx}-token context window (LLM_CONTEXT_TOKENS) with headroom for "
            "generation"
        )
    if max_tokens > available:
        logger.warning(
            "clamping max_tokens %d → %d: the prompt is ~%d tokens of the %d-token context window",
            max_tokens,
            available,
            prompt_tokens,
            ctx,
        )
        return available
    return max_tokens


# Transient failures worth retrying: connection/timeout trouble, 5xx, and 429.
# 4xx like auth errors are permanent and surface immediately. (Same policy as
# the embeddings client — kept local so each client module stands alone.)
_RETRYABLE_ERRORS = (
    openai.APIConnectionError,  # includes APITimeoutError
    openai.InternalServerError,
    openai.RateLimitError,
)

# A balanced reasoning block anywhere in the response.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
# An opener the model never closed (e.g. generation hit MAX_TOKENS mid-think).
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", re.DOTALL)

# Synthesized around `reasoning_content` deltas so the streaming path sees
# one reasoning transport (see LLMClient.generate_stream).
_OPEN_THINK_TAG = "<think>"
_CLOSE_THINK_TAG = "</think>"


def clean_response(text: str) -> str:
    """Strip reasoning-model ``<think>…</think>`` stages from a response.

    Carried from the reference implementation and hardened for the shapes a
    llama.cpp-served reasoning model actually emits:

    * balanced ``<think>…</think>`` blocks (however many) are removed;
    * an orphaned ``</think>`` (some chat templates consume the opening tag)
      drops everything up to and including it;
    * an unclosed ``<think>`` (hit the token cap mid-reasoning) drops
      everything from it onward.

    Args:
        text: The raw LLM response.

    Returns:
        The response without reasoning stages, whitespace-stripped.
    """
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    # Any closer left now is orphaned: the text before it is reasoning.
    _, closer, after = cleaned.partition("</think>")
    if closer:
        cleaned = after
    return cleaned.strip()


class LLMClient:
    """Chat-completions client for the llama.cpp ``/v1`` endpoint.

    Retries transient failures with exponential backoff (``tenacity`` owns
    retries — the SDK's built-in retry is disabled so behavior is
    single-layered and testable). Generation defaults (``model``,
    ``max_tokens``, ``temperature``) resolve from settings at construction
    and can be overridden per call.
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> None:
        """Create the client.

        Args:
            base_url: OpenAI-compatible base URL; defaults to
                ``settings.BASE_MODEL_API_URL``.
            api_key: Bearer token; defaults to ``settings.BASE_MODEL_API_KEY``
                (llama.cpp ignores it, but the SDK requires one).
            model: Model name sent in requests; defaults to
                ``settings.BASE_MODEL`` (llama.cpp serves a single model and
                echoes this field — provenance, not routing).
            max_tokens: Generation cap; defaults to ``settings.MAX_TOKENS``.
            temperature: Sampling temperature; defaults to
                ``settings.LLM_TEMPERATURE``.
        """
        settings = get_settings()
        self.model = model or settings.BASE_MODEL
        self.max_tokens = max_tokens if max_tokens is not None else settings.MAX_TOKENS
        self.temperature = temperature if temperature is not None else settings.LLM_TEMPERATURE
        resolved_base_url = base_url or settings.BASE_MODEL_API_URL
        self._api_key = api_key or settings.BASE_MODEL_API_KEY
        self._client = openai.OpenAI(
            base_url=resolved_base_url,
            api_key=self._api_key,
            max_retries=0,  # tenacity owns retries (see class docstring)
        )
        self._tokenize_url = f"{_server_root(resolved_base_url)}{_TOKENIZE_PATH}"
        # Latched when the server permanently rejects /tokenize (a backend
        # other than llama.cpp): later counts answer None without a request,
        # so one warning stands for the client's lifetime.
        self._tokenize_unsupported = False

    def generate(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        verbose: int | None = None,
    ) -> str:
        """Generate one chat completion.

        The raw response text is returned — reasoning models may include a
        ``<think>…</think>`` stage; callers post-process with
        :func:`clean_response` (spec §10.2, §11.1).

        Args:
            messages: OpenAI-format chat messages.
            max_tokens: Generation cap for this call; defaults to the
                client's ``max_tokens``.
            temperature: Sampling temperature for this call; defaults to the
                client's ``temperature``.
            verbose: Console verbosity (0–2); defaults to
                ``settings.DEFAULT_VERBOSE``.

        Returns:
            The assistant message's text content (empty string if the model
            returned no content).

        Raises:
            ValueError: If ``verbose`` is invalid, or the prompt alone
                overflows ``LLM_CONTEXT_TOKENS``. (The cap is silently
                clamped when *prompt + cap* would overflow — llama.cpp hard-
                fails such requests instead of stopping at the boundary.)
            openai.APIError: If the request still fails after retries.
        """
        check_verbose(get_settings().DEFAULT_VERBOSE if verbose is None else verbose)
        return self._create(
            messages,
            max_tokens=_fit_max_tokens(
                messages, self.max_tokens if max_tokens is None else max_tokens
            ),
            temperature=self.temperature if temperature is None else temperature,
        )

    def generate_stream(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        verbose: int | None = None,
        on_usage: Callable[[CompletionUsage], None] | None = None,
        on_timings: Callable[[GenerationTimings], None] | None = None,
    ) -> Generator[str, None, None]:
        """Generate one chat completion, streamed as raw text deltas.

        The stream's *establishment* (request sent, response headers read) is
        retried like :meth:`generate`; once tokens flow, a mid-stream failure
        surfaces immediately — replaying a half-consumed stream would emit
        duplicate text. Reasoning stages are **not** stripped: ``<think>``
        tags pass through in the deltas for
        :class:`~varagity.models.stream.ThinkStreamSplitter` to classify.
        Servers that extract reasoning into the non-standard
        ``reasoning_content`` delta field instead (llama.cpp under some
        ``--reasoning-format`` settings) are normalized to the same shape:
        those deltas are re-wrapped in synthesized ``<think>…</think>`` tags,
        so downstream sees one contract either way.

        Closing the returned iterator (``.close()``, or abandoning a ``for``
        loop) closes the underlying HTTP stream, which is what aborts a
        llama.cpp generation early — the client-disconnect path (spec_v2
        §4.3 cancellation) relies on it.

        Args:
            messages: OpenAI-format chat messages.
            max_tokens: Generation cap for this call; defaults to the
                client's ``max_tokens``.
            temperature: Sampling temperature for this call; defaults to the
                client's ``temperature``.
            verbose: Console verbosity (0–2); defaults to
                ``settings.DEFAULT_VERBOSE``.
            on_usage: Called with the server-reported token usage when the
                final stream chunk carries it (requested via
                ``stream_options.include_usage``; servers that don't report
                usage simply never trigger it).
            on_timings: Called with llama.cpp's cumulative decode counters
                as each chunk carrying them arrives — many times per
                generation, so callers that surface this are expected to
                throttle. Never fires on a server that doesn't emit
                ``timings``, which is what keeps the throughput readout
                llama.cpp-only (see :class:`GenerationTimings`).

        Returns:
            A generator of raw text deltas, in generation order —
            specifically a *generator*: ``close()`` is part of the contract
            (fakes standing in for this method must return one too).

        Raises:
            ValueError: If ``verbose`` is invalid, or the prompt alone
                overflows ``LLM_CONTEXT_TOKENS`` (see :meth:`generate` — the
                same clamp applies here).
            openai.APIError: If establishing the stream still fails after
                retries, or the stream breaks mid-generation.
        """
        check_verbose(get_settings().DEFAULT_VERBOSE if verbose is None else verbose)
        stream = self._create_stream(
            messages,
            max_tokens=_fit_max_tokens(
                messages, self.max_tokens if max_tokens is None else max_tokens
            ),
            temperature=self.temperature if temperature is None else temperature,
        )
        return _iter_stream_deltas(stream, on_usage, on_timings)

    def count_served_tokens(self, text: str) -> int | None:
        """Count ``text`` with the served model's own tokenizer.

        The cl100k approximation (:mod:`varagity.tokens`) undercounts what
        the served model sees whenever text is digit-dense: this model gives
        every digit its own token where cl100k packs up to three, so a
        timestamp-and-coordinate export measured 1.45× its cl100k estimate.
        llama.cpp exposes its tokenizer at ``/tokenize`` (server root, not
        under ``/v1``); the request is ``{"content": text}`` and the
        response ``{"tokens": [...]}``, special tokens not added. Transient
        failures retry like the chat calls.

        Args:
            text: The text to count.

        Returns:
            The served token count, or ``None`` when the server cannot give
            one: the route is not served (a non-llama.cpp backend — latched,
            so later calls answer ``None`` without a request), the server
            stayed unreachable through the retries, or the body was not the
            expected shape. Each case logs a warning; callers fall back to a
            bound of their own. Never raises for a server-side reason.
        """
        if self._tokenize_unsupported:
            return None
        try:
            body = self._post_tokenize(text)
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if _is_retryable_http(error):
                logger.warning(
                    "served tokenizer at %s failed (HTTP %d) after retries",
                    self._tokenize_url,
                    status,
                )
            else:
                self._tokenize_unsupported = True
                logger.warning(
                    "served tokenizer at %s rejected the request (HTTP %d) — not a llama.cpp "
                    "server? Served token counts are off for this client",
                    self._tokenize_url,
                    status,
                )
            return None
        except (httpx.HTTPError, ValueError) as error:  # ValueError: a body that is not JSON
            logger.warning("served tokenizer at %s unreachable: %s", self._tokenize_url, error)
            return None
        tokens = body.get("tokens") if isinstance(body, dict) else None
        if not isinstance(tokens, list):
            logger.warning(
                "served tokenizer at %s answered without a token list", self._tokenize_url
            )
            return None
        return len(tokens)

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_ERRORS),
        wait=wait_exponential(multiplier=0.5, max=10),
        stop=stop_after_attempt(4),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def served_models(self) -> list[str]:
        """List the model ids the server reports at ``GET /v1/models``.

        The ``model`` field of a chat request is provenance, not routing:
        llama.cpp answers with whatever it has loaded and echoes the field
        back. This is how a caller learns what that is. llama.cpp serves
        one model and reports the path it was started with (``-m``) as the
        model's id, unless ``--alias`` renames it. Transient failures retry
        like the chat calls.

        Returns:
            The ids, in the server's order.

        Raises:
            openai.APIError: If the request still fails after retries.
        """
        return [model.id for model in self._client.models.list().data]

    @retry(
        retry=retry_if_exception(_is_retryable_http),
        wait=wait_exponential(multiplier=0.5, max=10),
        stop=stop_after_attempt(4),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _post_tokenize(self, text: str) -> object:
        """Send one ``/tokenize`` request, retrying transient failures.

        Args:
            text: The text to tokenize.

        Returns:
            The parsed response body (shape-checked by the caller).

        Raises:
            httpx.HTTPStatusError: On a non-2xx response (retried for
                5xx/429, then reraised).
            httpx.TransportError: On connection/timeout trouble after
                retries.
            ValueError: If the body is not JSON.
        """
        response = httpx.post(
            self._tokenize_url,
            json={"content": text},
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=_TOKENIZE_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        body: object = response.json()
        return body

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_ERRORS),
        wait=wait_exponential(multiplier=0.5, max=10),
        stop=stop_after_attempt(4),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _create_stream(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        *,
        max_tokens: int,
        temperature: float,
    ) -> Stream[ChatCompletionChunk]:
        """Open one streaming chat-completions request, retrying establishment.

        Args:
            messages: OpenAI-format chat messages.
            max_tokens: Generation cap for this request.
            temperature: Sampling temperature for this request.

        Returns:
            The established SDK stream (not yet consumed).
        """
        return self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True},
            # llama.cpp extension: put its `timings` counters on *every*
            # chunk, not just the last one — the live throughput readout.
            # Servers that don't know the field ignore it; the final chunk
            # carries `timings` regardless, so a backend that rejected it
            # outright would still lose only the live half.
            extra_body={"timings_per_token": True},
        )

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_ERRORS),
        wait=wait_exponential(multiplier=0.5, max=10),
        stop=stop_after_attempt(4),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _create(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        *,
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Send one chat-completions request, retrying transient failures.

        Args:
            messages: OpenAI-format chat messages.
            max_tokens: Generation cap for this request.
            temperature: Sampling temperature for this request.

        Returns:
            The assistant message's text content (``""`` when absent).
        """
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""


def _iter_stream_deltas(
    stream: Stream[ChatCompletionChunk],
    on_usage: Callable[[CompletionUsage], None] | None,
    on_timings: Callable[[GenerationTimings], None] | None = None,
) -> Generator[str, None, None]:
    """Yield text deltas from an established SDK stream, closing it on exit.

    Normalizes the two reasoning transports into one (see
    :meth:`LLMClient.generate_stream`): a non-standard ``reasoning_content``
    delta field is re-wrapped in synthesized ``<think>…</think>`` tags around
    the contiguous reasoning run.

    Args:
        stream: The established streaming response.
        on_usage: Optional callback for the final chunk's token usage.
        on_timings: Optional callback for llama.cpp's decode counters,
            fired per chunk that carries them (see
            :meth:`LLMClient.generate_stream`).

    Yields:
        Raw text deltas in generation order.
    """
    in_synthesized_think = False
    try:
        for chunk in stream:
            if chunk.usage is not None and on_usage is not None:
                on_usage(chunk.usage)
            if on_timings is not None and (timings := _parse_timings(chunk)) is not None:
                on_timings(timings)
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            # llama.cpp extension field — absent from the SDK model, so it
            # arrives via pydantic's extra="allow" attribute access.
            reasoning_content = getattr(delta, "reasoning_content", None)
            if reasoning_content:
                if not in_synthesized_think:
                    in_synthesized_think = True
                    yield _OPEN_THINK_TAG
                yield str(reasoning_content)
            if delta.content:
                if in_synthesized_think:
                    in_synthesized_think = False
                    yield _CLOSE_THINK_TAG
                yield delta.content
        if in_synthesized_think:
            # Generation ended while still reasoning: close the synthesized
            # block so the accumulated raw text stays well-formed.
            yield _CLOSE_THINK_TAG
    finally:
        stream.close()
