"""Unit tests for the infinity rerank client (spec_v2 §5.4).

The infinity ``/rerank`` HTTP surface is mocked with respx; the Cohere-
protocol request/response schema, the tenacity retry posture (a read
timeout is the one transport error that is not retried), and the
cross-encoder-only rejection are asserted against actual request payloads.

The module's token cap is tested here too. No test loads the reranker's
real tokenizer: ``truncate_rerank_tokens`` runs over the in-memory
``word_tokenizer`` (``conftest.py``), and the loader tests put a stand-in
where the ``tokenizers`` library would reach Hugging Face.
"""

import json
import logging
from collections.abc import Callable, Iterator

import httpx
import pytest
import respx
from tenacity import wait_none
from tokenizers import Tokenizer, normalizers

from varagity.models import rerank as rerank_module
from varagity.models.rerank import (
    RerankClient,
    RerankResult,
    rerank_cap_unit,
    truncate_rerank_tokens,
)

BASE_URL = "http://fake-infinity/v1"
ENDPOINT = f"{BASE_URL}/rerank"

# infinity's actual rejection message for a bi-encoder at /rerank
# (github.com/michaelfeil/infinity discussion #228).
NOT_A_RERANKER = "the loaded model cannot fulfill 'rerank'. options are {'embed'}"

# The real tokenizer loader, taken at import time: the conftest guard swaps
# the module attribute for every test, so the loader tests call it by this name.
load_rerank_tokenizer = rerank_module._rerank_tokenizer


def _client() -> RerankClient:
    return RerankClient(base_url=BASE_URL, api_key="test-key", model="test-reranker")


def _ok_response(request: httpx.Request) -> httpx.Response:
    """Score documents by reverse input position (last doc most relevant)."""
    payload = json.loads(request.content)
    results = [{"index": i, "relevance_score": float(i)} for i in range(len(payload["documents"]))]
    results.sort(key=lambda item: item["relevance_score"], reverse=True)
    if payload.get("top_n") is not None:
        results = results[: payload["top_n"]]
    return httpx.Response(
        200,
        json={
            "object": "rerank",
            "results": results,
            "model": payload["model"],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        },
    )


@pytest.fixture
def no_retry_wait() -> Iterator[None]:
    """Zero out the tenacity backoff so retry tests run instantly."""
    retrying = RerankClient._post.retry  # type: ignore[attr-defined]
    original = retrying.wait
    retrying.wait = wait_none()
    yield
    retrying.wait = original


class TestRequestSchema:
    @respx.mock
    def test_payload_carries_model_query_documents(self) -> None:
        route = respx.post(ENDPOINT).mock(side_effect=_ok_response)
        _client().rerank("what powers Aurora?", ["doc a", "doc b"], verbose=0)
        sent = json.loads(route.calls[0].request.content)
        assert sent["model"] == "test-reranker"
        assert sent["query"] == "what powers Aurora?"
        assert sent["documents"] == ["doc a", "doc b"]
        assert sent["return_documents"] is False
        assert "top_n" not in sent  # omitted → server scores every document

    @respx.mock
    def test_top_n_passed_through(self) -> None:
        route = respx.post(ENDPOINT).mock(side_effect=_ok_response)
        results = _client().rerank("q", ["a", "b", "c"], top_n=2, verbose=0)
        sent = json.loads(route.calls[0].request.content)
        assert sent["top_n"] == 2
        assert len(results) == 2

    @respx.mock
    def test_auth_header_carries_api_key(self) -> None:
        route = respx.post(ENDPOINT).mock(side_effect=_ok_response)
        _client().rerank("q", ["a"], verbose=0)
        assert route.calls[0].request.headers["authorization"] == "Bearer test-key"

    @respx.mock
    def test_empty_documents_make_no_request(self) -> None:
        route = respx.post(ENDPOINT).mock(side_effect=_ok_response)
        assert _client().rerank("q", [], verbose=0) == []
        assert route.call_count == 0


class TestResponseOrderingMap:
    @respx.mock
    def test_results_map_back_to_input_positions(self) -> None:
        """`index` is the 0-based position in the input list (Cohere protocol)."""
        respx.post(ENDPOINT).mock(side_effect=_ok_response)
        results = _client().rerank("q", ["worst", "middle", "best"], verbose=0)
        assert results == [
            RerankResult(index=2, relevance_score=2.0),
            RerankResult(index=1, relevance_score=1.0),
            RerankResult(index=0, relevance_score=0.0),
        ]

    @respx.mock
    def test_server_order_is_preserved(self) -> None:
        """The client returns the server's ordering verbatim (no re-sort)."""
        respx.post(ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                json={
                    "object": "rerank",
                    "results": [
                        {"index": 1, "relevance_score": 0.9},
                        {"index": 0, "relevance_score": 0.1},
                    ],
                    "model": "m",
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
        )
        results = _client().rerank("q", ["a", "b"], verbose=0)
        assert [result.index for result in results] == [1, 0]


class TestRetries:
    @respx.mock
    def test_retries_on_5xx_then_succeeds(self, no_retry_wait: None) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [
            httpx.Response(500, json={"error": "boom"}),
            _ok_response,
        ]
        results = _client().rerank("q", ["a"], verbose=0)
        assert len(results) == 1
        assert route.call_count == 2

    @respx.mock
    def test_retry_exhaustion_reraises_http_error(self, no_retry_wait: None) -> None:
        route = respx.post(ENDPOINT).mock(return_value=httpx.Response(500, json={"error": "x"}))
        with pytest.raises(httpx.HTTPStatusError):
            _client().rerank("q", ["a"], verbose=0)
        assert route.call_count == 4  # stop_after_attempt(4)

    @respx.mock
    def test_connect_errors_are_retried(self, no_retry_wait: None) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [
            httpx.ConnectError("refused"),
            _ok_response,
        ]
        results = _client().rerank("q", ["a"], verbose=0)
        assert len(results) == 1
        assert route.call_count == 2

    @respx.mock
    def test_connect_error_exhaustion_takes_four_attempts(self, no_retry_wait: None) -> None:
        """An unreachable server keeps the full retry budget, and its own error type."""
        route = respx.post(ENDPOINT).mock(side_effect=httpx.ConnectError("refused"))
        with pytest.raises(httpx.ConnectError):
            _client().rerank("q", ["a"], verbose=0)
        assert route.call_count == 4  # stop_after_attempt(4)

    @respx.mock
    def test_connect_timeouts_are_retried(self, no_retry_wait: None) -> None:
        """Only a *read* timeout fails fast; one while connecting is transient."""
        route = respx.post(ENDPOINT)
        route.side_effect = [
            httpx.ConnectTimeout("no route"),
            _ok_response,
        ]
        results = _client().rerank("q", ["a"], verbose=0)
        assert len(results) == 1
        assert route.call_count == 2


class TestReadTimeout:
    """A stopped rerank worker never answers, so retrying only waits longer."""

    @respx.mock
    def test_read_timeout_makes_one_attempt_and_names_the_fix(self, no_retry_wait: None) -> None:
        route = respx.post(ENDPOINT).mock(side_effect=httpx.ReadTimeout("timed out"))
        with pytest.raises(RuntimeError) as exc_info:
            _client().rerank("q", ["a"], verbose=0)
        assert route.call_count == 1
        assert str(exc_info.value) == (
            "no rerank response in 120 s — infinity's rerank worker may have stopped "
            "(GPU OOM); restart infinity-embeddings"
        )
        assert isinstance(exc_info.value.__cause__, httpx.ReadTimeout)


class TestCrossEncoderOnly:
    @respx.mock
    def test_non_cross_encoder_rejection_is_not_retried(self, no_retry_wait: None) -> None:
        """A bi-encoder misconfig fails the request once, with a clear message."""
        route = respx.post(ENDPOINT).mock(
            return_value=httpx.Response(400, json={"error": NOT_A_RERANKER})
        )
        with pytest.raises(ValueError, match="cross-encoder"):
            _client().rerank("q", ["a"], verbose=0)
        assert route.call_count == 1

    @respx.mock
    def test_rejection_message_names_model_and_server_error(self) -> None:
        respx.post(ENDPOINT).mock(return_value=httpx.Response(400, json={"error": NOT_A_RERANKER}))
        with pytest.raises(ValueError, match="test-reranker") as exc_info:
            _client().rerank("q", ["a"], verbose=0)
        assert "cannot fulfill" in str(exc_info.value)  # server's reason surfaced


class TestVerbose:
    @respx.mock
    def test_invalid_verbose_raises_before_any_request(self) -> None:
        route = respx.post(ENDPOINT).mock(side_effect=_ok_response)
        with pytest.raises(ValueError, match="verbose"):
            _client().rerank("q", ["a"], verbose=5)
        assert route.call_count == 0


class TestSettingsDefaults:
    def test_defaults_resolve_from_settings(self, settings_env) -> None:  # type: ignore[no-untyped-def]
        settings_env(
            RERANK_MODEL="BAAI/bge-reranker-v2-m3",
            RERANK_API_URL="http://somewhere:8081/v1/",
            RERANK_API_KEY="k",
        )
        client = RerankClient()
        assert client.model == "BAAI/bge-reranker-v2-m3"
        assert client._base_url == "http://somewhere:8081/v1"  # trailing slash stripped


class TestTruncateRerankTokens:
    """Over ``word_tokenizer``: a token is a whitespace-separated word."""

    def test_text_within_budget_is_unchanged(self, word_tokenizer: Tokenizer) -> None:
        assert truncate_rerank_tokens("one two three", 3) == "one two three"

    def test_cuts_where_the_last_kept_token_ends(self, word_tokenizer: Tokenizer) -> None:
        """A prefix of the input: no trailing space, nothing re-spelled."""
        assert truncate_rerank_tokens("one  two\nthree four", 3) == "one  two\nthree"

    def test_zero_budget_returns_empty(self, word_tokenizer: Tokenizer) -> None:
        assert truncate_rerank_tokens("one two", 0) == ""

    def test_negative_budget_raises(self) -> None:
        with pytest.raises(ValueError, match="max_tokens"):
            truncate_rerank_tokens("anything", -1)

    def test_without_a_tokenizer_it_keeps_that_many_characters(self) -> None:
        """The conftest guard: no tokenizer loads, so the budget counts characters."""
        assert truncate_rerank_tokens("x" * 100, 10) == "x" * 10
        assert truncate_rerank_tokens("short", 10) == "short"

    def test_cut_is_checked_by_encoding_it_again(self, word_tokenizer: Tokenizer) -> None:
        """One character can be several tokens, and offsets alone would keep them all.

        The normalizer spells ``&`` out as three words, each a token whose
        offsets are the ``&``'s one position. Cutting ``x & y z`` after its
        third token (or its second) lands after the ``&`` and keeps
        ``x and also too``: four tokens. Only ``x`` fits a budget of three.
        """
        word_tokenizer.normalizer = normalizers.Replace("&", "and also too")
        assert truncate_rerank_tokens("x & y z", 3) == "x"
        assert truncate_rerank_tokens("x & y z", 4) == "x &"  # four tokens, exactly the budget

    def test_returns_empty_when_no_prefix_fits(self, word_tokenizer: Tokenizer) -> None:
        """The first character alone is already over the budget."""
        word_tokenizer.normalizer = normalizers.Replace("&", "and also too")
        assert truncate_rerank_tokens("& x", 2) == ""


class TestRerankCapUnit:
    """What the cap counted in, for a caller that reports how much it cut."""

    def test_tokens_when_the_tokenizer_is_loaded(self, word_tokenizer: Tokenizer) -> None:
        assert rerank_cap_unit() == "tokens"

    def test_chars_when_it_could_not_be(self) -> None:
        """The conftest guard: no tokenizer loads, as on a machine that is offline."""
        assert rerank_cap_unit() == "chars"


class _Hub:
    """Stands in for ``tokenizers.Tokenizer``: answers ``from_pretrained`` without a network."""

    def __init__(self, outcome: Tokenizer | Exception) -> None:
        self.outcome = outcome
        self.requested: list[str] = []

    def from_pretrained(self, name: str) -> Tokenizer:
        self.requested.append(name)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.fixture
def fresh_tokenizer_cache() -> Iterator[None]:
    """Clear the loader's one-per-process cache around a test."""
    load_rerank_tokenizer.cache_clear()
    yield
    load_rerank_tokenizer.cache_clear()


@pytest.mark.usefixtures("fresh_tokenizer_cache")
class TestRerankTokenizerLoader:
    """The real loader, with ``_Hub`` where the library would reach Hugging Face.

    ``word_tokenizer`` is here only as a tokenizer to hand back.
    """

    def test_loads_the_served_model_once(
        self,
        settings_env: Callable[..., None],
        monkeypatch: pytest.MonkeyPatch,
        word_tokenizer: Tokenizer,
    ) -> None:
        settings_env(RERANK_MODEL="acme/some-reranker")
        hub = _Hub(word_tokenizer)
        monkeypatch.setattr(rerank_module, "Tokenizer", hub)
        assert load_rerank_tokenizer() is word_tokenizer
        assert load_rerank_tokenizer() is word_tokenizer
        assert hub.requested == ["acme/some-reranker"]  # the second call is the cached one

    def test_switches_off_truncation_and_padding(
        self,
        settings_env: Callable[..., None],
        monkeypatch: pytest.MonkeyPatch,
        word_tokenizer: Tokenizer,
    ) -> None:
        """A tokenizer file that truncates or pads would make every count wrong."""
        settings_env(RERANK_MODEL="acme/some-reranker")
        word_tokenizer.enable_truncation(max_length=2)
        word_tokenizer.enable_padding(length=8)
        monkeypatch.setattr(rerank_module, "Tokenizer", _Hub(word_tokenizer))
        tokenizer = load_rerank_tokenizer()
        assert tokenizer is not None
        assert len(tokenizer.encode("one two three four").ids) == 4  # not 2, not 8

    def test_load_failure_returns_none_and_warns_once(
        self,
        settings_env: Callable[..., None],
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        settings_env(RERANK_MODEL="acme/some-reranker")
        hub = _Hub(OSError("offline"))
        monkeypatch.setattr(rerank_module, "Tokenizer", hub)
        with caplog.at_level(logging.WARNING):
            assert load_rerank_tokenizer() is None
            assert load_rerank_tokenizer() is None
        warnings = [r for r in caplog.records if "counting characters" in r.getMessage()]
        assert len(warnings) == 1  # lru_cache makes the failure (and its warning) one-time
        assert "acme/some-reranker" in warnings[0].getMessage()
        assert hub.requested == ["acme/some-reranker"]
