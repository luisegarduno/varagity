"""Unit tests for the infinity rerank client (spec_v2 §5.4).

The infinity ``/rerank`` HTTP surface is mocked with respx; the Cohere-
protocol request/response schema, the tenacity retry posture (a read
timeout is the one transport error that is not retried), and the
cross-encoder-only rejection are asserted against actual request payloads.

The module's token cap is tested here too. No test loads the reranker's
real tokenizer: ``truncate_rerank_tokens`` runs over the in-memory
``word_tokenizer`` (``conftest.py``), and the loader tests put a stand-in
where the ``tokenizers`` library would reach Hugging Face, and measure the
retry cool-down on a clock they move by hand. A ``tokenizer.json`` the
loader reads from disk is one a test saves to its ``tmp_path``.
"""

import json
import logging
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest
import respx
from tenacity import wait_none
from tokenizers import Tokenizer, normalizers
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from varagity.config import Settings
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

MODEL = "acme/some-reranker"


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
    """Stands in for ``tokenizers.Tokenizer``: answers ``from_pretrained`` without a network.

    A test changes ``outcome`` to end an outage, or to start one.
    ``from_file`` reads the file for real, as the library would.
    """

    def __init__(self, outcome: Tokenizer | Exception) -> None:
        self.outcome = outcome
        self.requested: list[str] = []
        self.files: list[str] = []

    def from_pretrained(self, name: str) -> Tokenizer:
        self.requested.append(name)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    def from_file(self, path: str) -> Tokenizer:
        self.files.append(path)
        return Tokenizer.from_file(path)


class _SlowHub(_Hub):
    """A ``_Hub`` whose load runs until the test lets it end, like a slow download."""

    def __init__(self, outcome: Tokenizer | Exception) -> None:
        super().__init__(outcome)
        self.loading = threading.Event()  # set once a load is under way
        self.finish = threading.Event()  # set by the test to let the load end

    def from_pretrained(self, name: str) -> Tokenizer:
        self.loading.set()
        # Bounded: a loader that makes a call queue behind this load then fails
        # its test instead of hanging it.
        self.finish.wait(timeout=5)
        return super().from_pretrained(name)


class _Clock:
    """A monotonic clock that moves only when the test moves it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock() -> Iterator[_Clock]:
    """Start the real loader afresh, its cool-down measured on a clock the test moves."""
    clock = _Clock()
    rerank_module._reset_rerank_tokenizer(clock)
    yield clock
    rerank_module._reset_rerank_tokenizer()


@pytest.fixture
def hub(settings_env: Callable[..., None], monkeypatch: pytest.MonkeyPatch) -> _Hub:
    """Put a ``_Hub`` where the loader reaches Hugging Face, in an outage until a test ends it.

    ``RERANK_TOKENIZER`` is held empty, which is unset to the loader, so it
    loads ``MODEL`` whatever a developer ``.env`` says.
    """
    settings_env(RERANK_MODEL=MODEL, RERANK_TOKENIZER="")
    hub = _Hub(OSError("offline"))
    monkeypatch.setattr(rerank_module, "Tokenizer", hub)
    return hub


def _save_word_tokenizer(path: Path) -> Path:
    """Save a one-token-per-word tokenizer that truncates to 2 and pads to 8, as a file may.

    Args:
        path: Where to write the ``tokenizer.json``.

    Returns:
        ``path``.
    """
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer.enable_truncation(max_length=2)
    tokenizer.enable_padding(length=8)
    tokenizer.save(str(path))
    return path


def _rerank_logs(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == rerank_module.logger.name]


@pytest.mark.usefixtures("clock")
class TestRerankTokenizerLoader:
    """The real loader, with ``_Hub`` where the library would reach Hugging Face.

    ``word_tokenizer`` is here only as a tokenizer to hand back.
    """

    def test_loads_the_served_model_once(
        self,
        hub: _Hub,
        clock: _Clock,
        caplog: pytest.LogCaptureFixture,
        word_tokenizer: Tokenizer,
    ) -> None:
        hub.outcome = word_tokenizer
        with caplog.at_level(logging.DEBUG, logger=rerank_module.logger.name):
            assert load_rerank_tokenizer() is word_tokenizer
            clock.advance(86_400)  # a success never expires
            assert load_rerank_tokenizer() is word_tokenizer
        assert hub.requested == [MODEL]  # the second call is the kept one
        assert _rerank_logs(caplog) == []  # nothing failed, so nothing to say

    def test_asks_for_rerank_tokenizer_when_it_is_set(
        self, hub: _Hub, settings_env: Callable[..., None], word_tokenizer: Tokenizer
    ) -> None:
        """RERANK_MODEL may be a served alias; RERANK_TOKENIZER names the repo instead."""
        settings_env(RERANK_TOKENIZER="acme/the-reranker-repo")
        hub.outcome = word_tokenizer
        assert load_rerank_tokenizer() is word_tokenizer
        assert hub.requested == ["acme/the-reranker-repo"]

    @pytest.mark.parametrize("unset", [None, ""], ids=["none", "empty"])
    def test_asks_for_the_served_model_while_rerank_tokenizer_is_unset(
        self,
        hub: _Hub,
        monkeypatch: pytest.MonkeyPatch,
        word_tokenizer: Tokenizer,
        unset: str | None,
    ) -> None:
        """The default, None, and an empty value in .env both mean RERANK_MODEL."""
        settings = Settings(_env_file=None, RERANK_MODEL=MODEL, RERANK_TOKENIZER=unset)
        monkeypatch.setattr(rerank_module, "get_settings", lambda: settings)
        hub.outcome = word_tokenizer
        assert load_rerank_tokenizer() is word_tokenizer
        assert hub.requested == [MODEL]

    def test_a_tokenizer_json_path_is_read_from_disk_with_truncation_and_padding_off(
        self, hub: _Hub, settings_env: Callable[..., None], tmp_path: Path
    ) -> None:
        """An offline host's way around Hugging Face, with the same count the cap relies on."""
        path = _save_word_tokenizer(tmp_path / "tokenizer.json")
        on_disk = Tokenizer.from_file(str(path))
        assert on_disk.truncation is not None  # the file asks for truncation
        assert on_disk.padding is not None  # and for padding
        settings_env(RERANK_TOKENIZER=str(path))

        tokenizer = load_rerank_tokenizer()

        assert tokenizer is not None
        assert (tokenizer.truncation, tokenizer.padding) == (None, None)
        assert len(tokenizer.encode("one two three four").ids) == 4  # not 2, not 8
        assert hub.files == [str(path)]
        assert hub.requested == []  # Hugging Face is never asked

    def test_switches_off_truncation_and_padding(
        self, hub: _Hub, word_tokenizer: Tokenizer
    ) -> None:
        """A tokenizer file that truncates or pads would make every count wrong."""
        word_tokenizer.enable_truncation(max_length=2)
        word_tokenizer.enable_padding(length=8)
        hub.outcome = word_tokenizer
        tokenizer = load_rerank_tokenizer()
        assert tokenizer is not None
        assert len(tokenizer.encode("one two three four").ids) == 4  # not 2, not 8

    def test_no_attempt_during_the_cool_down(
        self, hub: _Hub, clock: _Clock, word_tokenizer: Tokenizer
    ) -> None:
        """A failed load holds off the next for 30 s, even once Hugging Face is back."""
        assert load_rerank_tokenizer() is None
        hub.outcome = word_tokenizer
        clock.advance(29)
        assert load_rerank_tokenizer() is None
        assert load_rerank_tokenizer() is None
        assert hub.requested == [MODEL]

    def test_a_failure_is_retried_after_its_cool_down_and_the_success_kept(
        self, hub: _Hub, clock: _Clock, word_tokenizer: Tokenizer
    ) -> None:
        """An outage at the first load no longer leaves the cap on characters until a restart."""
        assert load_rerank_tokenizer() is None
        hub.outcome = word_tokenizer  # the outage ends
        clock.advance(30)
        assert load_rerank_tokenizer() is word_tokenizer
        hub.outcome = OSError("offline again")
        clock.advance(86_400)
        assert load_rerank_tokenizer() is word_tokenizer
        assert hub.requested == [MODEL, MODEL]

    def test_the_cool_down_doubles_with_each_failure_up_to_five_minutes(
        self, hub: _Hub, clock: _Clock
    ) -> None:
        assert load_rerank_tokenizer() is None  # attempt 1
        for cool_down in (30, 60, 120, 240, 300, 300):
            attempts = len(hub.requested)
            clock.advance(cool_down - 1)
            assert load_rerank_tokenizer() is None
            assert len(hub.requested) == attempts, f"retried inside a {cool_down} s cool-down"
            clock.advance(1)
            assert load_rerank_tokenizer() is None
            assert len(hub.requested) == attempts + 1, f"no retry after a {cool_down} s cool-down"

    def test_a_call_during_a_load_counts_characters_without_waiting(
        self,
        settings_env: Callable[..., None],
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        word_tokenizer: Tokenizer,
    ) -> None:
        """A slow download holds the lock; a question arriving meanwhile doesn't queue behind it."""
        settings_env(RERANK_MODEL=MODEL, RERANK_TOKENIZER="")
        hub = _SlowHub(word_tokenizer)
        monkeypatch.setattr(rerank_module, "Tokenizer", hub)
        monkeypatch.setattr(rerank_module, "_rerank_tokenizer", load_rerank_tokenizer)
        loaded: list[Tokenizer | None] = []
        loader = threading.Thread(target=lambda: loaded.append(load_rerank_tokenizer()))
        with caplog.at_level(logging.DEBUG, logger=rerank_module.logger.name):
            loader.start()
            try:
                assert hub.loading.wait(timeout=5)
                # The load is still running: these calls answer at once, without it.
                assert load_rerank_tokenizer() is None
                assert truncate_rerank_tokens("one two three", 3) == "one"  # characters
                assert rerank_cap_unit() == "chars"
            finally:
                hub.finish.set()
                loader.join(timeout=5)
        assert loaded == [word_tokenizer]
        assert truncate_rerank_tokens("one two three", 3) == "one two three"  # tokens from now on
        assert rerank_cap_unit() == "tokens"
        assert hub.requested == [MODEL]  # the calls that found the load running made none
        assert _rerank_logs(caplog) == []  # finding the load running is no failure to warn of

    def test_every_failed_attempt_warns_when_the_next_is_and_why(
        self, hub: _Hub, clock: _Clock, caplog: pytest.LogCaptureFixture
    ) -> None:
        hub.outcome = OSError("429 Too Many\nRequests")
        with caplog.at_level(logging.WARNING, logger=rerank_module.logger.name):
            assert load_rerank_tokenizer() is None
            clock.advance(10)
            assert load_rerank_tokenizer() is None  # cooling down: no attempt, so no warning
            clock.advance(20)
            assert load_rerank_tokenizer() is None
        records = _rerank_logs(caplog)
        assert [record.levelno for record in records] == [logging.WARNING, logging.WARNING]
        first, second = (record.getMessage() for record in records)
        assert first.startswith(
            f"reranker tokenizer from {MODEL!r} did not load (attempt 1: OSError: 429 Too Many "
            "Requests). The rerank length cap counts characters until the next attempt, made "
            "at its first use 30 s or more from now. Counting characters usually trims more "
            "than it needs to, but it is no hard bound in tokens: a character the tokenizer's "
            "normalizer expands becomes several. Likely causes: "
        )
        for cause in (
            "no network",
            "Hugging Face unreachable or rate-limiting",
            "no write access to the Hugging Face cache",
            # RERANK_TOKENIZER is unset: what to set if RERANK_MODEL is an alias.
            "RERANK_MODEL is not a Hugging Face repo id (a renamed served alias, say: then set "
            "RERANK_TOKENIZER to the reranker's repo id, or to the path of its tokenizer.json)",
        ):
            assert cause in first
        assert "(attempt 2: OSError: 429 Too Many Requests)" in second
        assert "its first use 60 s or more from now" in second
        assert second.endswith("The traceback is with attempt 1's warning")
        # The traceback goes out once, with the first warning.
        assert records[0].exc_info
        assert not records[1].exc_info
        assert caplog.text.count("Traceback (most recent call last)") == 1

    def test_with_rerank_tokenizer_set_the_warning_names_it_and_blames_it(
        self,
        hub: _Hub,
        settings_env: Callable[..., None],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """No advice to set what is already set: its value is the suspect now."""
        settings_env(RERANK_TOKENIZER="acme/no-such-repo")
        hub.outcome = OSError("404 Client Error")
        with caplog.at_level(logging.WARNING, logger=rerank_module.logger.name):
            assert load_rerank_tokenizer() is None
        [warning] = _rerank_logs(caplog)
        message = warning.getMessage()
        assert message.startswith(
            "reranker tokenizer from 'acme/no-such-repo' did not load "
            "(attempt 1: OSError: 404 Client Error)."
        )
        assert message.endswith(
            "Likely causes: no network, Hugging Face unreachable or rate-limiting, no write "
            "access to the Hugging Face cache, or RERANK_TOKENIZER is neither a Hugging Face "
            "repo id nor the path of an existing file"
        )
        assert "RERANK_MODEL" not in message
        assert hub.requested == ["acme/no-such-repo"]

    def test_a_file_that_does_not_load_is_not_blamed_on_the_network(
        self,
        hub: _Hub,
        settings_env: Callable[..., None],
        caplog: pytest.LogCaptureFixture,
        tmp_path: Path,
    ) -> None:
        """A path to an existing file never reaches Hugging Face, so the file is the suspect."""
        path = tmp_path / "tokenizer.json"
        path.write_text("not a tokenizer")
        settings_env(RERANK_TOKENIZER=str(path))
        with caplog.at_level(logging.WARNING, logger=rerank_module.logger.name):
            assert load_rerank_tokenizer() is None
        [warning] = _rerank_logs(caplog)
        message = warning.getMessage()
        assert message.startswith(
            f"reranker tokenizer from {str(path)!r} did not load (attempt 1: "
        )
        assert message.endswith(
            "Likely cause: the file is not a tokenizer.json this process can read"
        )
        assert (hub.files, hub.requested) == ([str(path)], [])

    def test_the_first_success_after_a_failure_says_the_cap_counts_tokens_again(
        self,
        hub: _Hub,
        clock: _Clock,
        caplog: pytest.LogCaptureFixture,
        word_tokenizer: Tokenizer,
    ) -> None:
        with caplog.at_level(logging.INFO, logger=rerank_module.logger.name):
            assert load_rerank_tokenizer() is None
            clock.advance(30)
            assert load_rerank_tokenizer() is None
            hub.outcome = word_tokenizer
            clock.advance(60)
            assert load_rerank_tokenizer() is word_tokenizer
            assert load_rerank_tokenizer() is word_tokenizer  # said once, not on every call
        infos = [record for record in _rerank_logs(caplog) if record.levelno == logging.INFO]
        assert [record.getMessage() for record in infos] == [
            f"reranker tokenizer from {MODEL!r} loaded on attempt 3; the rerank length cap "
            "counts tokens again"
        ]

    def test_the_cap_unit_changes_to_tokens_once_a_retry_succeeds_and_never_back(
        self,
        hub: _Hub,
        clock: _Clock,
        monkeypatch: pytest.MonkeyPatch,
        word_tokenizer: Tokenizer,
    ) -> None:
        monkeypatch.setattr(rerank_module, "_rerank_tokenizer", load_rerank_tokenizer)
        assert rerank_cap_unit() == "chars"
        assert truncate_rerank_tokens("one two three", 3) == "one"
        hub.outcome = word_tokenizer
        clock.advance(30)
        assert rerank_cap_unit() == "tokens"
        assert truncate_rerank_tokens("one two three", 3) == "one two three"
        hub.outcome = OSError("offline again")
        clock.advance(86_400)
        assert rerank_cap_unit() == "tokens"
        assert hub.requested == [MODEL, MODEL]
