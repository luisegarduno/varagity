"""Shared fixtures for all test layers."""

from collections.abc import Callable, Iterator

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from varagity.config import get_settings
from varagity.models import rerank


@pytest.fixture(autouse=True)
def rerank_tokenizer_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test off Hugging Face: the reranker's tokenizer never loads.

    ``RerankedRetriever.retrieve`` caps each rerank document, and the
    question, in the reranker's own tokens, and the tokenizer behind that
    count downloads from Hugging Face on first use. With the loader
    returning ``None`` the caps count characters instead, which is their
    fallback and what every test that reaches ``retrieve`` runs on. Tests
    of the token caps ask for ``word_tokenizer``.
    """
    monkeypatch.setattr(rerank, "_rerank_tokenizer", lambda: None)


@pytest.fixture
def word_tokenizer(monkeypatch: pytest.MonkeyPatch) -> Tokenizer:
    """Give the rerank cap a tokenizer that counts whitespace-separated words.

    It is built in memory, so nothing downloads, and one token per word
    lets a test read its token counts off its strings. It stands in for the
    loader for the length of the test, in place of
    ``rerank_tokenizer_unavailable``.

    Returns:
        The tokenizer, for a test that needs to change it.
    """
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    monkeypatch.setattr(rerank, "_rerank_tokenizer", lambda: tokenizer)
    return tokenizer


@pytest.fixture
def settings_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., None]]:
    """Override settings via env vars and reset the settings cache.

    Environment variables take precedence over the repo-root ``.env`` in
    pydantic-settings, so this gives tests hermetic control even on a
    machine whose ``.env`` exists. The cache is cleared on entry and exit.

    Two settings are neutralized up front to keep that promise, because a
    developer ``.env`` breaks tests that pass in CI (which has no ``.env``
    at all):

    - ``GRAPH_HANDLE_NAMES_FILE`` naming the container's contacts file makes
      ``varagity.config.Settings.graph_handle_name_map`` *raise*
      wherever that path doesn't exist, failing every message-parsing test.
      The eval harness pins the same setting empty for the same reason.
    - ``RETRIEVAL_METHOD=reranked`` makes config validation reject the small
      rerank pools tests pin (``TOP_K`` must fit in ``RERANK_CANDIDATES``),
      and breaks tests asserting the default method. It is held at the
      default, ``hybrid``.

    Tests that exercise either setting pass their own value, which wins.
    """
    monkeypatch.setenv("GRAPH_HANDLE_NAMES_FILE", "")
    monkeypatch.setenv("RETRIEVAL_METHOD", "hybrid")

    def _set(**values: object) -> None:
        for name, value in values.items():
            monkeypatch.setenv(name, str(value))
        get_settings.cache_clear()

    get_settings.cache_clear()
    yield _set
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def prefect_harness() -> Iterator[None]:
    """Run flows against one ephemeral Prefect API for the whole process.

    Under xdist that is one per worker that reaches a flow-running test.
    Prefect 3.7.8 picks the port before its server binds it, so two workers
    can, rarely, share one server and fail once its owner stops it; a rerun
    clears that.
    """
    # Imported here, so only runs whose tests import Prefect pay its ~4 s import.
    from prefect.testing.utilities import prefect_test_harness

    # 60 s, not the default 30: a start took ~12 s with 12 workers and ~20 s
    # with 24, and Prefect's xdist reports (#16397, #20247) settled on 60.
    with prefect_test_harness(server_startup_timeout=60):
        yield
