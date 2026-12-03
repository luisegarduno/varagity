"""Unit tests for the strategy table and the loop that runs it (spec §16).

The table is pinned the way ``test_config.py`` pins the registry
vocabularies: its keys, the six, the views derived from it, and what each of
today's rows is wired to. ``measure_strategies`` is then driven by scripted
rows, a recording ingest and a hand-advanced clock, so its timeline and
every ``seconds`` it reports are exact. The rerank caps a run records
(``RerankCapWatch``) are read on scripted units. Last, ``run_matrix`` runs
the real table end to end over faked stores and model clients: the live run
needs Docker and the GPU services, so this is the one place the whole
runner executes without them.
"""

import json
import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any

import pytest

from tests.unit.test_corpus_gauges import FakeClock
from tests.unit.test_eval_metrics import ScriptedRetriever, _entry
from tests.unit.test_hyde import PASSAGE_VECTOR, QUERY_VECTOR, FakeEmbeddings, FakeLLM
from tests.unit.test_reranked import FakeRerank
from tests.unit.test_retrieval import FakeBM25, FakeStore
from varagity.chunking import CHUNKER_REGISTRY
from varagity.config import Settings, get_settings
from varagity.eval import evaluate
from varagity.eval.containers import EphemeralStores
from varagity.eval.evaluate import (
    K_VALUES,
    PINNED_EVAL_SETTINGS,
    SWEEP_RETRIEVAL_CONFIGS,
    RerankCapWatch,
    StrategyRun,
    measure_strategies,
    pinned_eval_settings,
    run_matrix,
)
from varagity.eval.strategies import (
    CONTEXTUAL_INDEX,
    INDEXES,
    NO_LLM_PER_QUERY,
    NONCONTEXTUAL_INDEX,
    STRATEGIES,
    SWEEP_STRATEGIES,
    EvalIndex,
    RetrieverDeps,
    Strategy,
    config_key,
)
from varagity.ingest.loader import IngestSummary
from varagity.models.rerank import RerankResult
from varagity.retrieval.base import Retriever
from varagity.stores.bm25_store import BM25Hit
from varagity.stores.records import RetrievedChunk, content_hash, derive_doc_id

# ── the table ────────────────────────────────────────────────────────────

# The matrix's config keys from before the strategy table. Result files and
# their readers know these names, so the table must keep yielding them.
KEYS_BEFORE_THE_TABLE = (
    "semantic_noncontextual",
    "semantic_contextual",
    "bm25_contextual",
    "hybrid_contextual",
    "hybrid_rerank_contextual",
    "hyde_contextual",
    "hyde_rerank_contextual",
)


def table_configs(
    strategies: Sequence[Strategy] = STRATEGIES, indexes: Sequence[EvalIndex] = INDEXES
) -> list[str]:
    """Every config key the rows yield, index by index: the order a run reports."""
    return [
        config_key(strategy, index)
        for index in indexes
        for strategy in strategies
        if index.key in strategy.indexes
    ]


class TestStrategyTable:
    def test_keys_are_unique_and_rows_list_only_declared_indexes(self) -> None:
        strategy_keys = [strategy.key for strategy in STRATEGIES]
        index_keys = [index.key for index in INDEXES]
        configs = table_configs()
        assert len(set(strategy_keys)) == len(strategy_keys)
        assert len(set(index_keys)) == len(index_keys)
        assert len(set(configs)) == len(configs)
        for strategy in STRATEGIES:
            assert strategy.indexes, strategy.key
            assert set(strategy.indexes) <= set(index_keys), strategy.key

    def test_the_index_without_blurbs_comes_first(self) -> None:
        assert INDEXES == (NONCONTEXTUAL_INDEX, CONTEXTUAL_INDEX)
        assert [(index.key, index.label, index.contextualize) for index in INDEXES] == [
            ("noncontextual", "non-contextual index", False),
            ("contextual", "contextual index", True),
        ]

    def test_the_six_are_three_strategies_on_both_indexes(self) -> None:
        six = [strategy for strategy in STRATEGIES if strategy.six]
        assert [strategy.key for strategy in six] == ["semantic", "hybrid", "hybrid_rerank"]
        assert table_configs(six) == [
            "semantic_noncontextual",
            "hybrid_noncontextual",
            "hybrid_rerank_noncontextual",
            "semantic_contextual",
            "hybrid_contextual",
            "hybrid_rerank_contextual",
        ]

    def test_the_matrix_keys_from_before_the_table_still_come_out_of_it(self) -> None:
        assert set(KEYS_BEFORE_THE_TABLE) <= set(table_configs())

    def test_the_views_are_derived_from_the_rows(self) -> None:
        without_llm = tuple(strategy for strategy in STRATEGIES if not strategy.llm_per_query)
        assert without_llm == NO_LLM_PER_QUERY
        contextual = tuple(
            strategy for strategy in without_llm if CONTEXTUAL_INDEX.key in strategy.indexes
        )
        assert contextual == SWEEP_STRATEGIES
        # Only the HyDE rows generate per question, so only they drop out.
        assert [s.key for s in STRATEGIES if s.llm_per_query] == ["hyde", "hyde_rerank"]
        assert SWEEP_RETRIEVAL_CONFIGS == (
            "semantic",
            "bm25",
            "hybrid",
            "hybrid_rerank",
            "hybrid_rerank_content_only",
        )


# ── what each row builds ─────────────────────────────────────────────────

DOC_ID = "doc0000000000aaa"
QUERY = "what powers Aurora?"


def stored_chunk(i: int) -> RetrievedChunk:
    """One chunk of a contextual index: its content and its blurb."""
    return RetrievedChunk(
        chunk_id=f"{DOC_ID}::{i}",
        doc_id=DOC_ID,
        original_index=i,
        content=f"chunk content {i}",
        context=f"blurb {i}",
        metadata={"source": "/abs/corpus/a.md", "file_name": "a.md", "page": None},
        score=0.9 - i / 10,
    )


class IndexedStore(FakeStore):
    """The retrieval fake, plus the eval harness's two other reads of an index, and ANALYZE.

    ``events`` records, in order, every ``analyze`` and every ``read`` of the
    index (a search, a hydration, or one of those two reads). A test's fake
    ingest adds its own entries, so the order of the steps can be read off
    one list.
    """

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        super().__init__(chunks)
        self.events: list[str] = []

    def analyze(self) -> None:
        self.events.append("analyze")

    def search(
        self, query_vector: list[float], k: int, verbose: int | None = None
    ) -> list[RetrievedChunk]:
        self.events.append("read")
        return super().search(query_vector, k, verbose)

    def fetch_by_identity(
        self, keys: list[tuple[str, int]]
    ) -> dict[tuple[str, int], RetrievedChunk]:
        self.events.append("read")
        return super().fetch_by_identity(keys)

    def document_n_chunks(self, doc_id: str) -> int | None:
        self.events.append("read")
        return sum(chunk.doc_id == doc_id for chunk in self.chunks) or None

    def document_chunks(self, doc_id: str) -> list[RetrievedChunk]:
        self.events.append("read")
        return [chunk for chunk in self.chunks if chunk.doc_id == doc_id]


def steps(events: list[str]) -> list[str]:
    """``events`` with each run of one event collapsed: the order of the steps."""
    return [event for event, _ in groupby(events)]


@dataclass
class FakeServices:
    """One eval run's stores and model clients: all faked, all recording."""

    store: IndexedStore
    bm25: FakeBM25
    embeddings: FakeEmbeddings
    rerank: FakeRerank
    llm: FakeLLM

    @property
    def stores(self) -> EphemeralStores:
        return EphemeralStores(
            store=self.store,  # type: ignore[arg-type]
            bm25=self.bm25,  # type: ignore[arg-type]
            pg_conninfo="",
            es_url="",
        )

    @property
    def deps(self) -> RetrieverDeps:
        return RetrieverDeps(
            stores=self.stores,
            embeddings=self.embeddings,  # type: ignore[arg-type]
            rerank=self.rerank,  # type: ignore[arg-type]
            llm=self.llm,  # type: ignore[arg-type]
        )


class ScriptedCapUnit:
    """Stands in for ``rerank_cap_unit``: answers from a script, noting each reading.

    ``reranks_before`` holds, per reading, how many rerank calls ``rerank``
    had taken by then, so a test can place the readings around the rerank
    rows. Reading past the end of the script fails the test.
    """

    def __init__(self, rerank: FakeRerank, answers: Sequence[str]) -> None:
        self._rerank = rerank
        self._answers = list(answers)
        self.reranks_before: list[int] = []

    def __call__(self) -> str:
        reading = len(self.reranks_before)
        assert reading < len(self._answers), "the cap's unit was read once too often"
        self.reranks_before.append(len(self._rerank.calls))
        return self._answers[reading]


def fake_services(chunks: list[RetrievedChunk]) -> FakeServices:
    """Fakes over one index: every search returns ``chunks``, in order."""
    return FakeServices(
        store=IndexedStore(chunks),
        bm25=FakeBM25(
            [
                BM25Hit(
                    doc_id=chunk.doc_id,
                    original_index=chunk.original_index,
                    content=chunk.content,
                    contextualized_content=chunk.content,
                    score=float(len(chunks) - rank),
                )
                for rank, chunk in enumerate(chunks)
            ]
        ),
        embeddings=FakeEmbeddings(),
        rerank=FakeRerank(
            [
                RerankResult(index=rank, relevance_score=1.0 - rank / 10)
                for rank in range(len(chunks))
            ]
        ),
        llm=FakeLLM(),
    )


@dataclass(frozen=True)
class Wiring:
    """What one retrieval through a row's retriever must reach.

    Attributes:
        dense: The vector the dense arm searches with (``None``: it never
            searches).
        sparse: Whether BM25 is searched.
        reranked: The documents the cross-encoder judges (``None``: it is
            never asked).
        llm_calls: LLM generations per question.
    """

    dense: list[float] | None
    sparse: bool
    reranked: list[str] | None = None
    llm_calls: int = 0


CONTENT_ONLY = ["chunk content 0", "chunk content 1"]
CONTENT_AND_BLURB = [
    "chunk content 0\n\nContext: blurb 0",
    "chunk content 1\n\nContext: blurb 1",
]

# Today's rows. A new row passes without an entry here (it must still build
# a Retriever, below); a renamed or re-wired one fails.
WIRING: dict[str, Wiring] = {
    "semantic": Wiring(dense=QUERY_VECTOR, sparse=False),
    "bm25": Wiring(dense=None, sparse=True),
    "hybrid": Wiring(dense=QUERY_VECTOR, sparse=True),
    "hybrid_rerank": Wiring(dense=QUERY_VECTOR, sparse=True, reranked=CONTENT_AND_BLURB),
    "hybrid_rerank_content_only": Wiring(dense=QUERY_VECTOR, sparse=True, reranked=CONTENT_ONLY),
    # HyDE redirects the dense arm only: it searches with the passage's vector.
    "hyde": Wiring(dense=PASSAGE_VECTOR, sparse=True, llm_calls=1),
    "hyde_rerank": Wiring(
        dense=PASSAGE_VECTOR, sparse=True, reranked=CONTENT_AND_BLURB, llm_calls=1
    ),
}


@pytest.mark.usefixtures("settings_env")
class TestBuilders:
    def test_every_row_builds_a_retriever_from_fake_dependencies(self) -> None:
        deps = fake_services([stored_chunk(0)]).deps
        for strategy in STRATEGIES:
            assert isinstance(strategy.build(deps), Retriever), strategy.key

    @pytest.mark.parametrize("key", list(WIRING))
    def test_each_row_reaches_only_what_it_names(self, key: str) -> None:
        strategy = {row.key: row for row in STRATEGIES}[key]
        services = fake_services([stored_chunk(0), stored_chunk(1)])
        retriever = strategy.build(services.deps)

        with pinned_eval_settings():
            chunks = retriever.retrieve(QUERY, k=2, verbose=0)

        expected = WIRING[key]
        assert [chunk.chunk_id for chunk in chunks] == [f"{DOC_ID}::0", f"{DOC_ID}::1"]
        assert [vector for vector, _ in services.store.searches] == (
            [] if expected.dense is None else [expected.dense]
        )
        assert bool(services.bm25.searches) is expected.sparse
        # The cross-encoder judges the real question, over HyDE too.
        assert services.rerank.calls == (
            [] if expected.reranked is None else [(QUERY, expected.reranked)]
        )
        assert len(services.llm.calls) == expected.llm_calls
        assert strategy.llm_per_query is bool(expected.llm_calls)


# ── measure_strategies ───────────────────────────────────────────────────

ENTRIES = [
    _entry("q1", ["doc-a::0"]),
    _entry("q2", ["doc-b::0", "doc-b::1"]),
]
FOUND = {"q1": ["doc-a::0"], "q2": ["doc-b::0", "doc-b::1"]}
HALF_OF_Q2 = {"q1": ["doc-a::0"], "q2": ["doc-b::0", "doc-x::0"]}  # never finds doc-b::1


class AnswerKeyStore:
    """Answers the answer-key check from scripted chunk counts, on the timeline.

    ANALYZE goes on the timeline too, so a test sees when the loop runs it.
    """

    def __init__(self, n_chunks: dict[str, int], saw: Callable[[str], None]) -> None:
        self._n_chunks = n_chunks
        self._saw = saw

    def analyze(self) -> None:
        self._saw("analyze")

    def document_n_chunks(self, doc_id: str) -> int | None:
        self._saw(f"answer key {doc_id}")
        return self._n_chunks.get(doc_id)


class TimedRetriever(ScriptedRetriever):
    """A scripted retriever that takes a set time per question on the fake clock."""

    def __init__(
        self, ranked_by_query: dict[str, list[str]], *, key: str, seconds: float, harness: "Harness"
    ) -> None:
        super().__init__(ranked_by_query)
        self._key = key
        self._seconds = seconds
        self._harness = harness

    def retrieve(
        self,
        query: str,
        k: int,
        verbose: int | None = None,
        *,
        query_vector: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        self._harness.saw(f"{self._key} {query}")
        self._harness.clock.now += self._seconds
        return super().retrieve(query, k, verbose, query_vector=query_vector)


class Harness:
    """A scripted run: three rows, a recording ingest and one shared timeline.

    Each timeline entry pairs what happened with the ``CONTEXTUALIZE``
    setting in force at that moment; ``top_k`` collects ``TOP_K`` at the
    same moments.
    """

    INGEST_SECONDS = {"noncontextual": 3.5, "contextual": 12.25}
    CHUNKS = {"noncontextual": 7, "contextual": 9}

    def __init__(self, n_chunks: dict[str, int] | None = None) -> None:
        self.clock = FakeClock()
        self.timeline: list[tuple[str, bool]] = []
        self.top_k: set[int] = set()
        self.built: list[str] = []
        store = AnswerKeyStore(n_chunks or {"doc-a": 1, "doc-b": 2}, self.saw)
        self.deps = RetrieverDeps(
            stores=EphemeralStores(store=store, bm25=None, pg_conninfo="", es_url=""),  # type: ignore[arg-type]
            embeddings=None,  # type: ignore[arg-type]
            rerank=None,  # type: ignore[arg-type]
        )
        self.strategies = (
            self.row("both", "on both", FOUND, seconds=0.25, six=True),
            self.row("late", "with blurbs only", HALF_OF_Q2, seconds=1.5, indexes=("contextual",)),
            self.row(
                "early", "without blurbs only", FOUND, seconds=0.333, indexes=("noncontextual",)
            ),
        )

    def saw(self, what: str) -> None:
        settings = get_settings()
        self.timeline.append((what, settings.CONTEXTUALIZE))
        self.top_k.add(settings.TOP_K)

    def row(
        self, key: str, label: str, ranked: dict[str, list[str]], *, seconds: float, **flags: Any
    ) -> Strategy:
        def build(deps: RetrieverDeps) -> Retriever:
            assert deps is self.deps
            self.built.append(key)
            return TimedRetriever(ranked, key=key, seconds=seconds, harness=self)

        return Strategy(key, label, build, **flags)

    def ingest(self, index: EvalIndex, reingest: bool) -> int:
        self.saw(f"{'reingest' if reingest else 'ingest'} {index.key}")
        self.clock.now += self.INGEST_SECONDS[index.key]
        return self.CHUNKS[index.key]

    def run(self, **overrides: Any) -> StrategyRun:
        arguments: dict[str, Any] = {
            "deps": self.deps,
            "ingest_index": self.ingest,
            "strategies": self.strategies,
            "clock": self.clock,
            **overrides,
        }
        return measure_strategies(ENTRIES, **arguments)


@pytest.fixture
def harness(settings_env: Callable[..., None]) -> Harness:
    return Harness()


class TestMeasureStrategies:
    def test_indexes_run_in_order_and_each_row_only_on_its_indexes(self, harness: Harness) -> None:
        harness.run()

        assert harness.timeline == [
            ("ingest noncontextual", False),
            # Each index's tables are analyzed as soon as it is written,
            # before anything reads it.
            ("analyze", False),
            # The answer key is checked once, before anything is measured.
            ("answer key doc-a", False),
            ("answer key doc-b", False),
            ("both q1", False),
            ("both q2", False),
            ("early q1", False),
            ("early q2", False),
            # Only the second index reingests; its pin covers its measurements.
            ("reingest contextual", True),
            ("analyze", True),
            ("both q1", True),
            ("both q2", True),
            ("late q1", True),
            ("late q2", True),
        ]
        # One retriever per strategy, built once and reused across indexes.
        assert harness.built == ["both", "late", "early"]

    def test_every_config_carries_its_label_index_six_flag_and_exact_seconds(
        self, harness: Harness
    ) -> None:
        run = harness.run()

        found = {str(k): 1.0 for k in K_VALUES}
        assert run.configs == {
            "both_noncontextual": {
                "label": "on both",
                "index": "noncontextual",
                "six": True,
                "seconds": 0.5,  # two questions at 0.25 s
                "recall": found,
                "pass": found,
            },
            "early_noncontextual": {
                "label": "without blurbs only",
                "index": "noncontextual",
                "six": False,
                "seconds": 0.67,  # 0.666 s, rounded like ingest_seconds
                "recall": found,
                "pass": found,
            },
            "both_contextual": {
                "label": "on both",
                "index": "contextual",
                "six": True,
                "seconds": 0.5,
                "recall": found,
                "pass": found,
            },
            "late_contextual": {
                "label": "with blurbs only",
                "index": "contextual",
                "six": False,
                "seconds": 3.0,
                # q1 is found, q2 half found: the scores are measure_retriever's.
                "recall": {str(k): 0.75 for k in K_VALUES},
                "pass": {str(k): 0.5 for k in K_VALUES},
            },
        }
        assert list(run.configs) == table_configs(harness.strategies)

    def test_the_run_keeps_ranks_ingest_times_and_the_loaded_retrievers(
        self, harness: Harness
    ) -> None:
        run = harness.run()

        assert run.ingest_seconds == {"noncontextual": 3.5, "contextual": 12.25}
        assert run.chunks == 9  # the last index's, the one still loaded
        assert run.indexes == INDEXES
        assert set(run.ranks) == set(run.configs)
        assert run.ranks["late_contextual"] == [
            {"doc-a::0": 1},
            {"doc-b::0": 1, "doc-b::1": None},
        ]
        # The retrievers that measured are handed back, for a caller that
        # measures further on the loaded index.
        assert list(run.retrievers) == ["both", "late", "early"]
        both = run.retrievers["both"]
        assert isinstance(both, TimedRetriever)
        assert both.calls == [("q1", max(K_VALUES)), ("q2", max(K_VALUES))] * 2

    def test_the_eval_pins_cover_ingest_and_measurement_then_lift(
        self, harness: Harness, settings_env: Callable[..., None]
    ) -> None:
        settings_env(TOP_K=7)

        harness.run()

        assert harness.top_k == {int(PINNED_EVAL_SETTINGS["TOP_K"])}
        assert get_settings().TOP_K == 7

    def test_one_index_can_run_alone(self, harness: Harness) -> None:
        run = harness.run(indexes=INDEXES[:1])

        # Nothing reingests, and the row that lists only the other index is skipped.
        assert [what for what, _ in harness.timeline if "ingest" in what] == [
            "ingest noncontextual"
        ]
        assert list(run.configs) == ["both_noncontextual", "early_noncontextual"]
        assert run.indexes == (NONCONTEXTUAL_INDEX,)
        assert run.ingest_seconds == {"noncontextual": 3.5}
        assert run.chunks == 7

    def test_a_failed_ingest_stops_the_run_before_anything_is_measured(
        self, harness: Harness
    ) -> None:
        def failing(index: EvalIndex, reingest: bool) -> int:
            raise RuntimeError(f"ingest of the {index.label} failed for 1 file(s)")

        with pytest.raises(RuntimeError, match="non-contextual index failed"):
            harness.run(ingest_index=failing)
        assert harness.timeline == []

    @pytest.mark.usefixtures("settings_env")
    def test_an_answer_key_the_index_lacks_fails_before_any_measurement(self) -> None:
        drifted = Harness(n_chunks={"doc-a": 1, "doc-b": 1})  # doc-b::1 doesn't exist

        with pytest.raises(ValueError, match="doc-b::1"):
            drifted.run()
        assert [what for what, _ in drifted.timeline] == [
            "ingest noncontextual",
            "analyze",
            "answer key doc-a",
            "answer key doc-b",
        ]

    @pytest.mark.parametrize(
        ("override", "missing"),
        [({"strategies": ()}, "strategy"), ({"indexes": ()}, "index")],
    )
    def test_nothing_to_run_raises(
        self, harness: Harness, override: dict[str, Any], missing: str
    ) -> None:
        with pytest.raises(ValueError, match=f"at least one {missing}"):
            harness.run(**override)
        assert harness.timeline == []

    def test_no_golden_entries_raises(self, harness: Harness) -> None:
        with pytest.raises(ValueError, match="at least one golden entry"):
            measure_strategies(
                [], deps=harness.deps, ingest_index=harness.ingest, strategies=harness.strategies
            )
        assert harness.timeline == []


# ── the rerank cap a run records ─────────────────────────────────────────


def _evaluate_logs(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == evaluate.logger.name]


@pytest.mark.usefixtures("settings_env")
class TestRerankCapWatch:
    @pytest.mark.parametrize(
        ("name", "pinned"), [("RERANK_MAX_DOC_TOKENS", 768), ("RERANK_MAX_QUERY_TOKENS", 256)]
    )
    def test_the_evals_pin_each_cap_at_its_shipped_default(self, name: str, pinned: int) -> None:
        assert PINNED_EVAL_SETTINGS[name] == str(pinned)
        assert Settings.model_fields[name].default == pinned

    def test_the_caps_are_the_pinned_ones_whatever_the_host_sets(
        self, settings_env: Callable[..., None]
    ) -> None:
        """As after a reranker OOM: the host's caps are lowered, the eval's are not."""
        settings_env(RERANK_MAX_DOC_TOKENS=256, RERANK_MAX_QUERY_TOKENS=64)

        watch = RerankCapWatch.start()

        assert (watch.max_doc_tokens, watch.max_query_tokens) == (768, 256)
        # The pins are lifted again.
        settings = get_settings()
        assert (settings.RERANK_MAX_DOC_TOKENS, settings.RERANK_MAX_QUERY_TOKENS) == (256, 64)

    def test_changed_pins_are_the_caps(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(PINNED_EVAL_SETTINGS, "RERANK_MAX_DOC_TOKENS", "512")
        monkeypatch.setitem(PINNED_EVAL_SETTINGS, "RERANK_MAX_QUERY_TOKENS", "128")

        watch = RerankCapWatch.start()

        assert (watch.max_doc_tokens, watch.max_query_tokens) == (512, 128)

    @pytest.mark.parametrize(
        ("at_start", "at_end", "recorded"),
        [
            ("tokens", "tokens", "tokens"),
            ("chars", "chars", "chars"),
            # The reranker's tokenizer loaded partway through the run.
            ("chars", "tokens", "mixed"),
            # A loaded tokenizer is kept, so this can't happen; still, two
            # readings that disagree vouch for neither unit.
            ("tokens", "chars", "mixed"),
        ],
    )
    def test_two_readings_that_agree_are_recorded_and_two_that_dont_are_mixed(
        self, monkeypatch: pytest.MonkeyPatch, at_start: str, at_end: str, recorded: str
    ) -> None:
        readings = iter([at_start, at_end])
        monkeypatch.setattr(evaluate, "rerank_cap_unit", lambda: next(readings))

        watch = RerankCapWatch.start()  # the first reading, and only that one

        assert watch.counted_in_at_start == at_start
        assert watch.finish() == {
            "rerank_max_doc_tokens": 768,
            "rerank_max_query_tokens": 256,
            "rerank_cap_counted_in": recorded,
        }

    def test_a_start_on_characters_warns_that_the_rerank_rows_count_characters(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """No test loads the reranker's tokenizer, so here the caps count characters."""
        with caplog.at_level(logging.WARNING, logger=evaluate.logger.name):
            watch = RerankCapWatch.start()

        assert watch.counted_in_at_start == "chars"
        [warning] = _evaluate_logs(caplog)
        assert warning.levelno == logging.WARNING
        assert warning.getMessage().startswith(
            "the reranker's tokenizer is not loaded, so the rerank rows are being measured "
            "with a 768-character document cap and a 256-character question cap instead of "
            "token ones."
        )

    @pytest.mark.usefixtures("word_tokenizer")
    def test_a_run_on_tokens_says_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.DEBUG, logger=evaluate.logger.name):
            watch = RerankCapWatch.start()
            fields = watch.finish()

        assert fields == {
            "rerank_max_doc_tokens": 768,
            "rerank_max_query_tokens": 256,
            "rerank_cap_counted_in": "tokens",
        }
        assert _evaluate_logs(caplog) == []


# ── run_matrix, over fakes ───────────────────────────────────────────────

# (file, its text, the golden fact in it, the question the fact answers)
CORPUS = (
    (
        "reactor.md",
        "The reactor is cooled by liquid sodium.",
        "liquid sodium",
        "What cools the reactor?",
    ),
    (
        "kelp.md",
        "The kelp corridor is nine kilometres long.",
        "nine kilometres",
        "How long is the kelp corridor?",
    ),
)


@dataclass
class MatrixRun:
    """One ``run_matrix`` call over fakes, and what it touched.

    ``cap_readings`` holds the rerank calls made before each scripted
    reading of the cap's unit (``ScriptedCapUnit.reranks_before``).
    """

    document: dict[str, Any]
    services: FakeServices
    ingests: list[dict[str, Any]]
    cap_readings: list[int]


def run_fake_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    failed: int = 0,
    cap_units: Sequence[str] = (),
) -> MatrixRun:
    """Run the real matrix over a two-file corpus with every service faked.

    Each file is one chunk, and every search returns both chunks, so every
    strategy finds every golden chunk: what the tests read is the shape of
    the run, not its scores. ``cap_units`` scripts what the rerank cap
    counts in at each reading; without it the real reading runs, on
    whatever tokenizer the test set up.
    """
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    chunks: list[RetrievedChunk] = []
    golden: list[dict[str, Any]] = []
    for name, text, fact, question in CORPUS:
        (corpus / name).write_text(text, encoding="utf-8")
        doc_id = derive_doc_id(name, content_hash(text.encode()))
        chunks.append(
            RetrievedChunk(
                chunk_id=f"{doc_id}::0",
                doc_id=doc_id,
                original_index=0,
                content=text,
                context=f"From {name}.",
                metadata={"source": name, "file_name": name, "page": None},
                score=0.9,
            )
        )
        golden.append(
            {"query": question, "relevant": [{"rel_source": name, "chunk_index": 0, "fact": fact}]}
        )
    golden_path = tmp_path / "golden.jsonl"
    golden_path.write_text("".join(json.dumps(entry) + "\n" for entry in golden), encoding="utf-8")

    services = fake_services(chunks)
    cap_unit = ScriptedCapUnit(services.rerank, cap_units)
    if cap_units:
        monkeypatch.setattr(evaluate, "rerank_cap_unit", cap_unit)
    ingests: list[dict[str, Any]] = []

    def fake_ingest(docs_path: str, **kwargs: Any) -> IngestSummary:
        settings = get_settings()
        services.store.events.append("ingest")
        ingests.append(
            {
                "docs_path": docs_path,
                "contextualize": settings.CONTEXTUALIZE,
                "chunker": settings.CHUNKING_STRATEGY,
                **kwargs,
            }
        )
        return IngestSummary(
            discovered=len(chunks),
            ingested=len(chunks) - failed,
            failed=failed,
            chunks=len(chunks),
        )

    @contextmanager
    def fake_ephemeral_stores() -> Iterator[EphemeralStores]:
        yield services.stores

    models = {"embedding": services.embeddings, "default": services.llm, "rerank": services.rerank}
    monkeypatch.setattr(evaluate, "ephemeral_stores", fake_ephemeral_stores)
    monkeypatch.setattr(evaluate, "get_model", models.__getitem__)

    document = run_matrix(
        corpus_root=corpus,
        golden_path=golden_path,
        results_dir=tmp_path / "results",
        ingest=fake_ingest,
        verbose=0,
    )
    return MatrixRun(
        document=document,
        services=services,
        ingests=ingests,
        cap_readings=cap_unit.reranks_before,
    )


@pytest.mark.usefixtures("settings_env")
class TestRunMatrix:
    def test_the_document_describes_every_config_the_table_yields(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        document = run_fake_matrix(tmp_path, monkeypatch).document

        assert document["indexes"] == [
            {"key": "noncontextual", "label": "non-contextual index"},
            {"key": "contextual", "label": "contextual index"},
        ]
        assert list(document["configs"]) == table_configs()
        assert set(KEYS_BEFORE_THE_TABLE) <= set(document["configs"])
        rows = {
            config_key(strategy, index): (strategy, index)
            for index in INDEXES
            for strategy in STRATEGIES
            if index.key in strategy.indexes
        }
        for key, config in document["configs"].items():
            strategy, index = rows[key]
            assert (config["label"], config["index"], config["six"]) == (
                strategy.label,
                index.key,
                strategy.six,
            ), key
            assert isinstance(config["seconds"], float) and config["seconds"] >= 0, key
            # The real retrievers ran over the stores and found both chunks.
            assert config["recall"] == config["pass"] == {str(k): 1.0 for k in K_VALUES}, key
        content_only = document["configs"]["hybrid_rerank_content_only_contextual"]
        assert content_only["label"] == "hybrid + rerank, content only"
        assert content_only["six"] is False
        assert document["chunks_ingested"] == len(CORPUS)
        assert document["n_queries"] == len(CORPUS)
        assert set(document["ingest_seconds"]) == {"noncontextual", "contextual"}
        assert [set(query["golden_ranks"]) for query in document["per_query"]] == [
            set(document["configs"])
        ] * len(CORPUS)

    def test_both_indexes_are_ingested_then_one_reingest_per_further_chunker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = run_fake_matrix(tmp_path, monkeypatch)

        others = sorted(name for name in CHUNKER_REGISTRY if name != "recursive_character")
        assert [
            (
                ingest["contextualize"],
                ingest["chunker"],
                ingest["reingest"],
                ingest["llm"] is run.services.llm,
            )
            for ingest in run.ingests
        ] == [
            (False, "recursive_character", False, False),  # no blurbs, so no LLM
            (True, "recursive_character", True, True),
            *((True, chunker, True, True) for chunker in others),
        ]
        for ingest in run.ingests:
            assert ingest["docs_path"] == str(tmp_path / "corpus")
            assert ingest["store"] is run.services.store
            assert ingest["bm25"] is run.services.bm25
            assert ingest["embeddings"] is run.services.embeddings

    def test_every_ingest_is_analyzed_before_anything_reads_its_index(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = run_fake_matrix(tmp_path, monkeypatch)

        # The matrix's two indexes, then the sweep's reingest per further
        # chunker: each analyzed as soon as it is written, and only then read
        # (searched, hydrated, or checked against the answer key).
        assert steps(run.services.store.events) == ["ingest", "analyze", "read"] * (
            len(INDEXES) + len(CHUNKER_REGISTRY) - 1
        )

    def test_the_sweep_measures_the_tables_sweep_rows_for_every_chunker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        document = run_fake_matrix(tmp_path, monkeypatch).document

        assert document["sweep_retrieval_configs"] == [row.key for row in SWEEP_STRATEGIES]
        sweep = document["chunker_sweep"]
        assert list(sweep) == [
            "recursive_character",
            *sorted(name for name in CHUNKER_REGISTRY if name != "recursive_character"),
        ]
        # recursive_character reuses the contextual index the matrix left loaded.
        assert (
            sweep["recursive_character"]["ingest_seconds"]
            == document["ingest_seconds"]["contextual"]
        )
        for chunker, data in sweep.items():
            assert data["chunks"] == len(CORPUS), chunker
            assert data["unresolved_facts"] == [], chunker
            assert list(data["configs"]) == document["sweep_retrieval_configs"], chunker
            assert list(data["golden_ranks"]) == document["sweep_retrieval_configs"], chunker
            for row in SWEEP_STRATEGIES:
                entry = data["configs"][row.key]
                # The matrix configs' fields, so a reader treats both alike.
                assert (entry["label"], entry["index"], entry["six"]) == (
                    row.label,
                    "contextual",
                    row.six,
                ), (chunker, row.key)
                assert isinstance(entry["seconds"], float) and entry["seconds"] >= 0
                assert entry["recall"] == {str(k): 1.0 for k in K_VALUES}

    def test_the_document_records_the_pinned_caps_and_what_they_counted_in(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        document = run_fake_matrix(tmp_path, monkeypatch).document

        # No test loads the reranker's tokenizer, so the caps counted characters.
        assert (
            document["rerank_max_doc_tokens"],
            document["rerank_max_query_tokens"],
            document["rerank_cap_counted_in"],
        ) == (768, 256, "chars")
        assert document["pinned_settings"]["RERANK_MAX_DOC_TOKENS"] == "768"
        assert document["pinned_settings"]["RERANK_MAX_QUERY_TOKENS"] == "256"

    @pytest.mark.usefixtures("word_tokenizer")
    def test_every_rerank_row_judges_whole_documents_and_questions_whatever_the_host_caps(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings_env: Callable[..., None]
    ) -> None:
        """Host caps lowered after an OOM: each document to three words, each question to two."""
        settings_env(RERANK_MAX_DOC_TOKENS=3, RERANK_MAX_QUERY_TOKENS=2)  # words, here

        run = run_fake_matrix(tmp_path, monkeypatch)

        judged = {text for _, documents in run.services.rerank.calls for text in documents}
        # Each chunk whole: alone (the content-only rows), and with its blurb.
        assert judged == {text for _, text, _, _ in CORPUS} | {
            f"{text}\n\nContext: From {name}." for name, text, _, _ in CORPUS
        }
        asked = {query for query, _ in run.services.rerank.calls}
        assert asked == {question for _, _, _, question in CORPUS}
        assert (
            run.document["rerank_max_doc_tokens"],
            run.document["rerank_max_query_tokens"],
            run.document["rerank_cap_counted_in"],
        ) == (768, 256, "tokens")

    def test_a_cap_unit_that_changes_mid_run_is_recorded_as_mixed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The reranker's tokenizer loaded partway through, so some rows counted characters."""
        run = run_fake_matrix(tmp_path, monkeypatch, cap_units=("chars", "tokens"))

        assert run.document["rerank_cap_counted_in"] == "mixed"
        # One reading before the first rerank row, one after the last (the sweep's).
        reranks = len(run.services.rerank.calls)
        assert reranks > 0
        assert run.cap_readings == [0, reranks]

    def test_only_the_matrix_hyde_rows_ask_the_llm(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = run_fake_matrix(tmp_path, monkeypatch)

        # One generation per question, per index a HyDE row is measured on;
        # the sweep adds none.
        generations = sum(
            len(strategy.indexes) * len(CORPUS) for strategy in STRATEGIES if strategy.llm_per_query
        )
        assert len(run.services.llm.calls) == generations > 0

    def test_the_document_is_written_as_it_is_returned(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        document = run_fake_matrix(tmp_path, monkeypatch).document

        path = Path(document["results_path"])
        assert path.parent == tmp_path / "results"
        assert path.name.endswith("-matrix.json")
        written = json.loads(path.read_text(encoding="utf-8"))
        assert written == {key: value for key, value in document.items() if key != "results_path"}

    def test_a_failed_file_fails_the_run_naming_its_index(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(
            RuntimeError,
            match=r"non-contextual index \(recursive_character chunks\) failed for 1 file",
        ):
            run_fake_matrix(tmp_path, monkeypatch, failed=1)
