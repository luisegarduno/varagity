"""Unit tests for the reranked retriever (spec_v2 §5.2) and apply_rerank.

The rerank length caps, each document's and the question's, are tested over
``word_tokenizer`` (``conftest.py``): one token per whitespace-separated
word, so each case's token count can be read off its strings. Without that
fixture no tokenizer loads, and the caps count characters.
"""

import logging
from collections.abc import Callable

import pytest
from tokenizers import Tokenizer

from varagity.config import Settings
from varagity.models.rerank import RerankResult
from varagity.retrieval import RETRIEVER_REGISTRY, get_retriever
from varagity.retrieval import reranked as reranked_module
from varagity.retrieval.reranked import RerankedRetriever, apply_rerank, rerank_document
from varagity.stores.records import RetrievalTrace, RetrievedChunk

# A question pasted under a traceback: nine words, the question itself last.
PASTED_QUESTION = "Traceback (most recent call last): why does this fail?"


def _chunk(
    i: int,
    score: float,
    *,
    trace: RetrievalTrace | None = None,
    context: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"doc0000000000aaa::{i}",
        doc_id="doc0000000000aaa",
        original_index=i,
        content=f"chunk content {i}",
        context=context,
        metadata={"source": "/abs/corpus/a.md", "file_name": "a.md", "page": None},
        score=score,
        trace=trace,
    )


def _traced_chunk(
    i: int, score: float, fused_rank: int, *, context: str | None = None
) -> RetrievedChunk:
    return _chunk(
        i,
        score,
        context=context,
        trace=RetrievalTrace(
            semantic_rank=fused_rank,
            semantic_score=score,
            fused_score=score,
            fused_rank=fused_rank,
            final_rank=fused_rank,
        ),
    )


class FakeBase:
    """Records retrieve/encode calls; returns planted candidates."""

    def __init__(self, candidates: list[RetrievedChunk]) -> None:
        self.candidates = candidates
        self.retrieve_calls: list[dict[str, object]] = []
        self.encoded: list[str] = []

    def encode_query(self, query: str, verbose: int | None = None) -> list[float]:
        self.encoded.append(query)
        return [0.25, -0.25]

    def retrieve(
        self,
        query: str,
        k: int,
        verbose: int | None = None,
        *,
        query_vector: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        self.retrieve_calls.append({"query": query, "k": k, "query_vector": query_vector})
        return self.candidates[:k]


class FakeRerank:
    """Records rerank calls; returns planted judgments."""

    def __init__(self, results: list[RerankResult]) -> None:
        self.results = results
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
        verbose: int | None = None,
    ) -> list[RerankResult]:
        self.calls.append((query, documents))
        return self.results


@pytest.fixture
def rerank_settings(settings_env: Callable[..., None]) -> Callable[..., None]:
    """Pin the rerank knobs (enabled, small pool) for retriever tests."""

    def _pin(**overrides: object) -> None:
        values: dict[str, object] = {
            "RERANK_ENABLED": "true",
            "RERANK_BASE_METHOD": "hybrid",
            "RERANK_CANDIDATES": 5,
            "RERANK_TOP_N": 3,
            "TOP_K": 10,
        }
        values.update(overrides)
        settings_env(**values)

    return _pin


class TestRegistry:
    def test_reranked_is_registered(self) -> None:
        assert "reranked" in RETRIEVER_REGISTRY
        assert isinstance(get_retriever("reranked"), RerankedRetriever)


class TestRerankDocument:
    """The cookbook format, then the cap.

    The cap cases share one chunk: ``chunk content 0`` (3 words, 15
    characters) with the blurb ``From the Aurora power section.`` (5
    words). The label between them adds one word (``Context:``), so the
    whole document is 9 words and 56 characters.
    """

    def test_appends_the_blurb_in_the_cookbook_format(self) -> None:
        """Content first, then the blurb behind a ``Context:`` label."""
        chunk = _chunk(0, 0.5, context="From the Aurora power section.")
        assert rerank_document(chunk, max_tokens=768) == (
            "chunk content 0\n\nContext: From the Aurora power section."
        )

    @pytest.mark.parametrize("context", [None, "", " \n"])
    def test_blurbless_chunk_is_its_content(self, context: str | None) -> None:
        """CONTEXTUALIZE off (None), or an empty or blank blurb: nothing to append."""
        chunk = _chunk(0, 0.5, context=context)
        assert rerank_document(chunk, max_tokens=768) == "chunk content 0"

    def test_include_context_off_is_the_bare_content(self) -> None:
        chunk = _chunk(0, 0.5, context="From the Aurora power section.")
        assert rerank_document(chunk, include_context=False, max_tokens=768) == "chunk content 0"

    def test_document_at_the_cap_is_unchanged(self, word_tokenizer: Tokenizer) -> None:
        """Nine words against a cap of nine: nothing is cut."""
        chunk = _chunk(0, 0.5, context="From the Aurora power section.")
        assert rerank_document(chunk, max_tokens=9) == (
            "chunk content 0\n\nContext: From the Aurora power section."
        )

    @pytest.mark.parametrize(
        ("max_tokens", "expected"),
        [
            (8, "chunk content 0\n\nContext: From the Aurora power"),
            (6, "chunk content 0\n\nContext: From the"),
            (5, "chunk content 0\n\nContext: From"),
        ],
    )
    def test_cap_trims_the_blurb_first(
        self, word_tokenizer: Tokenizer, max_tokens: int, expected: str
    ) -> None:
        """The cut comes off the end of the blurb; the chunk stays whole."""
        chunk = _chunk(0, 0.5, context="From the Aurora power section.")
        assert rerank_document(chunk, max_tokens=max_tokens) == expected

    @pytest.mark.parametrize("max_tokens", [4, 3])
    def test_label_is_dropped_when_no_blurb_fits(
        self, word_tokenizer: Tokenizer, max_tokens: int
    ) -> None:
        """Room for the label alone (4), or for the chunk alone (3): no ``Context:``."""
        chunk = _chunk(0, 0.5, context="From the Aurora power section.")
        assert rerank_document(chunk, max_tokens=max_tokens) == "chunk content 0"

    @pytest.mark.parametrize(
        ("max_tokens", "expected"), [(2, "chunk content"), (1, "chunk"), (0, "")]
    )
    def test_chunk_is_cut_last(
        self, word_tokenizer: Tokenizer, max_tokens: int, expected: str
    ) -> None:
        """Only a chunk that is over the cap by itself loses text, and then no blurb follows."""
        chunk = _chunk(0, 0.5, context="From the Aurora power section.")
        assert rerank_document(chunk, max_tokens=max_tokens) == expected

    def test_cap_cuts_the_bare_content_too(self, word_tokenizer: Tokenizer) -> None:
        """``include_context=False`` documents are held to the same cap."""
        chunk = _chunk(0, 0.5, context="From the Aurora power section.")
        assert rerank_document(chunk, include_context=False, max_tokens=2) == "chunk content"

    @pytest.mark.parametrize(
        ("max_tokens", "expected"),
        [
            (56, "chunk content 0\n\nContext: From the Aurora power section."),
            (30, "chunk content 0\n\nContext: From"),  # the blurb is trimmed first
            (26, "chunk content 0"),  # room for the label only
            (20, "chunk content 0"),  # the cut falls inside the label
            (10, "chunk cont"),  # the chunk is cut last
        ],
    )
    def test_without_a_tokenizer_the_cap_counts_characters(
        self, max_tokens: int, expected: str
    ) -> None:
        """The fallback keeps the same order of cuts, measured in characters."""
        chunk = _chunk(0, 0.5, context="From the Aurora power section.")
        assert rerank_document(chunk, max_tokens=max_tokens) == expected

    def test_negative_cap_raises(self) -> None:
        with pytest.raises(ValueError, match="max_tokens"):
            rerank_document(_chunk(0, 0.5), max_tokens=-1)


class TestApplyRerank:
    def test_reorders_and_records_deltas(self) -> None:
        """Item at pre-rerank rank 5 promoted to rank 1 ⇒ delta +4."""
        candidates = [_traced_chunk(i, 1.0 - i / 10, fused_rank=i + 1) for i in range(5)]
        scored = [  # cross-encoder loves the last candidate, hates the first
            RerankResult(index=4, relevance_score=0.99),
            RerankResult(index=0, relevance_score=0.20),
            RerankResult(index=1, relevance_score=0.15),
            RerankResult(index=2, relevance_score=0.10),
            RerankResult(index=3, relevance_score=0.05),
        ]
        reranked = apply_rerank(candidates, scored)

        assert [chunk.original_index for chunk in reranked] == [4, 0, 1, 2, 3]
        winner = reranked[0]
        assert winner.trace is not None
        assert winner.trace.rerank_delta == +4  # 5 → 1
        assert winner.trace.rerank_score == 0.99
        assert winner.trace.final_rank == 1
        assert winner.score == 0.99  # final score = cross-encoder relevance
        demoted = reranked[1]
        assert demoted.trace is not None
        assert demoted.trace.rerank_delta == -1  # 1 → 2
        assert demoted.trace.final_rank == 2

    def test_base_trace_fields_survive(self) -> None:
        """Fusion ranks/scores stay intact; only the rerank fields change."""
        candidates = [_traced_chunk(0, 0.8, fused_rank=1), _traced_chunk(1, 0.6, fused_rank=2)]
        scored = [
            RerankResult(index=1, relevance_score=0.9),
            RerankResult(index=0, relevance_score=0.4),
        ]
        reranked = apply_rerank(candidates, scored)
        assert reranked[0].trace is not None
        assert reranked[0].trace.fused_rank == 2  # pre-rerank rank preserved
        assert reranked[0].trace.fused_score == 0.6
        assert reranked[0].trace.semantic_rank == 2

    def test_unsorted_server_results_are_sorted_by_relevance(self) -> None:
        candidates = [_traced_chunk(i, 0.5, fused_rank=i + 1) for i in range(3)]
        scored = [  # deliberately not sorted
            RerankResult(index=0, relevance_score=0.1),
            RerankResult(index=2, relevance_score=0.9),
            RerankResult(index=1, relevance_score=0.5),
        ]
        assert [c.original_index for c in apply_rerank(candidates, scored)] == [2, 1, 0]

    def test_traceless_candidate_gets_a_trace_built(self) -> None:
        """An injected fake without a base trace still yields rerank provenance."""
        candidates = [_chunk(0, 0.7), _chunk(1, 0.3)]
        scored = [
            RerankResult(index=1, relevance_score=0.8),
            RerankResult(index=0, relevance_score=0.2),
        ]
        reranked = apply_rerank(candidates, scored)
        assert reranked[0].trace is not None
        assert reranked[0].trace.fused_score == 0.3  # built from the pre-rerank score
        assert reranked[0].trace.rerank_delta == +1


class TestRerankedRetriever:
    def test_over_fetches_pool_reranks_content_and_cuts_top_n(
        self, rerank_settings: Callable[..., None]
    ) -> None:
        rerank_settings()
        base = FakeBase([_traced_chunk(i, 1.0 - i / 10, fused_rank=i + 1) for i in range(5)])
        client = FakeRerank([RerankResult(index=i, relevance_score=float(5 - i)) for i in range(5)])
        retriever = RerankedRetriever(base=base, rerank=client)

        result = retriever.retrieve("q", k=3, verbose=0)

        # The base was asked for the widened pool, not the caller's k.
        assert base.retrieve_calls == [{"query": "q", "k": 5, "query_vector": None}]
        # Blurbless candidates: the cross-encoder saw each chunk's content.
        assert client.calls == [("q", [f"chunk content {i}" for i in range(5)])]
        # RERANK_TOP_N=3 cut applied after reranking.
        assert len(result) == 3
        assert all(chunk.trace is not None and chunk.trace.rerank_score for chunk in result)

    def test_cross_encodes_content_with_its_blurb(
        self, rerank_settings: Callable[..., None]
    ) -> None:
        """Contextual candidates reach the cross-encoder with their blurbs."""
        rerank_settings()
        base = FakeBase(
            [_traced_chunk(i, 0.5, fused_rank=i + 1, context=f"blurb {i}") for i in range(2)]
        )
        client = FakeRerank([RerankResult(index=i, relevance_score=1.0) for i in range(2)])
        RerankedRetriever(base=base, rerank=client).retrieve("q", k=2, verbose=0)
        assert client.calls == [
            ("q", [f"chunk content {i}\n\nContext: blurb {i}" for i in range(2)])
        ]

    def test_include_context_off_cross_encodes_bare_content(
        self, rerank_settings: Callable[..., None]
    ) -> None:
        """The eval's plain-content baseline drops the blurbs."""
        rerank_settings()
        base = FakeBase(
            [_traced_chunk(i, 0.5, fused_rank=i + 1, context=f"blurb {i}") for i in range(2)]
        )
        client = FakeRerank([RerankResult(index=i, relevance_score=1.0) for i in range(2)])
        RerankedRetriever(base=base, rerank=client, include_context=False).retrieve(
            "q", k=2, verbose=0
        )
        assert client.calls == [("q", [f"chunk content {i}" for i in range(2)])]

    def test_documents_are_capped_at_the_setting(
        self, rerank_settings: Callable[..., None], word_tokenizer: Tokenizer
    ) -> None:
        """RERANK_MAX_DOC_TOKENS reaches every document: five words keep one of the blurb's."""
        rerank_settings(RERANK_MAX_DOC_TOKENS=5)
        base = FakeBase(
            [
                _traced_chunk(i, 0.5, fused_rank=i + 1, context=f"blurb {i} of the corpus")
                for i in range(2)
            ]
        )
        client = FakeRerank([RerankResult(index=i, relevance_score=1.0) for i in range(2)])
        RerankedRetriever(base=base, rerank=client).retrieve("q", k=2, verbose=0)
        assert client.calls == [("q", [f"chunk content {i}\n\nContext: blurb" for i in range(2)])]

    def test_a_long_query_is_cut_for_the_cross_encoder_alone(
        self,
        rerank_settings: Callable[..., None],
        word_tokenizer: Tokenizer,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The head is kept: the cross-encoder loses the question's end, retrieval doesn't."""
        rerank_settings(RERANK_MAX_QUERY_TOKENS=3)
        base = FakeBase([_traced_chunk(i, 0.5, fused_rank=i + 1) for i in range(2)])
        client = FakeRerank([RerankResult(index=i, relevance_score=1.0) for i in range(2)])
        retriever = RerankedRetriever(base=base, rerank=client)

        # As the query flow runs it: the embed stage, then retrieval.
        with caplog.at_level(logging.DEBUG, logger=reranked_module.logger.name):
            vector = retriever.encode_query(PASTED_QUESTION, verbose=0)
            retriever.retrieve(PASTED_QUESTION, k=2, verbose=0, query_vector=vector)

        # The base retriever encoded (HyDE writes its passage there) and
        # searched with the whole query.
        assert base.encoded == [PASTED_QUESTION]
        assert base.retrieve_calls == [
            {"query": PASTED_QUESTION, "k": 5, "query_vector": [0.25, -0.25]}
        ]
        # The cross-encoder judged the first three words; the documents are untouched.
        head = "Traceback (most recent"
        assert client.calls == [(head, ["chunk content 0", "chunk content 1"])]
        [record] = [r for r in caplog.records if r.name == reranked_module.logger.name]
        assert record.levelno == logging.INFO
        assert record.getMessage() == (
            "the question is over RERANK_MAX_QUERY_TOKENS (3), so the cross-encoder judges "
            f"its first {len(head)} of {len(PASTED_QUESTION)} characters; retrieval used all of it"
        )

    def test_a_query_within_the_cap_reaches_the_cross_encoder_unchanged(
        self,
        rerank_settings: Callable[..., None],
        word_tokenizer: Tokenizer,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Three words against a cap of three: nothing is cut, and nothing is logged."""
        rerank_settings(RERANK_MAX_QUERY_TOKENS=3)
        base = FakeBase([_traced_chunk(0, 0.5, fused_rank=1)])
        client = FakeRerank([RerankResult(index=0, relevance_score=1.0)])

        with caplog.at_level(logging.DEBUG, logger=reranked_module.logger.name):
            RerankedRetriever(base=base, rerank=client).retrieve(
                "what powers Aurora?", k=1, verbose=0
            )

        assert client.calls == [("what powers Aurora?", ["chunk content 0"])]
        assert [r for r in caplog.records if r.name == reranked_module.logger.name] == []

    @pytest.mark.parametrize(
        ("max_query_tokens", "expected"),
        [
            (1, "Traceback"),
            (5, "Traceback (most recent call last):"),
            (8, "Traceback (most recent call last): why does this"),
            (9, PASTED_QUESTION),
        ],
    )
    def test_the_query_is_capped_at_the_setting(
        self,
        rerank_settings: Callable[..., None],
        word_tokenizer: Tokenizer,
        max_query_tokens: int,
        expected: str,
    ) -> None:
        """RERANK_MAX_QUERY_TOKENS is the number of words the cross-encoder reads here."""
        rerank_settings(RERANK_MAX_QUERY_TOKENS=max_query_tokens)
        base = FakeBase([_traced_chunk(0, 0.5, fused_rank=1)])
        client = FakeRerank([RerankResult(index=0, relevance_score=1.0)])
        RerankedRetriever(base=base, rerank=client).retrieve(PASTED_QUESTION, k=1, verbose=0)
        assert [query for query, _ in client.calls] == [expected]

    def test_the_shipped_caps_hold_every_pair_to_the_1028_tokens_infinity_proves(
        self, rerank_settings: Callable[..., None], word_tokenizer: Tokenizer
    ) -> None:
        """A 1,600-token paste above the question, and a candidate over the document cap."""
        rerank_settings(
            **{
                name: Settings.model_fields[name].default
                for name in ("RERANK_MAX_DOC_TOKENS", "RERANK_MAX_QUERY_TOKENS")
            }
        )
        paste = " ".join(["frame"] * 1_600) + " why does this fail?"
        chunk = _traced_chunk(0, 0.5, fused_rank=1, context=" ".join(["blurb"] * 500))
        base = FakeBase([chunk.model_copy(update={"content": " ".join(["word"] * 1_000)})])
        client = FakeRerank([RerankResult(index=0, relevance_score=1.0)])

        RerankedRetriever(base=base, rerank=client).retrieve(paste, k=1, verbose=0)

        assert base.retrieve_calls[0]["query"] == paste
        [(query, [document])] = client.calls
        assert (len(query.split()), len(document.split())) == (256, 768)
        assert len(query.split()) + len(document.split()) + 4 == 1_028  # + the pair's specials

    def test_without_a_tokenizer_the_query_cap_counts_characters(
        self, rerank_settings: Callable[..., None]
    ) -> None:
        """No tokenizer loads (the conftest guard): the question keeps that many characters."""
        rerank_settings(RERANK_MAX_QUERY_TOKENS=11)
        base = FakeBase([_traced_chunk(0, 0.5, fused_rank=1)])
        client = FakeRerank([RerankResult(index=0, relevance_score=1.0)])
        RerankedRetriever(base=base, rerank=client).retrieve("what powers Aurora?", k=1, verbose=0)
        assert base.retrieve_calls[0]["query"] == "what powers Aurora?"
        assert [query for query, _ in client.calls] == ["what powers"]

    def test_pool_widens_to_k_when_k_exceeds_candidates(
        self, rerank_settings: Callable[..., None]
    ) -> None:
        rerank_settings(RERANK_CANDIDATES=2, RERANK_TOP_N=2)
        base = FakeBase([_traced_chunk(i, 0.5, fused_rank=i + 1) for i in range(8)])
        client = FakeRerank([RerankResult(index=0, relevance_score=1.0)])
        RerankedRetriever(base=base, rerank=client).retrieve("q", k=8, verbose=0)
        assert base.retrieve_calls[0]["k"] == 8  # max(RERANK_CANDIDATES, k)

    def test_never_returns_more_than_k(self, rerank_settings: Callable[..., None]) -> None:
        """The protocol's k bounds the cut even when RERANK_TOP_N exceeds it."""
        rerank_settings(RERANK_TOP_N=5, RERANK_CANDIDATES=5)
        base = FakeBase([_traced_chunk(i, 0.5, fused_rank=i + 1) for i in range(5)])
        client = FakeRerank([RerankResult(index=i, relevance_score=float(5 - i)) for i in range(5)])
        result = RerankedRetriever(base=base, rerank=client).retrieve("q", k=2, verbose=0)
        assert len(result) == 2

    def test_kill_switch_degrades_to_base_ranking_and_logs(
        self, rerank_settings: Callable[..., None], caplog: pytest.LogCaptureFixture
    ) -> None:
        rerank_settings(RERANK_ENABLED="false")
        base = FakeBase([_traced_chunk(i, 1.0 - i / 10, fused_rank=i + 1) for i in range(5)])
        client = FakeRerank([RerankResult(index=4, relevance_score=9.9)])
        retriever = RerankedRetriever(base=base, rerank=client)

        with caplog.at_level(logging.INFO):
            result = retriever.retrieve("q", k=3, verbose=0)

        assert client.calls == []  # the cross-encoder was never called
        assert [chunk.original_index for chunk in result] == [0, 1, 2]  # base order
        assert len(result) == 3  # the RERANK_TOP_N cut still applies
        assert all(chunk.trace is not None and chunk.trace.rerank_score is None for chunk in result)
        assert any("RERANK_ENABLED=false" in record.message for record in caplog.records)

    def test_encode_query_delegates_to_base(self, rerank_settings: Callable[..., None]) -> None:
        rerank_settings()
        base = FakeBase([])
        retriever = RerankedRetriever(base=base, rerank=FakeRerank([]))
        assert retriever.encode_query("what powers Aurora?", verbose=0) == [0.25, -0.25]
        assert base.encoded == ["what powers Aurora?"]

    def test_invalid_verbose_raises_before_retrieval(
        self, rerank_settings: Callable[..., None]
    ) -> None:
        rerank_settings()
        base = FakeBase([_traced_chunk(0, 0.5, fused_rank=1)])
        retriever = RerankedRetriever(base=base, rerank=FakeRerank([]))
        with pytest.raises(ValueError, match="verbose"):
            retriever.retrieve("q", k=1, verbose=7)
        assert base.retrieve_calls == []

    def test_base_resolves_from_settings_when_not_injected(
        self, rerank_settings: Callable[..., None]
    ) -> None:
        """RERANK_BASE_METHOD names the composed retriever (registry lookup)."""
        rerank_settings(RERANK_BASE_METHOD="semantic")
        from varagity.retrieval.semantic import SemanticRetriever

        retriever = RerankedRetriever()
        assert isinstance(retriever._base_retriever(), SemanticRetriever)
