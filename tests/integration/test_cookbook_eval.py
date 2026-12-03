"""Integration test for the cookbook retrieval eval against real stores.

:func:`varagity.eval.cookbook.run_cookbook_eval` runs whole: its loaders,
the blurb fill into a real cache file, the throwaway pgvector Postgres and
Elasticsearch it starts for itself (the :mod:`varagity.eval.containers`
helpers), both pre-chunked ingests, and the real retrievers under
``measure_strategies``. Only the three GPU services are stood in for: the
e2e suite's hashed bag-of-words embeddings, under which lexically similar
texts land near each other, a reranker that scores a document by the share
of the question's words it holds, and the unit suite's stub LLM, which
counts what it is asked.

The dataset is three small documents in ``tmp_path``, in the cookbook's
shape. The runner replaces its first index with its second and stops its
stores when it returns, so the test reads both stores twice: just before the
second ingest, and just before the stores stop. What the answer key resolved
to can then be held against what Postgres and Elasticsearch really stored,
for each index.

A second run over the same folder then finds the first one's blurbs: it
asks the LLM nothing and builds the same contextual index.

Select with ``pytest -m integration`` (needs Docker; no GPU).
"""

import hashlib
import json
import re
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any

import psycopg
import pytest
from elasticsearch import Elasticsearch

from tests.e2e.test_query_pipeline import FakeEmbeddings as BagOfWordsEmbeddings
from tests.unit.test_eval_cookbook import (
    BASE_MODEL,
    SituatingLLM,
    blurbs_for,
    golden_row,
    raw_document,
    write_corpus,
    write_golden,
)
from varagity.context.contextual import CONTEXTUAL_PROMPT
from varagity.eval import cookbook
from varagity.eval.containers import EphemeralStores
from varagity.eval.cookbook import load_cookbook_corpus, run_cookbook_eval
from varagity.eval.evaluate import K_VALUES
from varagity.eval.strategies import INDEXES, NO_LLM_PER_QUERY, config_key
from varagity.models.rerank import RerankResult
from varagity.stores.records import content_hash, derive_doc_id

pytestmark = pytest.mark.integration

UUID_A, UUID_B, UUID_C = "a" * 64, "b" * 64, "c" * 64

# The first two documents open with the same license header, as several
# files of one project do in the real dataset.
HEADER = "// Licensed under the Apache License, Version 2.0. See the LICENSE file.\n"

DOCUMENTS = [
    raw_document(
        "doc_1",
        UUID_A,
        HEADER,
        "/// Decodes base64 input with the standard alphabet.\n"
        "pub fn decode_base64(input: &str) -> Vec<u8> {\n"
        "    STANDARD.decode(input).unwrap()\n"
        "}\n",
        "/// Rotates every letter by thirteen places.\n"
        "pub fn rot13(text: &str) -> String {\n"
        "    text.chars().map(rotate).collect()\n"
        "}\n",
    ),
    raw_document(
        "doc_2",
        UUID_B,
        HEADER,
        "/// Opens a TCP socket to the host and port.\n"
        "fn open_socket(host: &str, port: u16) -> TcpStream {\n"
        "    TcpStream::connect((host, port)).unwrap()\n"
        "}\n",
        "/// Sleeps between attempts, doubling the delay as backoff.\n"
        "fn retry(attempts: u32, delay_ms: u64) {\n"
        "    sleep(Duration::from_millis(delay_ms << attempts));\n"
        "}\n",
    ),
    raw_document(
        "doc_3",
        UUID_C,
        "# Loads the YAML manifest from disk.\n"
        "def parse_manifest(path):\n"
        "    return yaml.safe_load(open(path))\n",
        "# Renders rows and columns as a text table.\n"
        "def render_table(rows, columns):\n"
        "    return tabulate(rows, headers=columns)\n",
    ),
]
N_CHUNKS = 8

# (the question, its golden pairs). The first and the third each have one
# golden chunk, which shares most of the question's words and no other does.
QUESTIONS: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] = (
    ("What decodes base64 input with the standard alphabet?", ((UUID_A, 1),)),
    (
        "How is a TCP socket opened to a host and port, and what is the backoff delay "
        "between attempts?",
        ((UUID_B, 1), (UUID_B, 2)),
    ),
    ("What renders rows and columns as a text table?", ((UUID_C, 1),)),
    ("Under which license is the decoder's file?", ((UUID_A, 0),)),
)

# The runner's own, taken before any test stands a wrapper in their place.
REAL_EPHEMERAL_STORES = cookbook.ephemeral_stores
REAL_INGEST_PRECHUNKED = cookbook.ingest_prechunked


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class WordOverlapRerank:
    """Stand-in for the rerank client: the share of the question's words a document holds."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
        verbose: int | None = None,
    ) -> list[RerankResult]:
        self.calls.append((query, list(documents)))
        wanted = _words(query)
        results = [
            RerankResult(index=index, relevance_score=len(wanted & _words(text)) / len(wanted))
            for index, text in enumerate(documents)
        ]
        # Most relevant first, as the service answers.
        return sorted(results, key=lambda result: result.relevance_score, reverse=True)


def read_stores(stores: EphemeralStores) -> dict[str, Any]:
    """Read what Postgres and Elasticsearch hold right now, past the store clients.

    Returns:
        The ``documents`` rows; the ``chunks`` rows in corpus order; and
        ``bm25``, each Elasticsearch document's ``(original_index,
        contextualized_content)`` by its id.
    """
    with psycopg.connect(stores.pg_conninfo) as conn:
        documents = conn.execute(
            "SELECT doc_id, source, file_type, content_hash, n_chunks FROM documents"
        ).fetchall()
        chunks = conn.execute(
            "SELECT chunk_id, doc_id, original_index, chunk_index, content, context, "
            "contextualized_content, metadata->>'chunking_strategy' "
            "FROM chunks ORDER BY original_index"
        ).fetchall()
    with Elasticsearch(stores.es_url) as raw:
        hits = raw.search(index=stores.bm25.index_name, query={"match_all": {}}, size=100)
    bm25 = {
        hit["_id"]: (hit["_source"]["original_index"], hit["_source"]["contextualized_content"])
        for hit in hits["hits"]["hits"]
    }
    return {"documents": documents, "chunks": chunks, "bm25": bm25}


def reading_the_first_index(held: dict[str, Any]) -> Callable[..., int]:
    """Wrap the runner's ingest to read the stores before the second index replaces the first.

    Args:
        held: Given ``"noncontextual"``: what both stores hold when the
            reingest is about to start.
    """

    def ingest(corpus: Any, *, stores: EphemeralStores, reingest: bool, **keywords: Any) -> int:
        if reingest:
            held["noncontextual"] = read_stores(stores)
        return REAL_INGEST_PRECHUNKED(corpus, stores=stores, reingest=reingest, **keywords)

    return ingest


def reading_the_last_index(
    held: dict[str, Any],
) -> Callable[[], AbstractContextManager[EphemeralStores]]:
    """Wrap the runner's ``ephemeral_stores`` to read both stores before they stop.

    Args:
        held: Given ``"contextual"``: what both stores hold once the run is
            over.
    """

    @contextmanager
    def stores_read_back() -> Iterator[EphemeralStores]:
        with REAL_EPHEMERAL_STORES() as stores:
            yield stores
            held["contextual"] = read_stores(stores)

    return stores_read_back


def test_the_runner_measures_both_indexes_against_real_stores_and_reuses_its_blurbs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings_env: Callable[..., None]
) -> None:
    """Loaders → blurb fill → real containers → two ingests → eight configs → the file.

    Then the same again over the cache file the first run left: no LLM call,
    the same blurbs in the stores, the same scores.
    """
    settings_env(
        EMBEDDING_MODEL="fake-bow-1024",
        EMBEDDING_DIM=1024,
        RERANK_MODEL="fake-word-overlap",
        BASE_MODEL=BASE_MODEL,
        LLM_TEMPERATURE=0.6,
        LLM_CONTEXT_TOKENS=16384,
        CONTEXTUALIZE_MAX_TOKENS=2048,
    )
    cookbook_dir = tmp_path / "cookbook"
    cookbook_dir.mkdir()
    dataset = load_cookbook_corpus(write_corpus(cookbook_dir, DOCUMENTS))
    write_golden(cookbook_dir, *(golden_row(query, *pairs) for query, pairs in QUESTIONS))
    questions = [query for query, _ in QUESTIONS]

    def run(llm: SituatingLLM) -> tuple[dict[str, Any], dict[str, Any], Any, WordOverlapRerank]:
        """One whole run with fresh model stand-ins; also what the stores held, per index."""
        embeddings, reranker = BagOfWordsEmbeddings(), WordOverlapRerank()
        models = {"embedding": embeddings, "rerank": reranker, "default": llm}
        held: dict[str, Any] = {}
        monkeypatch.setattr(cookbook, "get_model", models.__getitem__)
        monkeypatch.setattr(cookbook, "ephemeral_stores", reading_the_last_index(held))
        monkeypatch.setattr(cookbook, "ingest_prechunked", reading_the_first_index(held))
        document = run_cookbook_eval(
            cookbook_dir=cookbook_dir, results_dir=tmp_path / "results", verbose=0
        )
        return document, held, embeddings, reranker

    llm = SituatingLLM(dataset)
    document, held, embeddings, reranker = run(llm)

    # ── the fill: every blurb generated once, into the file the document names ──
    assert llm.asked == [chunk["chunk_id"] for raw in DOCUMENTS for chunk in raw["chunks"]]
    assert llm.models_asked == 1 + N_CHUNKS  # up front, then after each generation
    prompt_sha256 = hashlib.sha256(CONTEXTUAL_PROMPT.encode()).hexdigest()
    cache_path = cookbook_dir / "blurbs" / f"{BASE_MODEL}.{prompt_sha256[:8]}.jsonl"
    assert document["chat_model"] == BASE_MODEL
    assert document["blurbs"]["cache"] == str(cache_path)
    assert (
        document["blurbs"]["reused"],
        document["blurbs"]["generated"],
        document["blurbs"]["empty"],
    ) == (0, N_CHUNKS, 0)
    assert len(cache_path.read_bytes().splitlines()) == 1 + N_CHUNKS  # the header, then a line each

    # ── identity: what the two files resolve to is what the stores held ──
    doc_ids = {
        raw["original_uuid"]: derive_doc_id(
            raw["original_uuid"], content_hash(raw["content"].encode())
        )
        for raw in DOCUMENTS
    }
    expected_chunks = [
        (f"{doc_ids[raw['original_uuid']]}::{chunk['original_index']}", chunk["content"])
        for raw in DOCUMENTS
        for chunk in raw["chunks"]
    ]
    blurbs = list(blurbs_for(dataset).values())  # in corpus order, as `expected_chunks`
    assert len(expected_chunks) == N_CHUNKS == document["chunks_ingested"] == len(blurbs)
    expected_documents = sorted(
        (
            doc_ids[raw["original_uuid"]],
            f"cookbook:{raw['original_uuid']}",
            "txt",
            content_hash(raw["content"].encode()),
            len(raw["chunks"]),
        )
        for raw in DOCUMENTS
    )
    for index_key, first_index in (("noncontextual", 0), ("contextual", N_CHUNKS)):
        rows = held[index_key]["chunks"]
        # Postgres: every chunk, as it is, under the id the recipe gives.
        assert [(row[0], row[4]) for row in rows] == expected_chunks, index_key
        # The corpus-global index counts on across documents, and the second
        # index counts on from the first, as a production reingest does. The
        # per-document one restarts.
        assert [row[2] for row in rows] == list(range(first_index, first_index + N_CHUNKS))
        assert [row[3] for row in rows] == [0, 1, 2, 0, 1, 2, 0, 1], index_key
        assert {row[7] for row in rows} == {"cookbook_prechunked"}, index_key
        assert sorted(held[index_key]["documents"]) == expected_documents, index_key
        # Elasticsearch: the same chunks under the same ids, each with the
        # corpus index and the indexed text its Postgres row has.
        assert held[index_key]["bm25"] == {row[0]: (row[2], row[6]) for row in rows}, index_key
    # The non-contextual index: no blurb, so the embedded text is the chunk.
    assert all(row[5] is None and row[6] == row[4] for row in held["noncontextual"]["chunks"])
    # The contextual index: each chunk's blurb, leading its embedded and indexed text.
    assert [row[5] for row in held["contextual"]["chunks"]] == blurbs
    assert all(row[6] == f"{row[5]}\n\n{row[4]}" for row in held["contextual"]["chunks"])

    # ── the strict answer-key check passed: the run got past it, and every
    # golden id it scored against is one of the stored chunks ──
    assert [query["query"] for query in document["per_query"]] == questions
    assert [query["golden"] for query in document["per_query"]] == [
        [f"{doc_ids[uuid]}::{index}" for uuid, index in pairs] for _, pairs in QUESTIONS
    ]
    assert [query["golden_labels"] for query in document["per_query"]] == [
        ["doc_1_chunk_1"],
        ["doc_2_chunk_1", "doc_2_chunk_2"],
        ["doc_3_chunk_1"],
        ["doc_1_chunk_0"],
    ]
    stored_ids = {row[0] for row in held["contextual"]["chunks"]}
    assert {chunk_id for query in document["per_query"] for chunk_id in query["golden"]} <= (
        stored_ids
    )
    # doc_2 opens with the same header as the golden doc_1 chunk 0.
    assert document["ambiguous_golden"] == ["doc_1_chunk_0"]

    # ── every config carries its three fields beside its scores ──
    measured = [
        (row, index) for index in INDEXES for row in NO_LLM_PER_QUERY if index.key in row.indexes
    ]
    assert list(document["configs"]) == [config_key(row, index) for row, index in measured]
    assert [index.key for _, index in measured] == ["noncontextual"] * 3 + ["contextual"] * 5
    for row, index in measured:
        key = config_key(row, index)
        config = document["configs"][key]
        assert (config["label"], config["index"], config["six"]) == (
            row.label,
            index.key,
            row.six,
        ), key
        assert config["seconds"] >= 0, key
        assert list(config["recall"]) == list(config["pass"]) == [str(k) for k in K_VALUES], key
        # Eight chunks: the deepest cut holds the whole store, so every
        # golden chunk is in it exactly when its id is a stored one.
        assert config["recall"][str(max(K_VALUES))] == 1.0, key
        assert config["pass"][str(max(K_VALUES))] == 1.0, key
        # And the real retrievers rank: a golden chunk that alone shares
        # its question's words comes first, with or without its blurb.
        ranks = [query["golden_ranks"][key] for query in document["per_query"]]
        assert list(ranks[0].values()) == [1], key
        assert list(ranks[2].values()) == [1], key
        assert all(isinstance(rank, int) for found in ranks for rank in found.values()), key
    assert document["indexes"] == [{"key": index.key, "label": index.label} for index in INDEXES]
    assert list(document["ingest_seconds"]) == [index.key for index in INDEXES]

    # ── the model services: one ping, then each rerank row's questions ──
    assert reranker.calls[0] == ("ping", ["pong"])
    assert [query for query, _ in reranker.calls[1:]] == questions * 3
    # On the non-contextual index the reranker judged the chunks as they are
    # (no blurb to append). On the contextual one it judged each chunk with
    # its blurb, then, for the content-only row, without it.
    bare = {text for _, text in expected_chunks}
    with_blurbs = {
        f"{text}\n\nContext: {blurb}"
        for (_, text), blurb in zip(expected_chunks, blurbs, strict=True)
    }
    judged = [set(documents) for _, documents in reranker.calls[1:]]
    assert judged == [bare] * 4 + [with_blurbs] * 4 + [bare] * 4
    # One query encoding per question for each config but BM25's.
    assert sorted(embeddings.query_calls) == sorted(7 * questions)

    # ── the rerank reports ──
    # Eight chunks fit inside the top ten whoever orders them: all tied.
    assert document["rerank_input"] == {
        "k": 10,
        "content_and_blurb_better": 0,
        "content_only_better": 0,
        "tied": len(QUESTIONS),
    }
    # The eval's pinned caps, in characters: no test loads the reranker's tokenizer.
    assert (
        document["rerank_max_doc_tokens"],
        document["rerank_max_query_tokens"],
        document["rerank_cap_counted_in"],
    ) == (768, 256, "chars")
    assert document["rerank_docs_over_cap"] == {"content_only": 0, "content_and_blurb": 0}

    # ── the file is written, as the document that was returned ──
    assert document["kind"] == "cookbook_retrieval"
    assert document["dataset"] == {
        "repo": "anthropics/claude-cookbooks",
        "commit": "ed9b068",
        "documents": 3,
        "chunks": N_CHUNKS,
    }
    assert (document["embedding_model"], document["rerank_model"]) == (
        "fake-bow-1024",
        "fake-word-overlap",
    )
    path = Path(document["results_path"])
    assert path.parent == tmp_path / "results"
    assert path.name.endswith("-cookbook.json")
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written == {key: value for key, value in document.items() if key != "results_path"}

    # ── a second run: new stores, new clients, the same cache file ──
    cache_before = cache_path.read_bytes()
    # The server has another model loaded by now, which a full cache never notices.
    later_llm = SituatingLLM(dataset, models=["/models/another.gguf"])

    later, later_held, _, _ = run(later_llm)

    # Nothing went to the LLM server: no generation, no token count, no model list.
    assert later_llm.prompts == []
    assert later_llm.counted == []
    assert later_llm.models_asked == 0
    assert later["blurbs"] == {
        "cache": str(cache_path),
        "reused": N_CHUNKS,
        "generated": 0,
        "empty": 0,
        "generate_seconds": 0.0,
    }
    assert cache_path.read_bytes() == cache_before
    # The same blurbs went into the stores, so the same index was measured.
    assert [row[5] for row in later_held["contextual"]["chunks"]] == blurbs
    assert later_held["contextual"]["bm25"] == held["contextual"]["bm25"]
    assert list(later["configs"]) == list(document["configs"])
    for key in document["configs"]:
        assert later["configs"][key]["recall"] == document["configs"][key]["recall"], key
        assert later["configs"][key]["pass"] == document["configs"][key]["pass"], key
    assert [query["golden_ranks"] for query in later["per_query"]] == [
        query["golden_ranks"] for query in document["per_query"]
    ]
