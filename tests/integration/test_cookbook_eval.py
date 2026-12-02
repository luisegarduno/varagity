"""Integration test for the cookbook retrieval eval against real stores.

:func:`varagity.eval.cookbook.run_cookbook_eval` runs whole: its loaders,
the throwaway pgvector Postgres and Elasticsearch it starts for itself (the
:mod:`varagity.eval.containers` helpers), the pre-chunked ingest, and the
real retrievers under ``measure_strategies``. Only the two GPU services are
stood in for: the e2e suite's hashed bag-of-words embeddings, under which
lexically similar texts land near each other, and a reranker that scores a
document by the share of the question's words it holds.

The dataset is three small documents in ``tmp_path``, in the cookbook's
shape. The runner stops its stores when it returns, so the test reads them
back just before that: what the answer key resolved to can then be held
against what Postgres and Elasticsearch really stored.

Select with ``pytest -m integration`` (needs Docker; no GPU).
"""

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
from tests.unit.test_eval_cookbook import golden_row, raw_document, write_corpus, write_golden
from varagity.eval import cookbook
from varagity.eval.containers import EphemeralStores
from varagity.eval.cookbook import run_cookbook_eval
from varagity.eval.evaluate import K_VALUES
from varagity.eval.strategies import NO_LLM_PER_QUERY, NONCONTEXTUAL_INDEX, config_key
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


def reading_back(
    start: Callable[[], AbstractContextManager[EphemeralStores]], held: dict[str, Any]
) -> Callable[[], AbstractContextManager[EphemeralStores]]:
    """Wrap the runner's ``ephemeral_stores`` to read both stores before they stop.

    Args:
        start: The real ``ephemeral_stores``.
        held: Filled, once the run is over, with the ``documents`` and
            ``chunks`` rows and the ids Elasticsearch holds (``bm25_ids``).
    """

    @contextmanager
    def stores_read_back() -> Iterator[EphemeralStores]:
        with start() as stores:
            yield stores
            with psycopg.connect(stores.pg_conninfo) as conn:
                held["documents"] = conn.execute(
                    "SELECT doc_id, source, file_type, content_hash, n_chunks FROM documents"
                ).fetchall()
                held["chunks"] = conn.execute(
                    "SELECT chunk_id, doc_id, original_index, chunk_index, content, context, "
                    "contextualized_content, metadata->>'chunking_strategy' "
                    "FROM chunks ORDER BY original_index"
                ).fetchall()
            with Elasticsearch(stores.es_url) as raw:
                hits = raw.search(
                    index=stores.bm25.index_name,
                    query={"match_all": {}},
                    size=100,
                    source=False,
                )
                held["bm25_ids"] = [hit["_id"] for hit in hits["hits"]["hits"]]

    return stores_read_back


def test_the_runner_measures_the_dataset_against_real_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings_env: Callable[..., None]
) -> None:
    """Loaders → real containers → pre-chunked ingest → three strategies → the file."""
    settings_env(
        EMBEDDING_MODEL="fake-bow-1024", EMBEDDING_DIM=1024, RERANK_MODEL="fake-word-overlap"
    )
    cookbook_dir = tmp_path / "cookbook"
    cookbook_dir.mkdir()
    write_corpus(cookbook_dir, DOCUMENTS)
    write_golden(cookbook_dir, *(golden_row(query, *pairs) for query, pairs in QUESTIONS))

    embeddings, reranker = BagOfWordsEmbeddings(), WordOverlapRerank()
    models = {"embedding": embeddings, "rerank": reranker}
    monkeypatch.setattr(cookbook, "get_model", models.__getitem__)  # no "default": no LLM
    held: dict[str, Any] = {}
    monkeypatch.setattr(cookbook, "ephemeral_stores", reading_back(cookbook.ephemeral_stores, held))

    document = run_cookbook_eval(
        cookbook_dir=cookbook_dir, results_dir=tmp_path / "results", verbose=0
    )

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
    assert len(expected_chunks) == N_CHUNKS == document["chunks_ingested"]
    # Postgres: every chunk, as it is, under the id the recipe gives.
    assert [(row[0], row[4]) for row in held["chunks"]] == expected_chunks
    # The corpus-global index counts on across documents; the per-document one restarts.
    assert [row[2] for row in held["chunks"]] == list(range(N_CHUNKS))
    assert [row[3] for row in held["chunks"]] == [0, 1, 2, 0, 1, 2, 0, 1]
    # The non-contextual index: no blurb, so the embedded text is the chunk.
    assert all(row[5] is None and row[6] == row[4] for row in held["chunks"])
    assert {row[7] for row in held["chunks"]} == {"cookbook_prechunked"}
    assert sorted(held["documents"]) == sorted(
        (
            doc_ids[raw["original_uuid"]],
            f"cookbook:{raw['original_uuid']}",
            "txt",
            content_hash(raw["content"].encode()),
            len(raw["chunks"]),
        )
        for raw in DOCUMENTS
    )
    # Elasticsearch: the same chunks, under the same ids.
    assert sorted(held["bm25_ids"]) == sorted(chunk_id for chunk_id, _ in expected_chunks)

    # ── the strict answer-key check passed: the run got past it, and every
    # golden id it scored against is one of the stored chunks ──
    assert [query["query"] for query in document["per_query"]] == [q for q, _ in QUESTIONS]
    assert [query["golden"] for query in document["per_query"]] == [
        [f"{doc_ids[uuid]}::{index}" for uuid, index in pairs] for _, pairs in QUESTIONS
    ]
    assert [query["golden_labels"] for query in document["per_query"]] == [
        ["doc_1_chunk_1"],
        ["doc_2_chunk_1", "doc_2_chunk_2"],
        ["doc_3_chunk_1"],
        ["doc_1_chunk_0"],
    ]
    stored_ids = {row[0] for row in held["chunks"]}
    assert {chunk_id for query in document["per_query"] for chunk_id in query["golden"]} <= (
        stored_ids
    )
    # doc_2 opens with the same header as the golden doc_1 chunk 0.
    assert document["ambiguous_golden"] == ["doc_1_chunk_0"]

    # ── every config carries its three fields beside its scores ──
    rows = [row for row in NO_LLM_PER_QUERY if NONCONTEXTUAL_INDEX.key in row.indexes]
    assert list(document["configs"]) == [config_key(row, NONCONTEXTUAL_INDEX) for row in rows]
    assert len(rows) == 3
    for row in rows:
        key = config_key(row, NONCONTEXTUAL_INDEX)
        config = document["configs"][key]
        assert (config["label"], config["index"], config["six"]) == (
            row.label,
            NONCONTEXTUAL_INDEX.key,
            row.six,
        ), key
        assert config["seconds"] >= 0, key
        assert list(config["recall"]) == list(config["pass"]) == [str(k) for k in K_VALUES], key
        # Eight chunks: the deepest cut holds the whole store, so every
        # golden chunk is in it exactly when its id is a stored one.
        assert config["recall"][str(max(K_VALUES))] == 1.0, key
        assert config["pass"][str(max(K_VALUES))] == 1.0, key
        # And the real retrievers rank: a golden chunk that alone shares
        # its question's words comes first.
        ranks = [query["golden_ranks"][key] for query in document["per_query"]]
        assert list(ranks[0].values()) == [1], key
        assert list(ranks[2].values()) == [1], key
        assert all(isinstance(rank, int) for found in ranks for rank in found.values()), key
    assert document["indexes"] == [
        {"key": NONCONTEXTUAL_INDEX.key, "label": NONCONTEXTUAL_INDEX.label}
    ]
    assert list(document["ingest_seconds"]) == [NONCONTEXTUAL_INDEX.key]

    # ── the model services: one ping, then the rerank row's questions ──
    assert reranker.calls[0] == ("ping", ["pong"])
    assert [query for query, _ in reranker.calls[1:]] == [query for query, _ in QUESTIONS]
    # The reranker judged the chunks as they are (no blurb to append).
    chunk_texts = {text for _, text in expected_chunks}
    assert all(set(documents) == chunk_texts for _, documents in reranker.calls[1:])
    # One query encoding per question for each of the three strategies.
    assert sorted(embeddings.query_calls) == sorted(3 * [query for query, _ in QUESTIONS])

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
