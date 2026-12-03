"""Unit tests for the cookbook retrieval eval (``varagity.eval.cookbook``).

The loader and the answer key run over small JSON and JSONL files in
``tmp_path``, with every id recomputed through the real ``derive_doc_id``.
The vendored dataset is then pinned as shipped: its checksums, its counts,
and the properties the identity mapping leans on. ``ingest_prechunked`` runs
over the loader's store fakes, on one shared timeline so the order of its
writes is exact. The blurb fill runs against real cache files in
``tmp_path`` and a stub LLM that counts its calls, which is how the resume
cases are told apart: what a fill generated is what the stub was asked.
Last, ``run_cookbook_eval`` runs end to end over faked stores and model
clients: the live run needs Docker and the GPU services, and
``tests/integration/test_cookbook_eval.py`` covers the real stores.
"""

import hashlib
import json
import logging
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any

import pytest

from tests.unit.test_contextual import RecordingLLM
from tests.unit.test_hyde import FakeEmbeddings as BothModesEmbeddings
from tests.unit.test_loader import FakeBM25, FakeEmbeddings, FakeStore
from varagity.config import get_settings
from varagity.context.contextual import CONTEXTUAL_PROMPT
from varagity.eval import cookbook, evaluate
from varagity.eval.blurbs import BlurbCache
from varagity.eval.containers import EphemeralStores
from varagity.eval.cookbook import (
    COOKBOOK_DIR,
    CORPUS_FILE,
    GOLDEN_FILE,
    RERANK_CONTENT_ONLY_CONFIG,
    RERANK_WITH_BLURB_CONFIG,
    BlurbFill,
    CookbookChunk,
    CookbookCorpus,
    CookbookDocument,
    ambiguous_golden,
    check_served_model,
    compare_rerank_inputs,
    count_rerank_docs_over_cap,
    fill_blurb_cache,
    fill_document_blurbs,
    ingest_prechunked,
    load_cookbook_corpus,
    load_cookbook_golden,
    run_cookbook_eval,
)
from varagity.eval.datasets import ResolvedGoldenEntry
from varagity.eval.evaluate import K_VALUES, PINNED_EVAL_SETTINGS
from varagity.eval.strategies import INDEXES, NO_LLM_PER_QUERY, STRATEGIES, config_key
from varagity.ingest.loader import IngestStages, embed_chunks, store_chunks
from varagity.models.rerank import RerankResult
from varagity.stores.bm25_store import BM25Hit
from varagity.stores.records import ChunkRecord, RetrievedChunk, content_hash, derive_doc_id

# ── a small dataset in the cookbook's shape ──────────────────────────────

UUID_A, UUID_B, UUID_C = "a" * 64, "b" * 64, "c" * 64

HEADER = "// Licensed under the Apache License, Version 2.0.\n"
DECODE = "fn decode(input: &str) -> Vec<u8> { todo!() }\n"
ENCODE = "fn encode(bytes: &[u8]) -> String { todo!() }\n"
SOLVE = "def solve(cipher):\n    return cipher[::-1]\n"


def raw_document(label: str, uuid: str, *chunks: str) -> dict[str, Any]:
    """One document as ``codebase_chunks.json`` spells it."""
    return {
        "doc_id": label,
        "original_uuid": uuid,
        "content": "".join(chunks),
        "chunks": [
            {"chunk_id": f"{label}_chunk_{index}", "original_index": index, "content": text}
            for index, text in enumerate(chunks)
        ],
    }


def three_documents() -> list[dict[str, Any]]:
    """Three documents, five chunks. The first two open with the same license header."""
    return [
        raw_document("doc_1", UUID_A, HEADER, DECODE),
        raw_document("doc_2", UUID_B, HEADER, ENCODE),
        raw_document("doc_3", UUID_C, SOLVE),
    ]


def doc_id_of(document: dict[str, Any]) -> str:
    """A raw document's ``doc_id``, recomputed through the production recipe."""
    return derive_doc_id(document["original_uuid"], content_hash(document["content"].encode()))


def write_corpus(directory: Path, documents: Any) -> Path:
    """Write ``codebase_chunks.json`` the way the dataset is: indented, no final newline."""
    path = directory / CORPUS_FILE
    path.write_text(json.dumps(documents, indent=2), encoding="utf-8")
    return path


def golden_row(query: str, *pairs: tuple[str, int]) -> dict[str, Any]:
    """One answer-key line, with the keys the loader never reads beside the two it does."""
    return {
        "query": query,
        "answer": "an answer the eval never reads",
        "golden_doc_uuids": sorted({uuid for uuid, _ in pairs}),
        "golden_chunk_uuids": [[uuid, index] for uuid, index in pairs],
        "golden_documents": [],
        "golden_chunks": [],
        "meta": {"repo_name": "example/repo"},
    }


def write_golden(directory: Path, *rows: dict[str, Any] | str) -> Path:
    """Write ``evaluation_set.jsonl``: a dict is dumped, a string goes in as the raw line."""
    path = directory / GOLDEN_FILE
    lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def corpus(tmp_path: Path) -> CookbookCorpus:
    return load_cookbook_corpus(write_corpus(tmp_path, three_documents()))


# ── the corpus loader ────────────────────────────────────────────────────


def _first_document(change: Callable[[dict[str, Any]], Any]) -> list[Any]:
    """The three documents, with ``change`` applied to the first."""
    first, *rest = three_documents()
    return [change(first), *rest]


def _without(key: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    return lambda document: {name: value for name, value in document.items() if name != key}


def _with(**fields: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    return lambda document: {**document, **fields}


OUT_OF_SHAPE_CORPORA: dict[str, Any] = {
    "not a list": {"documents": three_documents()},
    "a document that is not an object": _first_document(lambda document: "doc_1"),
    "no uuid": _first_document(_without("original_uuid")),
    "an empty uuid": _first_document(_with(original_uuid="")),
    "no label": _first_document(_without("doc_id")),
    "an empty label": _first_document(_with(doc_id="")),
    "no content": _first_document(_without("content")),
    "no chunks": _first_document(_with(chunks=[])),
    "a chunk without content": _first_document(_with(chunks=[{"original_index": 0}])),
    "a chunk without an index": _first_document(_with(chunks=[{"content": HEADER}])),
    "a chunk index that is a string": _first_document(
        _with(chunks=[{"original_index": "0", "content": HEADER}])
    ),
    "a negative chunk index": _first_document(
        _with(chunks=[{"original_index": -1, "content": HEADER}])
    ),
}


class TestLoadCookbookCorpus:
    def test_documents_load_in_file_order_with_their_chunks(self, corpus: CookbookCorpus) -> None:
        assert [(document.label, document.uuid) for document in corpus.documents] == [
            ("doc_1", UUID_A),
            ("doc_2", UUID_B),
            ("doc_3", UUID_C),
        ]
        first, _, last = corpus.documents
        assert first.content == HEADER + DECODE
        assert first.chunks == (CookbookChunk(0, HEADER), CookbookChunk(1, DECODE))
        assert last.chunks == (CookbookChunk(0, SOLVE),)

    def test_doc_id_is_the_production_recipe_over_the_dataset_uuid(
        self, corpus: CookbookCorpus
    ) -> None:
        assert [document.doc_id for document in corpus.documents] == [
            doc_id_of(raw) for raw in three_documents()
        ]
        # Spelled out once: the uuid stands where production puts the relative path.
        assert corpus.documents[2].doc_id == derive_doc_id(UUID_C, content_hash(SOLVE.encode()))

    def test_the_same_text_under_two_uuids_is_two_documents(self, tmp_path: Path) -> None:
        twins = [raw_document("doc_1", UUID_A, HEADER), raw_document("doc_2", UUID_B, HEADER)]

        first, second = load_cookbook_corpus(write_corpus(tmp_path, twins)).documents

        assert first.content == second.content
        assert first.doc_id != second.doc_id

    def test_by_uuid_addresses_the_same_documents_read_only(self, corpus: CookbookCorpus) -> None:
        assert list(corpus.by_uuid) == [UUID_A, UUID_B, UUID_C]
        assert corpus.by_uuid[UUID_B] is corpus.documents[1]
        with pytest.raises(TypeError):
            corpus.by_uuid["d" * 64] = corpus.documents[0]  # type: ignore[index]

    def test_invalid_json_names_the_file(self, tmp_path: Path) -> None:
        path = tmp_path / CORPUS_FILE
        path.write_text('[{"doc_id": "doc_1"', encoding="utf-8")
        with pytest.raises(ValueError, match=r"codebase_chunks\.json: not valid JSON"):
            load_cookbook_corpus(path)

    @pytest.mark.parametrize("name", list(OUT_OF_SHAPE_CORPORA))
    def test_a_file_out_of_shape_fails_the_load(self, tmp_path: Path, name: str) -> None:
        path = write_corpus(tmp_path, OUT_OF_SHAPE_CORPORA[name])
        with pytest.raises(ValueError, match=r"codebase_chunks\.json: invalid cookbook corpus"):
            load_cookbook_corpus(path)

    def test_an_empty_corpus_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="cookbook corpus is empty"):
            load_cookbook_corpus(write_corpus(tmp_path, []))

    def test_a_repeated_uuid_names_both_documents(self, tmp_path: Path) -> None:
        documents = three_documents()
        documents[2]["original_uuid"] = UUID_A
        with pytest.raises(ValueError, match=f"doc_3 repeats the uuid of doc_1 .{UUID_A}."):
            load_cookbook_corpus(write_corpus(tmp_path, documents))

    @pytest.mark.parametrize(
        ("indexes", "position", "found"),
        [([1, 2], 0, 1), ([0, 2], 1, 2), ([1, 0], 0, 1)],
        ids=["counting from one", "a gap", "out of order"],
    )
    def test_chunk_indexes_must_count_from_zero_in_order(
        self, tmp_path: Path, indexes: list[int], position: int, found: int
    ) -> None:
        documents = three_documents()
        for chunk, index in zip(documents[0]["chunks"], indexes, strict=True):
            chunk["original_index"] = index
        with pytest.raises(
            ValueError, match=f"doc_1: chunk {position} has original_index {found} "
        ):
            load_cookbook_corpus(write_corpus(tmp_path, documents))

    def test_a_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_cookbook_corpus(tmp_path / CORPUS_FILE)


# ── the answer key ───────────────────────────────────────────────────────

OUT_OF_SHAPE_ROWS: dict[str, dict[str, Any]] = {
    "no query": {"golden_chunk_uuids": [[UUID_A, 0]]},
    "an empty query": {"query": "", "golden_chunk_uuids": [[UUID_A, 0]]},
    "no golden pairs key": {"query": "q"},
    "no golden pairs": {"query": "q", "golden_chunk_uuids": []},
    "a pair of one": {"query": "q", "golden_chunk_uuids": [[UUID_A]]},
    "a pair of three": {"query": "q", "golden_chunk_uuids": [[UUID_A, 0, 1]]},
    "a pair that is not a list": {"query": "q", "golden_chunk_uuids": [UUID_A]},
    "a chunk index that is a string": {"query": "q", "golden_chunk_uuids": [[UUID_A, "0"]]},
    "a fractional chunk index": {"query": "q", "golden_chunk_uuids": [[UUID_A, 0.5]]},
    "a negative chunk index": {"query": "q", "golden_chunk_uuids": [[UUID_A, -1]]},
}


class TestLoadCookbookGolden:
    def test_pairs_resolve_to_the_chunk_ids_the_recipe_gives(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        doc_1, doc_2, doc_3 = (doc_id_of(raw) for raw in three_documents())
        path = write_golden(
            tmp_path,
            golden_row("what decodes?", (UUID_A, 1)),
            golden_row("what is there?", (UUID_B, 1), (UUID_A, 0), (UUID_C, 0)),
        )

        entries = load_cookbook_golden(path, corpus)

        assert [entry.query for entry in entries] == ["what decodes?", "what is there?"]
        assert entries[0].chunk_ids == [f"{doc_1}::1"]
        # One id per pair, in the pairs' own order.
        assert entries[1].chunk_ids == [f"{doc_2}::1", f"{doc_1}::0", f"{doc_3}::0"]

    def test_each_ref_keeps_the_datasets_label_and_index(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        path = write_golden(tmp_path, golden_row("q", (UUID_B, 1), (UUID_C, 0)))

        (entry,) = load_cookbook_golden(path, corpus)

        assert [(ref.rel_source, ref.chunk_index, ref.fact) for ref in entry.relevant] == [
            ("doc_2", 1, None),
            ("doc_3", 0, None),
        ]

    def test_a_question_asked_twice_is_two_entries(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        """The vendored key repeats two question texts, each time of another document."""
        path = write_golden(
            tmp_path,
            golden_row("What namespaces does this file use?", (UUID_A, 1)),
            golden_row("What namespaces does this file use?", (UUID_B, 1)),
        )

        entries = load_cookbook_golden(path, corpus)

        assert [entry.chunk_ids for entry in entries] == [
            [f"{corpus.documents[0].doc_id}::1"],
            [f"{corpus.documents[1].doc_id}::1"],
        ]

    def test_blank_lines_are_skipped(self, tmp_path: Path, corpus: CookbookCorpus) -> None:
        row = golden_row("q", (UUID_A, 0))
        path = write_golden(tmp_path, row, "", "   ", row)
        assert len(load_cookbook_golden(path, corpus)) == 2

    def test_invalid_json_names_its_line_counting_the_blank_ones(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        path = write_golden(tmp_path, golden_row("q", (UUID_A, 0)), "", "{not json")
        with pytest.raises(ValueError, match=r"evaluation_set\.jsonl:3: not valid JSON"):
            load_cookbook_golden(path, corpus)

    @pytest.mark.parametrize("name", list(OUT_OF_SHAPE_ROWS))
    def test_a_line_out_of_shape_names_the_line(
        self, tmp_path: Path, corpus: CookbookCorpus, name: str
    ) -> None:
        path = write_golden(tmp_path, golden_row("q", (UUID_A, 0)), OUT_OF_SHAPE_ROWS[name])
        with pytest.raises(ValueError, match=r":2: invalid answer-key entry"):
            load_cookbook_golden(path, corpus)

    def test_an_unknown_document_uuid_names_the_line(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        stranger = "d" * 64
        path = write_golden(
            tmp_path, golden_row("q", (UUID_A, 0)), golden_row("q", (UUID_B, 0), (stranger, 0))
        )
        with pytest.raises(ValueError, match=f":2: golden chunk names document '{stranger}'"):
            load_cookbook_golden(path, corpus)

    def test_a_chunk_past_the_documents_last_names_the_line(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        path = write_golden(tmp_path, golden_row("q", (UUID_A, 2)))  # doc_1 has chunks 0 and 1
        with pytest.raises(
            ValueError, match=r":1: golden chunk 2 of doc_1 doesn't exist — .* 2 chunk\(s\)"
        ):
            load_cookbook_golden(path, corpus)

    def test_an_empty_file_raises(self, tmp_path: Path, corpus: CookbookCorpus) -> None:
        with pytest.raises(ValueError, match="answer key is empty"):
            load_cookbook_golden(write_golden(tmp_path, ""), corpus)

    def test_a_missing_file_raises(self, tmp_path: Path, corpus: CookbookCorpus) -> None:
        with pytest.raises(FileNotFoundError):
            load_cookbook_golden(tmp_path / GOLDEN_FILE, corpus)

    def test_a_unicode_line_separator_inside_a_question_does_not_end_its_line(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        """The key is not ASCII-escaped, and only a newline ends a JSONL line."""
        query = "what does\u2028this\u0085do?"
        raw_line = json.dumps(golden_row(query, (UUID_A, 0)), ensure_ascii=False)
        assert "\u2028" in raw_line and len(raw_line.splitlines()) == 3

        (entry,) = load_cookbook_golden(write_golden(tmp_path, raw_line), corpus)

        assert entry.query == query

    def test_crlf_line_endings_load(self, tmp_path: Path, corpus: CookbookCorpus) -> None:
        path = tmp_path / GOLDEN_FILE
        lines = [json.dumps(golden_row(query, (UUID_A, 0))) for query in ("q1", "q2")]
        path.write_bytes("".join(f"{line}\r\n" for line in lines).encode())

        assert [entry.query for entry in load_cookbook_golden(path, corpus)] == ["q1", "q2"]


class TestAmbiguousGolden:
    def test_a_golden_chunk_whose_text_another_document_repeats_is_listed(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        path = write_golden(
            tmp_path,
            golden_row("under which license?", (UUID_A, 0)),
            golden_row("what decodes?", (UUID_A, 1)),
        )
        entries = load_cookbook_golden(path, corpus)

        # doc_2 opens with the same header, but no question asks for its copy.
        assert ambiguous_golden(entries, corpus) == ["doc_1_chunk_0"]

    def test_each_is_listed_once_in_answer_key_order(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        path = write_golden(
            tmp_path,
            golden_row("q1", (UUID_B, 0)),
            golden_row("q2", (UUID_C, 0), (UUID_A, 0)),
            golden_row("q3", (UUID_B, 0), (UUID_B, 1)),
        )
        entries = load_cookbook_golden(path, corpus)

        assert ambiguous_golden(entries, corpus) == ["doc_2_chunk_0", "doc_1_chunk_0"]

    def test_a_repeat_inside_one_document_counts(self, tmp_path: Path) -> None:
        echoing = load_cookbook_corpus(
            write_corpus(tmp_path, [raw_document("doc_1", UUID_A, "}\n", DECODE, "}\n")])
        )
        entries = load_cookbook_golden(
            write_golden(tmp_path, golden_row("q", (UUID_A, 2), (UUID_A, 1))), echoing
        )

        assert ambiguous_golden(entries, echoing) == ["doc_1_chunk_2"]

    def test_no_repeated_golden_text_lists_nothing(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        path = write_golden(tmp_path, golden_row("q", (UUID_A, 1), (UUID_B, 1), (UUID_C, 0)))

        assert ambiguous_golden(load_cookbook_golden(path, corpus), corpus) == []


# ── the vendored dataset ─────────────────────────────────────────────────

# sha256 of the two files at anthropics/claude-cookbooks@ed9b068 (the folder's
# README lists them beside the git blob ids).
CORPUS_SHA256 = "70dbed1cb8a90a107b23742b1537051346860f841ec8b03734c1298fa4a34d46"
GOLDEN_SHA256 = "7186e2bed15547a2ed178134876b29e4abb206bf0394facbe61d58bf835ee073"


@pytest.fixture(scope="module")
def shipped_corpus() -> CookbookCorpus:
    return load_cookbook_corpus(COOKBOOK_DIR / CORPUS_FILE)


@pytest.fixture(scope="module")
def shipped_entries(shipped_corpus: CookbookCorpus) -> list[ResolvedGoldenEntry]:
    return load_cookbook_golden(COOKBOOK_DIR / GOLDEN_FILE, shipped_corpus)


class TestShippedDataset:
    """The vendored dataset is the pinned one, and the identity mapping holds over it."""

    @pytest.mark.parametrize(
        ("name", "sha256"), [(CORPUS_FILE, CORPUS_SHA256), (GOLDEN_FILE, GOLDEN_SHA256)]
    )
    def test_both_files_are_byte_identical_to_the_pinned_commit(
        self, name: str, sha256: str
    ) -> None:
        path = COOKBOOK_DIR / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256, (
            f"{path} is not the file at claude-cookbooks@{cookbook.DATASET_COMMIT} — "
            "fetch it again (see the folder's README); it is never edited"
        )

    def test_the_corpus_is_90_documents_and_737_chunks(
        self, shipped_corpus: CookbookCorpus
    ) -> None:
        assert len(shipped_corpus.documents) == 90
        assert sum(len(document.chunks) for document in shipped_corpus.documents) == 737
        assert [document.label for document in shipped_corpus.documents] == [
            f"doc_{number}" for number in range(1, 91)
        ]

    def test_every_document_and_chunk_has_an_id_of_its_own(
        self, shipped_corpus: CookbookCorpus
    ) -> None:
        documents = shipped_corpus.documents
        assert len({document.doc_id for document in documents}) == 90
        assert len(shipped_corpus.by_uuid) == 90
        chunk_ids = {
            f"{document.doc_id}::{chunk.index}"
            for document in documents
            for chunk in document.chunks
        }
        assert len(chunk_ids) == 737

    def test_each_documents_chunks_concatenate_back_to_it(
        self, shipped_corpus: CookbookCorpus
    ) -> None:
        for document in shipped_corpus.documents:
            assert "".join(chunk.content for chunk in document.chunks) == document.content, (
                document.label
            )

    def test_the_answer_key_is_248_questions_and_306_pairs_that_all_resolve(
        self, shipped_corpus: CookbookCorpus, shipped_entries: list[ResolvedGoldenEntry]
    ) -> None:
        assert len(shipped_entries) == 248
        golden = [chunk_id for entry in shipped_entries for chunk_id in entry.chunk_ids]
        assert len(golden) == 306
        # Every pair names a chunk an ingest of the corpus writes.
        written = {
            f"{document.doc_id}::{chunk.index}"
            for document in shipped_corpus.documents
            for chunk in document.chunks
        }
        assert set(golden) <= written
        assert len(set(golden)) == 212
        # Two question texts appear twice, and both uses are kept.
        assert len({entry.query for entry in shipped_entries}) == 246

    def test_nine_golden_chunks_are_ambiguous(
        self, shipped_corpus: CookbookCorpus, shipped_entries: list[ResolvedGoldenEntry]
    ) -> None:
        """Each is a license header that other files of its project repeat word for word."""
        assert ambiguous_golden(shipped_entries, shipped_corpus) == [
            "doc_33_chunk_0",
            "doc_36_chunk_0",
            "doc_39_chunk_0",
            "doc_45_chunk_0",
            "doc_47_chunk_0",
            "doc_48_chunk_0",
            "doc_79_chunk_0",
            "doc_81_chunk_0",
            "doc_83_chunk_0",
        ]

    def test_the_labels_we_report_are_the_datasets_own_chunk_ids(
        self, shipped_corpus: CookbookCorpus
    ) -> None:
        raw = json.loads((COOKBOOK_DIR / CORPUS_FILE).read_text(encoding="utf-8"))
        for raw_doc, document in zip(raw, shipped_corpus.documents, strict=True):
            assert [chunk["chunk_id"] for chunk in raw_doc["chunks"]] == [
                f"{document.label}_chunk_{chunk.index}" for chunk in document.chunks
            ], document.label


# ── the pre-chunked ingest ───────────────────────────────────────────────


def _retrieved(record: ChunkRecord, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=record.chunk_id,
        doc_id=record.doc_id,
        original_index=record.original_index,
        content=record.content,
        context=record.context,
        metadata=record.model_dump(mode="json"),
        score=score,
    )


class TimelineStore(FakeStore):
    """The loader's store fake, each write on a shared timeline, and searchable.

    Every search returns what was stored, in the order it was stored. An
    ANALYZE, a search and a hydration go on the timeline too.
    """

    def __init__(self, timeline: list[str], start_index: int = 0) -> None:
        super().__init__(start_index)
        self.timeline = timeline

    def next_original_index(self) -> int:
        self.timeline.append("watermark")
        return super().next_original_index()

    def store_document(self, *, doc_id: str, **fields: Any) -> None:
        self.timeline.append(f"postgres store {doc_id}")
        super().store_document(doc_id=doc_id, **fields)

    def delete_document(self, doc_id: str) -> int:
        self.timeline.append(f"postgres delete {doc_id}")
        return super().delete_document(doc_id)

    def analyze(self) -> None:
        self.timeline.append("analyze")

    def search(
        self, query_vector: list[float], k: int, verbose: int | None = None
    ) -> list[RetrievedChunk]:
        self.timeline.append("postgres search")
        ranked = [_retrieved(record, 1.0 - rank / 100) for rank, record in enumerate(self.records)]
        return ranked[:k]

    def fetch_by_identity(
        self, keys: list[tuple[str, int]]
    ) -> dict[tuple[str, int], RetrievedChunk]:
        self.timeline.append("postgres fetch")
        rows = {(r.doc_id, r.original_index): _retrieved(r, 0.0) for r in self.records}
        return {key: rows[key] for key in keys if key in rows}


class TimelineBM25(FakeBM25):
    """The loader's BM25 fake, each write on the shared timeline, and searchable."""

    def __init__(self, timeline: list[str]) -> None:
        super().__init__()
        self.timeline = timeline

    def create_index(self) -> bool:
        self.timeline.append("create index")
        return super().create_index()

    def index_chunks(self, records: list[ChunkRecord]) -> int:
        self.timeline.append(f"bm25 index {records[0].doc_id}")
        return super().index_chunks(records)

    def delete_document(self, doc_id: str) -> int:
        self.timeline.append(f"bm25 delete {doc_id}")
        return super().delete_document(doc_id)

    def search(self, query: str, k: int, verbose: int | None = None) -> list[BM25Hit]:
        hits = [
            BM25Hit(
                doc_id=record.doc_id,
                original_index=record.original_index,
                content=record.content,
                contextualized_content=record.contextualized_content,
                score=float(len(self.indexed) - rank),
            )
            for rank, record in enumerate(self.indexed)
        ]
        return hits[:k]


@dataclass
class Fakes:
    """One pair of faked stores on a shared timeline, and the embeddings fake."""

    timeline: list[str]
    store: TimelineStore
    bm25: TimelineBM25
    embeddings: FakeEmbeddings

    @property
    def stores(self) -> EphemeralStores:
        return EphemeralStores(
            store=self.store,  # type: ignore[arg-type]
            bm25=self.bm25,  # type: ignore[arg-type]
            pg_conninfo="",
            es_url="",
        )

    def ingest(self, corpus: CookbookCorpus, **overrides: Any) -> int:
        arguments: dict[str, Any] = {
            "stores": self.stores,
            "embeddings": self.embeddings,
            "blurbs": None,
            "reingest": False,
            "verbose": 0,
            **overrides,
        }
        return ingest_prechunked(corpus, **arguments)


def make_fakes(start_index: int = 0) -> Fakes:
    timeline: list[str] = []
    return Fakes(
        timeline, TimelineStore(timeline, start_index), TimelineBM25(timeline), FakeEmbeddings()
    )


def blurbs_for(corpus: CookbookCorpus) -> dict[tuple[str, int], str]:
    """A blurb for every chunk, naming where it sits."""
    return {
        (document.uuid, chunk.index): f"Chunk {chunk.index} of {document.label}."
        for document in corpus.documents
        for chunk in document.chunks
    }


@pytest.fixture
def model_names(settings_env: Callable[..., None]) -> None:
    settings_env(EMBEDDING_MODEL="test-embedder", RERANK_MODEL="test-reranker")


@pytest.mark.usefixtures("model_names")
class TestIngestPrechunked:
    def test_the_chunks_go_in_as_they_are_under_the_ids_the_answer_key_resolves_to(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        fakes = make_fakes()

        written = fakes.ingest(corpus)

        assert written == 5 == len(fakes.store.records)
        assert [record.content for record in fakes.store.records] == [
            HEADER,
            DECODE,
            HEADER,
            ENCODE,
            SOLVE,
        ]
        # A golden pair for every chunk resolves to exactly the ids written.
        pairs = [
            (document.uuid, chunk.index)
            for document in corpus.documents
            for chunk in document.chunks
        ]
        (entry,) = load_cookbook_golden(write_golden(tmp_path, golden_row("all", *pairs)), corpus)
        assert [record.chunk_id for record in fakes.store.records] == entry.chunk_ids
        # And the answer-key check the eval runs after an ingest finds each document's count.
        assert [fakes.store.document_n_chunks(d.doc_id) for d in corpus.documents] == [2, 2, 1]

    def test_the_corpus_index_counts_on_from_the_stores_watermark_read_once(
        self, corpus: CookbookCorpus
    ) -> None:
        fakes = make_fakes(start_index=100)

        fakes.ingest(corpus)

        assert fakes.timeline.count("watermark") == 1
        records = fakes.store.records
        assert [record.original_index for record in records] == [100, 101, 102, 103, 104]
        # The index within a document is the dataset's own, from 0 each time.
        assert [record.chunk_index for record in records] == [0, 1, 0, 1, 0]

    def test_each_document_is_embedded_once_then_written_to_bm25_before_postgres(
        self, corpus: CookbookCorpus
    ) -> None:
        fakes = make_fakes()
        first, second, third = (document.doc_id for document in corpus.documents)

        fakes.ingest(corpus)

        assert fakes.timeline == [
            "create index",
            "watermark",
            f"bm25 index {first}",
            f"postgres store {first}",
            f"bm25 index {second}",
            f"postgres store {second}",
            f"bm25 index {third}",
            f"postgres store {third}",
        ]
        assert fakes.embeddings.calls == [[HEADER, DECODE], [HEADER, ENCODE], [SOLVE]]
        assert fakes.bm25.indexed == fakes.store.records
        assert len(fakes.store.embeddings) == 5

    def test_a_reingest_deletes_each_document_from_bm25_then_postgres_before_writing_it(
        self, corpus: CookbookCorpus
    ) -> None:
        fakes = make_fakes()
        fakes.ingest(corpus)
        del fakes.timeline[:]

        fakes.ingest(corpus, reingest=True)

        expected = ["create index", "watermark"]
        for document in corpus.documents:
            expected += [
                f"bm25 delete {document.doc_id}",
                f"postgres delete {document.doc_id}",
                f"bm25 index {document.doc_id}",
                f"postgres store {document.doc_id}",
            ]
        assert fakes.timeline == expected

    def test_a_reingest_with_blurbs_replaces_the_bare_chunks(self, corpus: CookbookCorpus) -> None:
        fakes = make_fakes()
        fakes.ingest(corpus)

        written = fakes.ingest(corpus, reingest=True, blurbs=blurbs_for(corpus))

        assert written == 5
        for held in (fakes.store.records, fakes.bm25.indexed):
            assert len(held) == 5
            assert all(record.context for record in held)
        assert len(fakes.store.documents) == 3

    def test_without_blurbs_the_embedded_text_is_the_chunk(self, corpus: CookbookCorpus) -> None:
        fakes = make_fakes()

        fakes.ingest(corpus, blurbs=None)

        for record in fakes.store.records:
            assert record.context is None
            assert record.contextualized_content == record.content

    def test_with_blurbs_the_blurb_leads_the_embedded_and_indexed_text(
        self, corpus: CookbookCorpus
    ) -> None:
        fakes = make_fakes()

        fakes.ingest(corpus, blurbs=blurbs_for(corpus))

        first, second = fakes.store.records[:2]
        assert (first.context, first.content) == ("Chunk 0 of doc_1.", HEADER)
        assert first.contextualized_content == f"Chunk 0 of doc_1.\n\n{HEADER}"
        assert second.contextualized_content == f"Chunk 1 of doc_1.\n\n{DECODE}"
        assert fakes.embeddings.calls[0] == [
            f"Chunk 0 of doc_1.\n\n{HEADER}",
            f"Chunk 1 of doc_1.\n\n{DECODE}",
        ]
        assert fakes.embeddings.calls[2] == [f"Chunk 0 of doc_3.\n\n{SOLVE}"]
        # A blurb changes what is embedded, never the chunk's identity.
        assert [record.chunk_id for record in fakes.store.records] == [
            f"{document.doc_id}::{chunk.index}"
            for document in corpus.documents
            for chunk in document.chunks
        ]

    def test_an_empty_blurb_is_stored_as_no_blurb(self, corpus: CookbookCorpus) -> None:
        fakes = make_fakes()
        blurbs = blurbs_for(corpus)
        blurbs[(UUID_A, 1)] = ""

        fakes.ingest(corpus, blurbs=blurbs)

        first, second = fakes.store.records[:2]
        assert first.context == "Chunk 0 of doc_1."
        assert second.context is None
        assert second.contextualized_content == DECODE

    def test_a_missing_blurb_fails_the_ingest_at_its_document(self, corpus: CookbookCorpus) -> None:
        fakes = make_fakes()
        blurbs = blurbs_for(corpus)
        del blurbs[(UUID_B, 1)]

        with pytest.raises(KeyError):
            fakes.ingest(corpus, blurbs=blurbs)

        # The document before it landed; the one missing a blurb and the one after did not.
        assert list(fakes.store.documents) == [corpus.documents[0].doc_id]
        assert {record.doc_id for record in fakes.bm25.indexed} == {corpus.documents[0].doc_id}

    def test_records_name_the_dataset_document_they_came_from(self, corpus: CookbookCorpus) -> None:
        fakes = make_fakes()

        fakes.ingest(corpus)

        record = fakes.store.records[3]  # doc_2's second chunk
        digest = hashlib.sha256((HEADER + ENCODE).encode()).hexdigest()
        assert record.model_dump(
            include={
                "source",
                "file_name",
                "file_type",
                "page",
                "chunk_size",
                "chunk_overlap",
                "chunking_strategy",
                "embedding_model",
                "content_hash",
                "extraction",
                "heading_path",
            }
        ) == {
            "source": f"cookbook:{UUID_B}",
            "file_name": "doc_2",
            "file_type": "txt",
            "page": None,
            "chunk_size": 0,
            "chunk_overlap": 0,
            "chunking_strategy": "cookbook_prechunked",
            "embedding_model": "test-embedder",
            "content_hash": digest,
            "extraction": "text",
            "heading_path": None,
        }
        # The documents row carries the same hash: the one its doc_id was derived from.
        row = fakes.store.documents[record.doc_id]
        assert (row["source"], row["content_hash"]) == (f"cookbook:{UUID_B}", digest)
        assert record.doc_id == derive_doc_id(UUID_B, digest)

    def test_embedding_and_storing_go_through_the_stage_seam(self, corpus: CookbookCorpus) -> None:
        fakes = make_fakes()
        staged: list[tuple[str, dict[str, Any]]] = []

        def embed(texts: list[str], **keywords: Any) -> list[list[float]]:
            staged.append(("embed", keywords))
            return embed_chunks(texts, **keywords)

        def store(records: list[ChunkRecord], vectors: list[list[float]], **keywords: Any) -> None:
            staged.append(("store", keywords))
            store_chunks(records, vectors, **keywords)

        fakes.ingest(corpus, stages=IngestStages(embed=embed, store=store))

        assert [stage for stage, _ in staged] == ["embed", "store"] * 3
        # Called the way the Prefect tasks behind the eval flow are declared.
        assert staged[0][1] == {"embeddings": fakes.embeddings, "verbose": 0}
        assert staged[1][1] == {"store": fakes.store, "bm25": fakes.bm25}
        assert len(fakes.store.records) == 5

    def test_a_failing_write_fails_the_ingest(self, corpus: CookbookCorpus) -> None:
        """Production counts a failed file and goes on; an eval index must be whole."""
        fakes = make_fakes()

        def refuse(records: list[ChunkRecord]) -> int:
            raise RuntimeError("elasticsearch is gone")

        fakes.bm25.index_chunks = refuse  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="elasticsearch is gone"):
            fakes.ingest(corpus)
        assert fakes.store.documents == {}


# ── the blurb fill ───────────────────────────────────────────────────────

BASE_MODEL = "test-llm.gguf"

# The three documents' chunks by the dataset's labels, in fill order.
ALL_CHUNKS = ["doc_1_chunk_0", "doc_1_chunk_1", "doc_2_chunk_0", "doc_2_chunk_1", "doc_3_chunk_0"]

# The model a stub server comes back with when it is restarted mid-fill,
# and how the served-model check then names it.
OTHER_MODEL = "/models/another.gguf"
SERVES_OTHER_MODEL = f"serves {[OTHER_MODEL]}, not BASE_MODEL '{BASE_MODEL}'"


@pytest.fixture
def blurb_settings(model_names: None, settings_env: Callable[..., None]) -> None:
    """Pin what a cache file's header records, and the window a prompt is fitted to."""
    settings_env(
        BASE_MODEL=BASE_MODEL,
        LLM_TEMPERATURE=0.6,
        LLM_CONTEXT_TOKENS=16384,
        CONTEXTUALIZE_MAX_TOKENS=2048,
    )


class SituatingLLM(RecordingLLM):
    """``test_contextual``'s stub LLM, answering for a cookbook corpus.

    Each chunk gets the blurb :func:`blurbs_for` gives it, unless ``answers``
    scripts another raw response for its label. ``asked`` lists the chunks a
    blurb was generated for, in order, and the inherited ``prompts`` counts
    the generations. The stub also says which models it serves, and can fail
    from its Nth generation on, as a server that went away. Or it can be
    restarted with another model after its first ``switch_after``
    generations, as llama.cpp that came back within the retries: from then
    on it serves :data:`OTHER_MODEL`, and each blurb it writes opens with
    that model's id. The switch lands just as the next generation is asked
    for, so a served-model check made before that generation still passes.
    """

    def __init__(
        self,
        corpus: CookbookCorpus,
        *,
        models: Sequence[str] = (f"/models/{BASE_MODEL}",),
        fail_after: int | None = None,
        switch_after: int | None = None,
        answers: Mapping[str, str] | None = None,
        timeline: list[str] | None = None,
    ) -> None:
        super().__init__("")
        self.models = list(models)
        self.fail_after = fail_after
        self.switch_after = switch_after
        self.answers = dict(answers or {})
        self.timeline: list[str] = [] if timeline is None else timeline
        self.asked: list[str] = []
        self.models_asked = 0
        # A document this small is its own preamble, so its prompt names the chunk.
        self._chunk_of = {
            CONTEXTUAL_PROMPT.format(doc_content=document.content, chunk_content=chunk.content): (
                document.label,
                chunk.index,
            )
            for document in corpus.documents
            for chunk in document.chunks
        }

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        verbose: int | None = None,
    ) -> str:
        if self.fail_after is not None and len(self.asked) >= self.fail_after:
            raise RuntimeError("llama.cpp went away")
        switched = self.switch_after is not None and len(self.asked) >= self.switch_after
        if switched:
            self.models = [OTHER_MODEL]
        super().generate(messages, max_tokens=max_tokens, temperature=temperature, verbose=verbose)
        label, index = self._chunk_of[messages[0]["content"]]
        chunk = f"{label}_chunk_{index}"
        self.asked.append(chunk)
        self.timeline.append(f"blurb {chunk}")
        blurb = self.answers.get(chunk, f"Chunk {index} of {label}.")
        return f"{OTHER_MODEL} says: {blurb}" if switched else blurb

    def served_models(self) -> list[str]:
        self.models_asked += 1
        self.timeline.append("served models")
        return list(self.models)


def blurb_cache(directory: Path) -> BlurbCache:
    """The cache ``run_cookbook_eval`` opens in ``directory``, under the current settings."""
    return BlurbCache(
        directory,
        llm=BASE_MODEL,
        prompt=CONTEXTUAL_PROMPT,
        dataset_commit=cookbook.DATASET_COMMIT,
        settings=get_settings(),
    )


def fill(
    corpus: CookbookCorpus, cache: BlurbCache, llm: SituatingLLM, **keywords: Any
) -> BlurbFill:
    return fill_blurb_cache(corpus, cache, llm, **keywords)  # type: ignore[arg-type]


def fill_one(document: CookbookDocument, cache: BlurbCache, llm: SituatingLLM) -> int:
    return fill_document_blurbs(document, cache, llm, verbose=0)  # type: ignore[arg-type]


def chunk_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def long_document_corpus(directory: Path) -> CookbookCorpus:
    """One document of three chunks, too long to fit its prompt without a served count.

    It is over the bound that needs no count (one byte per token of the
    11,648-token budget), and well under the budget once counted, so the
    fit keeps it whole when the server counts it.
    """
    sections = [f"section {n}\n" + "alpha beta gamma delta\n" * 190 for n in range(3)]
    corpus = load_cookbook_corpus(
        write_corpus(directory, [raw_document("doc_1", UUID_A, *sections)])
    )
    assert len(corpus.documents[0].content.encode()) > 11_648
    return corpus


@pytest.mark.usefixtures("blurb_settings")
class TestFillBlurbCache:
    def test_a_first_fill_generates_every_blurb_in_order(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        llm = SituatingLLM(corpus)
        cache = blurb_cache(tmp_path)

        done = fill(corpus, cache, llm)

        assert llm.asked == ALL_CHUNKS
        assert cache.blurbs() == blurbs_for(corpus)
        assert (done.reused, done.generated, done.empty) == (0, 5, 0)
        # Each is kept under the hash of the chunk text it was written for…
        assert cache.lookup(UUID_C, 0, chunk_sha(SOLVE)) == "Chunk 0 of doc_3."
        # …and was generated under the blurb cap, not the chat one.
        assert set(llm.max_tokens_seen) == {2048}

    def test_a_second_fill_makes_no_llm_call(self, tmp_path: Path, corpus: CookbookCorpus) -> None:
        fill(corpus, blurb_cache(tmp_path), SituatingLLM(corpus))
        # A later run: another cache object on the same file, and a server
        # that has loaded another model since.
        llm = SituatingLLM(corpus, models=["/models/another.gguf"])

        done = fill(corpus, blurb_cache(tmp_path), llm)

        assert done == BlurbFill(reused=5, generated=0, empty=0, generate_seconds=0.0)
        assert llm.prompts == []
        assert llm.counted == []
        assert llm.models_asked == 0

    def test_a_fill_that_fails_partway_resumes_with_exactly_the_missing_blurbs(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        with pytest.raises(RuntimeError, match="llama.cpp went away"):
            fill(corpus, blurb_cache(tmp_path), SituatingLLM(corpus, fail_after=3))
        # What was generated before the failure is on disk.
        assert list(blurb_cache(tmp_path).load()) == [(UUID_A, 0), (UUID_A, 1), (UUID_B, 0)]

        llm = SituatingLLM(corpus)
        cache = blurb_cache(tmp_path)
        done = fill(corpus, cache, llm)

        assert llm.asked == ALL_CHUNKS[3:]
        assert (done.reused, done.generated) == (3, 2)
        assert cache.blurbs() == blurbs_for(corpus)
        # Asked for its model up front and after each blurb it generated: a
        # reused blurb costs no request.
        assert llm.models_asked == 1 + 2

    def test_a_torn_last_line_is_generated_again(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        first = blurb_cache(tmp_path)
        fill(corpus, first, SituatingLLM(corpus))
        first.path.write_bytes(first.path.read_bytes()[:-25])  # the last write, cut short

        llm = SituatingLLM(corpus)
        cache = blurb_cache(tmp_path)
        done = fill(corpus, cache, llm)

        assert llm.asked == ["doc_3_chunk_0"]
        assert (done.reused, done.generated) == (4, 1)
        assert cache.blurbs() == blurbs_for(corpus)
        # The new line did not land on the torn one: the file reads back whole.
        assert blurb_cache(tmp_path).load() == blurbs_for(corpus)

    def test_a_chunk_whose_text_changed_is_generated_again(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        fill(corpus, blurb_cache(tmp_path), SituatingLLM(corpus))
        rewritten = DECODE.replace("todo!()", "base64::decode(input)")
        changed = load_cookbook_corpus(
            write_corpus(
                tmp_path,
                [raw_document("doc_1", UUID_A, HEADER, rewritten), *three_documents()[1:]],
            )
        )

        llm = SituatingLLM(changed, answers={"doc_1_chunk_1": "Decodes base64 input."})
        cache = blurb_cache(tmp_path)
        done = fill(changed, cache, llm)

        # Only the chunk whose own text changed: the header beside it is reused.
        assert llm.asked == ["doc_1_chunk_1"]
        assert f"<chunk>\n{rewritten}\n</chunk>" in llm.prompts[0]
        assert (done.reused, done.generated) == (4, 1)
        assert cache.lookup(UUID_A, 1, chunk_sha(rewritten)) == "Decodes base64 input."
        assert cache.lookup(UUID_A, 1, chunk_sha(DECODE)) is None
        assert cache.blurbs()[(UUID_A, 1)] == "Decodes base64 input."

    def test_an_empty_blurb_is_cached_and_counted_and_never_asked_for_again(
        self, tmp_path: Path, corpus: CookbookCorpus, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Reasoning that ran into the token cap cleans to nothing.
        thinking = SituatingLLM(corpus, answers={"doc_2_chunk_1": "<think>this chunk encodes, so"})
        cache = blurb_cache(tmp_path)

        with caplog.at_level(logging.WARNING, logger="varagity.eval.cookbook"):
            done = fill(corpus, cache, thinking)

        assert (done.reused, done.generated, done.empty) == (0, 5, 1)
        assert cache.blurbs()[(UUID_B, 1)] == ""
        # The one warning that says which chunk it was, and where its line is.
        named = [
            record.getMessage() for record in caplog.records if record.name == cookbook.__name__
        ]
        assert len(named) == 1
        assert named[0].startswith("doc_2_chunk_1 got an empty blurb")
        assert str(cache.path) in named[0]

        caplog.clear()
        llm = SituatingLLM(corpus)
        with caplog.at_level(logging.WARNING, logger="varagity.eval.cookbook"):
            again = fill(corpus, blurb_cache(tmp_path), llm)

        assert llm.prompts == []
        # Still counted, by a run that generated nothing (and so warns of nothing).
        assert again == BlurbFill(reused=5, generated=0, empty=1, generate_seconds=0.0)
        assert [record for record in caplog.records if record.name == cookbook.__name__] == []

    def test_deleting_a_chunks_line_has_that_blurb_alone_generated_again(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        # What the empty-blurb warning says to do, on a line in the middle of the file.
        thinking = SituatingLLM(corpus, answers={"doc_2_chunk_0": "<think>this chunk encodes, so"})
        first = blurb_cache(tmp_path)
        fill(corpus, first, thinking)
        lines = first.path.read_bytes().splitlines(keepends=True)
        [emptied] = [line for line in lines if b'"blurb": ""' in line]
        first.path.write_bytes(b"".join(line for line in lines if line is not emptied))

        llm = SituatingLLM(corpus)
        cache = blurb_cache(tmp_path)
        done = fill(corpus, cache, llm)

        assert llm.asked == ["doc_2_chunk_0"]
        assert (done.reused, done.generated, done.empty) == (4, 1, 0)
        assert cache.blurbs() == blurbs_for(corpus)
        # The new blurb is the file's last line, and the file reads back whole.
        rewritten = first.path.read_bytes().splitlines()
        assert len(rewritten) == len(lines)
        assert json.loads(rewritten[-1])["blurb"] == "Chunk 0 of doc_2."
        assert blurb_cache(tmp_path).load() == blurbs_for(corpus)

    def test_a_cache_written_under_other_settings_is_refused_before_any_llm_call(
        self, tmp_path: Path, corpus: CookbookCorpus, settings_env: Callable[..., None]
    ) -> None:
        written = blurb_cache(tmp_path)
        fill(corpus, written, SituatingLLM(corpus))
        before = written.path.read_bytes()
        settings_env(LLM_TEMPERATURE=0.2)
        llm = SituatingLLM(corpus)

        with pytest.raises(
            ValueError, match=f"delete {re.escape(str(written.path))} to regenerate"
        ) as refused:
            fill(corpus, blurb_cache(tmp_path), llm)

        assert "temperature: 0.6 in the file, 0.2 for this run" in str(refused.value)
        assert llm.prompts == []
        assert llm.models_asked == 0
        assert written.path.read_bytes() == before

    def test_the_server_is_asked_for_its_model_before_the_first_generation_and_after_each(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        llm = SituatingLLM(corpus)
        cache = blurb_cache(tmp_path)
        append = cache.append

        def appending(doc_uuid: str, index: int, *rest: Any) -> None:
            llm.timeline.append(f"append {corpus.by_uuid[doc_uuid].label}_chunk_{index}")
            append(doc_uuid, index, *rest)

        cache.append = appending  # type: ignore[method-assign]

        fill(corpus, cache, llm)

        # Once up front, then once per blurb: after its generation, before its append.
        assert llm.timeline == [
            "served models",
            *(
                event
                for chunk in ALL_CHUNKS
                for event in (f"blurb {chunk}", "served models", f"append {chunk}")
            ),
        ]
        assert llm.models_asked == 1 + len(ALL_CHUNKS)

    def test_a_server_restarted_with_another_model_inside_a_document_stops_the_fill(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        """Its first blurb from the other model is never written, and nothing after it.

        The restart falls between doc_2's two chunks and the client's own
        retries bridge it, so the document's fill never fails: only the
        check after each generation can see it.
        """
        llm = SituatingLLM(corpus, switch_after=3)
        cache = blurb_cache(tmp_path)

        with pytest.raises(RuntimeError) as stopped:
            fill(corpus, cache, llm)

        assert SERVES_OTHER_MODEL in str(stopped.value)
        # The other model wrote doc_2's second blurb, and the fill stopped on it.
        assert llm.asked == ALL_CHUNKS[:4]
        before_the_switch = {
            (UUID_A, 0): "Chunk 0 of doc_1.",
            (UUID_A, 1): "Chunk 1 of doc_1.",
            (UUID_B, 0): "Chunk 0 of doc_2.",
        }
        assert cache.blurbs() == before_the_switch
        assert blurb_cache(tmp_path).load() == before_the_switch
        assert OTHER_MODEL.encode() not in cache.path.read_bytes()

        # With BASE_MODEL loaded again, a later run generates just what is missing.
        again = SituatingLLM(corpus)
        done = fill(corpus, blurb_cache(tmp_path), again)

        assert again.asked == ALL_CHUNKS[3:]
        assert (done.reused, done.generated) == (3, 2)
        assert blurb_cache(tmp_path).load() == blurbs_for(corpus)

    def test_another_served_model_refuses_the_fill_before_any_blurb_is_written(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        llm = SituatingLLM(corpus, models=["/models/another.gguf"])
        cache = blurb_cache(tmp_path)

        with pytest.raises(RuntimeError, match=r"another\.gguf.*BASE_MODEL 'test-llm\.gguf'"):
            fill(corpus, cache, llm)

        assert llm.prompts == []
        assert not cache.path.exists()

    def test_each_document_with_a_missing_blurb_goes_through_the_seam(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        llm = SituatingLLM(corpus)
        cache = blurb_cache(tmp_path)
        fill_one(corpus.documents[1], cache, llm)  # doc_2 has its blurbs already
        seen: list[tuple[str, dict[str, Any]]] = []

        def recording(document: CookbookDocument, *arguments: Any, **keywords: Any) -> int:
            assert arguments == (cache, llm)
            seen.append((document.label, keywords))
            return fill_document_blurbs(document, *arguments, **keywords)

        done = fill(corpus, cache, llm, fill_document=recording, verbose=0)

        # Called the way the Prefect task behind the eval flow is declared.
        assert seen == [("doc_1", {"verbose": 0}), ("doc_3", {"verbose": 0})]
        assert (done.reused, done.generated) == (2, 3)
        assert cache.blurbs() == blurbs_for(corpus)

    def test_generated_counts_what_was_missing_whatever_the_seam_returns(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        """A retried task returns only what its last attempt generated."""

        def returning_nothing(*arguments: Any, **keywords: Any) -> int:
            fill_document_blurbs(*arguments, **keywords)
            return 0

        done = fill(
            corpus, blurb_cache(tmp_path), SituatingLLM(corpus), fill_document=returning_nothing
        )

        assert (done.reused, done.generated) == (0, 5)

    def test_a_seam_that_leaves_a_chunk_without_a_blurb_fails_the_fill(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        with pytest.raises(
            RuntimeError,
            match=r"doc_1: 2 chunk\(s\) still have no blurb in .* \(chunk 0 is the first\)",
        ):
            fill(
                corpus,
                blurb_cache(tmp_path),
                SituatingLLM(corpus),
                fill_document=lambda *arguments, **keywords: 0,
            )

    def test_generate_seconds_is_the_clock_around_the_generating(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        ticks = iter([100.0, 163.456])

        done = fill(corpus, blurb_cache(tmp_path), SituatingLLM(corpus), clock=lambda: next(ticks))

        assert done.generate_seconds == 63.46

        def unread() -> float:
            raise AssertionError("nothing is generated, so nothing is timed")

        again = fill(corpus, blurb_cache(tmp_path), SituatingLLM(corpus), clock=unread)
        assert again.generate_seconds == 0.0


@pytest.mark.usefixtures("blurb_settings")
class TestFillDocumentBlurbs:
    def test_it_situates_each_chunk_in_its_document_and_says_how_many(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        llm = SituatingLLM(corpus)
        cache = blurb_cache(tmp_path)

        assert fill_one(corpus.documents[0], cache, llm) == 2

        assert cache.blurbs() == {
            (UUID_A, 0): "Chunk 0 of doc_1.",
            (UUID_A, 1): "Chunk 1 of doc_1.",
        }
        assert llm.prompts == [
            CONTEXTUAL_PROMPT.format(doc_content=HEADER + DECODE, chunk_content=chunk)
            for chunk in (HEADER, DECODE)
        ]

    def test_a_document_that_has_its_blurbs_costs_nothing(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        llm = SituatingLLM(corpus)
        cache = blurb_cache(tmp_path)
        fill_one(corpus.documents[0], cache, llm)

        assert fill_one(corpus.documents[0], cache, llm) == 0
        assert fill_one(corpus.documents[0], blurb_cache(tmp_path), llm) == 0  # nor on a later run

        assert len(llm.prompts) == 2

    def test_a_call_after_a_failed_one_starts_at_the_first_chunk_still_missing(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        """What a retry of the eval flow's task does."""
        llm = SituatingLLM(corpus, fail_after=1)
        cache = blurb_cache(tmp_path)
        with pytest.raises(RuntimeError, match="llama.cpp went away"):
            fill_one(corpus.documents[0], cache, llm)
        llm.fail_after = None  # the server is back

        assert fill_one(corpus.documents[0], cache, llm) == 1

        # Chunk 0 was generated once, by the attempt that failed after it.
        assert llm.asked == ["doc_1_chunk_0", "doc_1_chunk_1"]
        assert cache.blurbs() == {
            (UUID_A, 0): "Chunk 0 of doc_1.",
            (UUID_A, 1): "Chunk 1 of doc_1.",
        }

    def test_a_blurb_generated_after_a_switch_to_another_model_is_not_appended(
        self, tmp_path: Path, corpus: CookbookCorpus
    ) -> None:
        """The server is checked after each generation: one asked before it would pass here."""
        llm = SituatingLLM(corpus, switch_after=1)  # restarted between doc_1's two chunks
        cache = blurb_cache(tmp_path)

        with pytest.raises(RuntimeError) as stopped:
            fill_one(corpus.documents[0], cache, llm)

        assert SERVES_OTHER_MODEL in str(stopped.value)
        assert llm.timeline == [
            "blurb doc_1_chunk_0",
            "served models",
            "blurb doc_1_chunk_1",
            "served models",
        ]
        # The first blurb is kept, in memory and on disk; the other model's is in neither.
        assert cache.blurbs() == {(UUID_A, 0): "Chunk 0 of doc_1."}
        assert blurb_cache(tmp_path).load() == {(UUID_A, 0): "Chunk 0 of doc_1."}
        assert OTHER_MODEL.encode() not in cache.path.read_bytes()

    def test_a_long_document_is_fitted_once_for_all_of_its_chunks(self, tmp_path: Path) -> None:
        long = long_document_corpus(tmp_path)  # the fit asks the server for a count
        (document,) = long.documents
        llm = SituatingLLM(long)
        cache = blurb_cache(tmp_path)

        assert fill_one(document, cache, llm) == 3

        assert llm.counted == [document.content]  # one served count, three blurbs
        assert all(
            prompt.startswith(f"<document>\n{document.content}\n</document>")
            for prompt in llm.prompts
        )
        # With nothing left to write, the document is not fitted again.
        assert fill_one(document, cache, llm) == 0
        assert len(llm.counted) == 1

    def test_a_document_the_server_cannot_count_gets_no_blurb_until_it_can(
        self, tmp_path: Path
    ) -> None:
        """The fill refuses the byte cut an ingest falls back to, and a retry fills the document.

        Here the byte cut would end partway through the last chunk, and
        every later run would reuse the blurbs written against it.
        """
        long = long_document_corpus(tmp_path)
        (document,) = long.documents
        llm = SituatingLLM(long)
        counting = llm.served
        llm.served = lambda text: None  # /tokenize gave up after the client's retries
        cache = blurb_cache(tmp_path)

        with pytest.raises(RuntimeError, match="no served token count") as refused:
            fill_one(document, cache, llm)

        assert "won't cache blurbs written against a byte-cut preamble" in str(refused.value)
        # Refused at the fit, before any generation: nothing was asked for or written.
        assert llm.counted == [document.content]
        assert llm.prompts == []
        assert llm.models_asked == 0
        assert not cache.path.exists()

        # /tokenize answers again, as the eval flow's task retry may find it.
        llm.served = counting
        assert fill_one(document, cache, llm) == 3

        assert llm.counted == [document.content, document.content]
        assert all(
            prompt.startswith(f"<document>\n{document.content}\n</document>")
            for prompt in llm.prompts
        )
        assert blurb_cache(tmp_path).load() == blurbs_for(long)


class ServingOnly:
    """A server that only says which models it serves."""

    def __init__(self, models: Sequence[str]) -> None:
        self.models = list(models)

    def served_models(self) -> list[str]:
        return list(self.models)


def check_served(models: Sequence[str], base_model: str = BASE_MODEL) -> None:
    check_served_model(ServingOnly(models), base_model)  # type: ignore[arg-type]


class TestCheckServedModel:
    @pytest.mark.parametrize(
        "models",
        [
            [f"/models/{BASE_MODEL}"],
            [BASE_MODEL],
            [f"models/{BASE_MODEL}"],
            ["/models/another.gguf", f"/srv/gguf/{BASE_MODEL}"],
        ],
        ids=["the path compose starts it with", "the bare name", "a relative path", "one of two"],
    )
    def test_an_id_whose_file_name_is_the_base_model_passes(self, models: list[str]) -> None:
        check_served(models)

    @pytest.mark.parametrize(
        "models",
        [
            ["/models/another.gguf"],
            [f"/models/{BASE_MODEL}.part"],
            [f"/models/big-{BASE_MODEL}"],
            [f"/models/{BASE_MODEL.upper()}"],
            [f"/models/{BASE_MODEL}/weights.bin"],
            [],
        ],
        ids=[
            "another file",
            "a longer name",
            "a name ending in it",
            "other case",
            "a folder",
            "none",
        ],
    )
    def test_any_other_file_name_is_refused_naming_both(self, models: list[str]) -> None:
        with pytest.raises(RuntimeError) as refused:
            check_served(models)

        assert f"serves {models}, not BASE_MODEL '{BASE_MODEL}'" in str(refused.value)

    def test_a_base_model_in_a_subfolder_has_to_match_the_ids_last_components(self) -> None:
        check_served(["/models/qwen/q8.gguf"], "qwen/q8.gguf")

        for models in (["/models/other/q8.gguf"], ["q8.gguf"], ["/models/qwen/q8.gguf.part"]):
            with pytest.raises(RuntimeError, match="BASE_MODEL 'qwen/q8.gguf'"):
                check_served(models, "qwen/q8.gguf")

    def test_an_empty_base_model_matches_nothing(self) -> None:
        with pytest.raises(RuntimeError, match="BASE_MODEL ''"):
            check_served(["/models/any.gguf"], "")


# ── the rerank reports ───────────────────────────────────────────────────


@pytest.mark.usefixtures("word_tokenizer")
class TestCountRerankDocsOverCap:
    """Counted in words: one token each under ``word_tokenizer``.

    ``HEADER``, ``DECODE`` and ``ENCODE`` are 8 words and ``SOLVE`` is 4. A
    blurb from :func:`blurbs_for` is 4 more and the ``Context:`` label 1, so
    a rerank document with its blurb is 13 words, or 9 for ``SOLVE``.
    """

    @pytest.mark.parametrize(
        ("cap", "content_only", "content_and_blurb"),
        [(13, 0, 0), (12, 0, 4), (9, 0, 4), (8, 0, 5), (7, 4, 5), (3, 5, 5)],
    )
    def test_a_document_is_over_when_the_cap_cuts_it(
        self, corpus: CookbookCorpus, cap: int, content_only: int, content_and_blurb: int
    ) -> None:
        counted = count_rerank_docs_over_cap(corpus, blurbs_for(corpus), max_tokens=cap)

        assert counted == {"content_only": content_only, "content_and_blurb": content_and_blurb}

    def test_an_empty_blurb_is_no_blurb_as_in_the_index(self, corpus: CookbookCorpus) -> None:
        blurbs = blurbs_for(corpus)
        blurbs[(UUID_A, 1)] = ""

        counted = count_rerank_docs_over_cap(corpus, blurbs, max_tokens=12)

        # doc_1's second chunk is judged on its 8 words alone.
        assert counted == {"content_only": 0, "content_and_blurb": 3}

    def test_a_chunk_without_a_blurb_fails_the_count(self, corpus: CookbookCorpus) -> None:
        blurbs = blurbs_for(corpus)
        del blurbs[(UUID_C, 0)]

        with pytest.raises(KeyError):
            count_rerank_docs_over_cap(corpus, blurbs, max_tokens=12)


class TestCountRerankDocsOverCapInCharacters:
    """Without the reranker's tokenizer the cap counts characters, and so does this."""

    def test_the_count_is_in_characters(self, corpus: CookbookCorpus) -> None:
        assert len(HEADER) > len(DECODE) == len(ENCODE) > len(SOLVE)

        counted = count_rerank_docs_over_cap(corpus, blurbs_for(corpus), max_tokens=len(HEADER) - 1)

        # The header sits in two documents; every blurb pushes its document over.
        assert counted == {"content_only": 2, "content_and_blurb": 5}

    def test_nothing_this_small_is_over_the_shipped_cap(self, corpus: CookbookCorpus) -> None:
        counted = count_rerank_docs_over_cap(corpus, blurbs_for(corpus), max_tokens=768)

        assert counted == {"content_only": 0, "content_and_blurb": 0}


class TestCompareRerankInputs:
    def test_each_question_goes_to_the_row_with_more_golden_chunks_in_its_top_ten(self) -> None:
        ranks = {
            RERANK_WITH_BLURB_CONFIG: [
                {"a": 1},  # found only with the blurb
                {"a": 11},  # found only without it
                {"a": 3, "b": 12},  # one of two, against both
                {"a": None},  # found by neither
                {"a": 10},  # found by both: where in the top ten is no difference
                {"a": 2, "b": None},  # one of two each, though not the same one
            ],
            RERANK_CONTENT_ONLY_CONFIG: [
                {"a": 11},
                {"a": 2},
                {"a": 4, "b": 9},
                {"a": None},
                {"a": 1},
                {"a": 20, "b": 5},
            ],
            "semantic_contextual": [{"a": 1}] * 6,  # other configs are not read
        }

        assert compare_rerank_inputs(ranks) == {
            "k": 10,
            "content_and_blurb_better": 1,
            "content_only_better": 2,
            "tied": 3,
        }

    def test_the_depth_is_inclusive_and_can_be_another(self) -> None:
        ranks = {RERANK_WITH_BLURB_CONFIG: [{"a": 5}], RERANK_CONTENT_ONLY_CONFIG: [{"a": 6}]}

        assert compare_rerank_inputs(ranks, k=6)["tied"] == 1
        assert compare_rerank_inputs(ranks, k=5) == {
            "k": 5,
            "content_and_blurb_better": 1,
            "content_only_better": 0,
            "tied": 0,
        }

    def test_both_configs_have_to_be_there(self) -> None:
        with pytest.raises(KeyError, match=RERANK_CONTENT_ONLY_CONFIG):
            compare_rerank_inputs({RERANK_WITH_BLURB_CONFIG: [{"a": 1}]})

    def test_the_configs_have_to_cover_the_same_questions(self) -> None:
        with pytest.raises(ValueError):
            compare_rerank_inputs(
                {
                    RERANK_WITH_BLURB_CONFIG: [{"a": 1}, {"a": 1}],
                    RERANK_CONTENT_ONLY_CONFIG: [{"a": 1}],
                }
            )

    def test_the_two_configs_are_the_strategy_tables_rerank_rows_on_the_contextual_index(
        self,
    ) -> None:
        """The keys are spelled out in ``cookbook.py``; this holds them to the table."""
        rows = {row.key: row for row in STRATEGIES}
        contextual = INDEXES[1]
        assert contextual.contextualize
        with_blurb, content_only = rows["hybrid_rerank"], rows["hybrid_rerank_content_only"]

        assert config_key(with_blurb, contextual) == RERANK_WITH_BLURB_CONFIG
        assert config_key(content_only, contextual) == RERANK_CONTENT_ONLY_CONFIG
        # Both are rows this eval measures, on that index.
        for row in (with_blurb, content_only):
            assert row in NO_LLM_PER_QUERY
            assert contextual.key in row.indexes


# ── run_cookbook_eval, over fakes ────────────────────────────────────────

# (the question, its golden pairs)
QUESTIONS: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] = (
    ("Under which license is the decoder?", ((UUID_A, 0),)),
    ("What do decode and encode take?", ((UUID_A, 1), (UUID_B, 1))),
    ("How is the cipher solved?", ((UUID_C, 0),)),
)

HUNG = (
    "no rerank response in 120 s — infinity's rerank worker may have stopped (GPU OOM); "
    "restart infinity-embeddings"
)


class InOrderRerank:
    """Stand-in for the rerank client: keeps its documents' order, on the timeline."""

    def __init__(self, timeline: list[str], *, hung: bool) -> None:
        self.timeline = timeline
        self.hung = hung
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
        verbose: int | None = None,
    ) -> list[RerankResult]:
        self.timeline.append("rerank")
        self.calls.append((query, list(documents)))
        if self.hung:
            raise RuntimeError(HUNG)
        return [
            RerankResult(index=index, relevance_score=1.0 - index / 100)
            for index in range(len(documents))
        ]


class Harness:
    """``run_cookbook_eval`` over the three-document dataset, with every service faked.

    Every search returns all five chunks, so every strategy finds every
    golden chunk at every depth: what the tests read is the shape of the
    run, not its scores.

    A second harness on the same ``tmp_path`` is a later run: new stores and
    new model clients over the same dataset folder, and so over the blurb
    cache the first one left there.
    """

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        hung_reranker: bool = False,
        **llm_options: Any,
    ) -> None:
        self.cookbook_dir = tmp_path / "cookbook"
        self.cookbook_dir.mkdir(exist_ok=True)
        self.results_dir = tmp_path / "results"
        corpus_path = write_corpus(self.cookbook_dir, three_documents())
        write_golden(self.cookbook_dir, *(golden_row(query, *pairs) for query, pairs in QUESTIONS))
        self.corpus = load_cookbook_corpus(corpus_path)

        self.timeline: list[str] = []
        self.store = TimelineStore(self.timeline)
        self.bm25 = TimelineBM25(self.timeline)
        self.embeddings = BothModesEmbeddings()
        self.rerank = InOrderRerank(self.timeline, hung=hung_reranker)
        self.llm = SituatingLLM(self.corpus, timeline=self.timeline, **llm_options)
        self.requested: list[str] = []
        models = {"embedding": self.embeddings, "rerank": self.rerank, "default": self.llm}

        def fake_get_model(model_type: str) -> Any:
            self.requested.append(model_type)
            return models[model_type]

        @contextmanager
        def fake_ephemeral_stores() -> Iterator[EphemeralStores]:
            self.timeline.append("stores open")
            yield EphemeralStores(
                store=self.store,  # type: ignore[arg-type]
                bm25=self.bm25,  # type: ignore[arg-type]
                pg_conninfo="",
                es_url="",
            )
            self.timeline.append("stores closed")

        monkeypatch.setattr(cookbook, "ephemeral_stores", fake_ephemeral_stores)
        monkeypatch.setattr(cookbook, "get_model", fake_get_model)

    @property
    def cache_path(self) -> Path:
        """Where the run keeps its blurbs: named for the LLM and the prompt."""
        prompt_sha256 = hashlib.sha256(CONTEXTUAL_PROMPT.encode()).hexdigest()
        return self.cookbook_dir / "blurbs" / f"{BASE_MODEL}.{prompt_sha256[:8]}.jsonl"

    def run(self, **overrides: Any) -> dict[str, Any]:
        return run_cookbook_eval(
            cookbook_dir=self.cookbook_dir, results_dir=self.results_dir, verbose=0, **overrides
        )


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blurb_settings: None) -> Harness:
    return Harness(tmp_path, monkeypatch)


# The eight configs of a run, in report order: the six, then BM25 and the
# content-only rerank on the contextual index.
CONFIGS = [
    "semantic_noncontextual",
    "hybrid_noncontextual",
    "hybrid_rerank_noncontextual",
    "semantic_contextual",
    "bm25_contextual",
    "hybrid_contextual",
    "hybrid_rerank_contextual",
    "hybrid_rerank_content_only_contextual",
]


@pytest.mark.usefixtures("blurb_settings")
class TestRunCookbookEval:
    def test_the_document_describes_the_dataset_and_the_run(self, harness: Harness) -> None:
        document = harness.run()

        assert document["kind"] == "cookbook_retrieval"
        assert document["corpus"] == str(harness.cookbook_dir)
        assert document["golden_path"] == str(harness.cookbook_dir / GOLDEN_FILE)
        assert document["dataset"] == {
            "repo": "anthropics/claude-cookbooks",
            "commit": "ed9b068",
            "documents": 3,
            "chunks": 5,
        }
        assert document["n_queries"] == len(QUESTIONS)
        assert document["k_values"] == list(K_VALUES)
        assert document["embedding_model"] == "test-embedder"
        assert document["rerank_model"] == "test-reranker"
        assert document["chat_model"] == BASE_MODEL
        assert document["pinned_settings"] == PINNED_EVAL_SETTINGS
        assert document["chunks_ingested"] == 5
        assert list(document["ingest_seconds"]) == ["noncontextual", "contextual"]

    def test_it_measures_the_rows_without_an_llm_on_both_indexes(self, harness: Harness) -> None:
        document = harness.run()

        assert document["indexes"] == [
            {"key": "noncontextual", "label": "non-contextual index"},
            {"key": "contextual", "label": "contextual index"},
        ]
        measured = [
            (row, index)
            for index in INDEXES
            for row in NO_LLM_PER_QUERY
            if index.key in row.indexes
        ]
        assert list(document["configs"]) == [config_key(row, index) for row, index in measured]
        assert list(document["configs"]) == CONFIGS
        found = {str(k): 1.0 for k in K_VALUES}
        for row, index in measured:
            key = config_key(row, index)
            config = document["configs"][key]
            assert (config["label"], config["index"], config["six"]) == (
                row.label,
                index.key,
                row.six,
            ), key
            assert isinstance(config["seconds"], float) and config["seconds"] >= 0, key
            # The real retrievers ran over the ingested chunks and found the golden ones.
            assert config["recall"] == config["pass"] == found, key
        # The six Contextual Retrieval strategies, and the two rows beside them.
        assert [key for key in CONFIGS if document["configs"][key]["six"]] == [
            "semantic_noncontextual",
            "hybrid_noncontextual",
            "hybrid_rerank_noncontextual",
            "semantic_contextual",
            "hybrid_contextual",
            "hybrid_rerank_contextual",
        ]

    def test_each_question_pairs_its_golden_ids_with_the_datasets_labels(
        self, harness: Harness
    ) -> None:
        document = harness.run()

        doc_1, doc_2, doc_3 = (doc_id_of(raw) for raw in three_documents())
        assert [
            (query["query"], query["golden"], query["golden_labels"])
            for query in document["per_query"]
        ] == [
            ("Under which license is the decoder?", [f"{doc_1}::0"], ["doc_1_chunk_0"]),
            (
                "What do decode and encode take?",
                [f"{doc_1}::1", f"{doc_2}::1"],
                ["doc_1_chunk_1", "doc_2_chunk_1"],
            ),
            ("How is the cipher solved?", [f"{doc_3}::0"], ["doc_3_chunk_0"]),
        ]
        for query in document["per_query"]:
            assert list(query["golden_ranks"]) == list(document["configs"])
            for ranks in query["golden_ranks"].values():
                assert list(ranks) == query["golden"]
                assert all(isinstance(rank, int) for rank in ranks.values())

    def test_the_golden_license_header_is_listed_as_ambiguous(self, harness: Harness) -> None:
        document = harness.run()

        # doc_2 opens with the same header; a hit on its copy scores as a miss.
        assert document["ambiguous_golden"] == ["doc_1_chunk_0"]

    def test_the_reranker_is_asked_then_the_blurbs_are_filled_before_the_stores_open(
        self, harness: Harness
    ) -> None:
        harness.run()

        assert harness.timeline[: 4 + 2 * len(ALL_CHUNKS)] == [
            "rerank",
            "served models",
            *(event for chunk in ALL_CHUNKS for event in (f"blurb {chunk}", "served models")),
            "stores open",
            "create index",
        ]
        assert harness.rerank.calls[0] == ("ping", ["pong"])
        assert harness.timeline[-1] == "stores closed"
        # Every blurb was written before the stores opened, and none after.
        assert len(harness.llm.prompts) == 5

    def test_a_reranker_that_stopped_answering_fails_the_run_before_any_blurb_or_store(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        hung = Harness(tmp_path, monkeypatch, hung_reranker=True)

        with pytest.raises(RuntimeError, match="restart infinity-embeddings"):
            hung.run()

        assert hung.timeline == ["rerank"]
        assert hung.rerank.calls == [("ping", ["pong"])]
        assert hung.llm.prompts == []
        assert not hung.cache_path.exists()
        assert not hung.results_dir.exists()

    def test_another_served_model_fails_the_run_before_any_blurb_or_store(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        other = Harness(tmp_path, monkeypatch, models=["/models/another.gguf"])

        with pytest.raises(RuntimeError, match=r"another\.gguf.*BASE_MODEL 'test-llm\.gguf'"):
            other.run()

        assert other.timeline == ["rerank", "served models"]
        assert not other.cache_path.exists()
        assert not other.results_dir.exists()

    def test_a_server_restarted_with_another_model_mid_fill_fails_the_run_before_any_store(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No results document names BASE_MODEL for blurbs that another model wrote."""
        switched = Harness(tmp_path, monkeypatch, switch_after=1)

        with pytest.raises(RuntimeError, match=re.escape(SERVES_OTHER_MODEL)):
            switched.run()

        assert "stores open" not in switched.timeline
        assert blurb_cache(switched.cache_path.parent).load() == {(UUID_A, 0): "Chunk 0 of doc_1."}
        assert not switched.results_dir.exists()

    def test_the_document_reports_the_fill(self, harness: Harness) -> None:
        document = harness.run()

        blurbs = document["blurbs"]
        assert list(blurbs) == ["cache", "reused", "generated", "empty", "generate_seconds"]
        assert blurbs["cache"] == str(harness.cache_path)
        assert (blurbs["reused"], blurbs["generated"], blurbs["empty"]) == (0, 5, 0)
        assert isinstance(blurbs["generate_seconds"], float) and blurbs["generate_seconds"] >= 0
        # The file it names holds the header and a line per chunk.
        assert len(harness.cache_path.read_bytes().splitlines()) == 6

    def test_a_second_run_reuses_the_blurbs_and_calls_no_llm(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Harness
    ) -> None:
        first = harness.run()
        # A later run, against a server that has loaded another model since.
        later = Harness(tmp_path, monkeypatch, models=["/models/another.gguf"])

        second = later.run()

        assert later.llm.prompts == []
        assert later.llm.models_asked == 0
        assert later.timeline[:2] == ["rerank", "stores open"]
        assert second["blurbs"] == {
            "cache": str(harness.cache_path),
            "reused": 5,
            "generated": 0,
            "empty": 0,
            "generate_seconds": 0.0,
        }
        # The same blurbs go into the contextual index, so the same texts are embedded.
        assert later.embeddings.passages == harness.embeddings.passages
        assert [record.context for record in later.store.records] == list(
            blurbs_for(harness.corpus).values()
        )
        assert second["configs"].keys() == first["configs"].keys()

    def test_a_cache_written_under_other_settings_fails_the_run_before_the_stores_open(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        harness: Harness,
        settings_env: Callable[..., None],
    ) -> None:
        harness.run()
        settings_env(CONTEXTUALIZE_MAX_TOKENS=1024)
        later = Harness(tmp_path, monkeypatch)

        with pytest.raises(ValueError, match="to regenerate") as refused:
            later.run()

        assert "contextualize_max_tokens: 2048 in the file, 1024 for this run" in str(refused.value)
        assert later.timeline == ["rerank"]
        assert later.llm.prompts == []

    def test_an_empty_blurb_is_reported_and_its_chunk_goes_in_bare(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        thinking = Harness(tmp_path, monkeypatch, answers={"doc_3_chunk_0": "<think>it reverses"})

        document = thinking.run()

        assert document["blurbs"]["empty"] == 1
        assert document["blurbs"]["generated"] == 5
        solve = thinking.store.records[-1]
        assert (solve.content, solve.context, solve.contextualized_content) == (SOLVE, None, SOLVE)
        assert all(record.context for record in thinking.store.records[:-1])

    def test_a_malformed_answer_key_fails_before_the_reranker_is_asked(
        self, harness: Harness
    ) -> None:
        write_golden(harness.cookbook_dir, golden_row("q", ("d" * 64, 0)))

        with pytest.raises(ValueError, match=r"evaluation_set\.jsonl:1: golden chunk names"):
            harness.run()

        assert harness.timeline == []
        assert harness.requested == []

    def test_the_bare_index_is_built_first_then_replaced_by_the_one_with_blurbs(
        self, harness: Harness
    ) -> None:
        harness.run()

        doc_ids = [document.doc_id for document in harness.corpus.documents]
        writes = [event for event in harness.timeline if "delete" in event or "store " in event]
        # The first index only writes. The second deletes each document, from
        # BM25 then Postgres, before writing it again.
        assert writes == [
            *(f"postgres store {doc_id}" for doc_id in doc_ids),
            *(
                event
                for doc_id in doc_ids
                for event in (
                    f"bm25 delete {doc_id}",
                    f"postgres delete {doc_id}",
                    f"postgres store {doc_id}",
                )
            ),
        ]
        # What the stores hold at the end is the contextual index, each chunk once.
        blurbs = blurbs_for(harness.corpus)
        assert [record.context for record in harness.store.records] == list(blurbs.values())
        assert harness.bm25.indexed == harness.store.records
        assert harness.embeddings.passages == [
            [HEADER, DECODE],
            [HEADER, ENCODE],
            [SOLVE],
            [f"Chunk 0 of doc_1.\n\n{HEADER}", f"Chunk 1 of doc_1.\n\n{DECODE}"],
            [f"Chunk 0 of doc_2.\n\n{HEADER}", f"Chunk 1 of doc_2.\n\n{ENCODE}"],
            [f"Chunk 0 of doc_3.\n\n{SOLVE}"],
        ]
        assert harness.requested == ["embedding", "rerank", "default"]

    def test_each_index_is_analyzed_after_its_writes_and_before_its_questions(
        self, harness: Harness
    ) -> None:
        """A table never analyzed can be searched through the HNSW index, approximately."""
        harness.run()

        opened = harness.timeline.index("stores open")
        closed = harness.timeline.index("stores closed")
        reads = {"postgres search", "postgres fetch", "rerank"}
        kinds = [
            "analyze" if event == "analyze" else "read" if event in reads else "write"
            for event in harness.timeline[opened + 1 : closed]
        ]
        # Runs collapse into one: each index is written, analyzed, and only then questioned.
        assert [kind for kind, _ in groupby(kinds)] == ["write", "analyze", "read"] * len(INDEXES)

    def test_the_stage_seam_reaches_both_ingests(self, harness: Harness) -> None:
        staged: list[str] = []

        def embed(texts: list[str], **keywords: Any) -> list[list[float]]:
            staged.append("embed")
            return embed_chunks(texts, **keywords)

        def store(records: list[ChunkRecord], vectors: list[list[float]], **keywords: Any) -> None:
            staged.append("store")
            store_chunks(records, vectors, **keywords)

        harness.run(stages=IngestStages(embed=embed, store=store))

        assert staged == ["embed", "store"] * 6

    def test_the_fill_seam_reaches_the_fill(self, harness: Harness) -> None:
        filled: list[tuple[str, dict[str, Any]]] = []

        def fill_document(document: CookbookDocument, *arguments: Any, **keywords: Any) -> int:
            filled.append((document.label, keywords))
            return fill_document_blurbs(document, *arguments, **keywords)

        document = harness.run(fill_document=fill_document)

        assert filled == [(label, {"verbose": 0}) for label in ("doc_1", "doc_2", "doc_3")]
        assert document["blurbs"]["generated"] == 5

    def test_an_ingest_that_lost_a_golden_chunk_fails_the_answer_key_check(
        self, harness: Harness
    ) -> None:
        """The key is held against what the stores hold before anything is scored."""

        def losing_doc_3(
            records: list[ChunkRecord], vectors: list[list[float]], **keywords: Any
        ) -> None:
            if records[0].file_name != "doc_3":
                store_chunks(records, vectors, **keywords)

        with pytest.raises(
            ValueError, match=r"1 golden ref\(s\) don't exist in the ingested store"
        ):
            harness.run(stages=IngestStages(store=losing_doc_3))

        # No question was asked of any retriever, and no file was written.
        assert harness.embeddings.queries == []
        assert harness.rerank.calls == [("ping", ["pong"])]
        assert not harness.results_dir.exists()

    def test_the_questions_are_asked_once_per_config(self, harness: Harness) -> None:
        harness.run()

        questions = [query for query, _ in QUESTIONS]
        # One query encoding per question for each config but BM25's, which embeds nothing.
        assert harness.embeddings.queries == questions * 7
        # After the ping, one rerank per question for each of the three rerank configs.
        reranks = harness.rerank.calls[1:]
        assert [query for query, _ in reranks] == questions * 3
        bare = [HEADER, DECODE, HEADER, ENCODE, SOLVE]
        with_blurbs = [
            f"{content}\n\nContext: {blurb}"
            for content, blurb in zip(bare, blurbs_for(harness.corpus).values(), strict=True)
        ]
        # On the non-contextual index there is no blurb to append. On the
        # contextual one the reranker reads content + blurb, then content alone.
        assert [documents for _, documents in reranks] == [bare] * 3 + [with_blurbs] * 3 + [
            bare
        ] * 3

    def test_the_two_rerank_inputs_are_compared_question_by_question(
        self, harness: Harness
    ) -> None:
        document = harness.run()

        # Every search finds every chunk here, so the two rows tie on every question.
        assert document["rerank_input"] == {
            "k": 10,
            "content_and_blurb_better": 0,
            "content_only_better": 0,
            "tied": len(QUESTIONS),
        }

    def test_without_the_rerankers_tokenizer_the_cap_is_reported_in_characters(
        self, harness: Harness
    ) -> None:
        document = harness.run()

        assert document["rerank_max_doc_tokens"] == 768
        assert document["rerank_max_query_tokens"] == 256
        assert document["rerank_cap_counted_in"] == "chars"
        assert document["rerank_docs_over_cap"] == {"content_only": 0, "content_and_blurb": 0}

    @pytest.mark.usefixtures("word_tokenizer")
    def test_the_rerank_documents_over_the_cap_are_counted_in_its_tokens(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The eval's own cap, not the host's: 12 words, under this tokenizer.
        monkeypatch.setitem(PINNED_EVAL_SETTINGS, "RERANK_MAX_DOC_TOKENS", "12")

        document = harness.run()

        assert document["rerank_max_doc_tokens"] == 12
        assert document["rerank_cap_counted_in"] == "tokens"
        # An 8-word chunk with its label and 4-word blurb is 13 words; doc_3's is 9.
        assert document["rerank_docs_over_cap"] == {"content_only": 0, "content_and_blurb": 4}
        # And the reranker was sent exactly those documents, cut to the cap.
        contextual_reranks = harness.rerank.calls[1 + len(QUESTIONS) :][: len(QUESTIONS)]
        for _, documents in contextual_reranks:
            assert [len(text.split()) for text in documents] == [12, 12, 12, 12, 9]

    @pytest.mark.usefixtures("word_tokenizer")
    def test_caps_lowered_on_the_host_reach_neither_the_count_nor_the_reranker(
        self, harness: Harness, settings_env: Callable[..., None]
    ) -> None:
        """As after an OOM: five words would cut most rerank documents here, two every question."""
        settings_env(RERANK_MAX_DOC_TOKENS=5, RERANK_MAX_QUERY_TOKENS=2)

        document = harness.run()

        assert (document["rerank_max_doc_tokens"], document["rerank_max_query_tokens"]) == (
            768,
            256,
        )
        assert document["pinned_settings"]["RERANK_MAX_DOC_TOKENS"] == "768"
        assert document["pinned_settings"]["RERANK_MAX_QUERY_TOKENS"] == "256"
        assert document["rerank_cap_counted_in"] == "tokens"
        assert document["rerank_docs_over_cap"] == {"content_only": 0, "content_and_blurb": 0}
        # Every rerank row read its documents whole: 8 words a chunk and 4 for
        # doc_3's, or 13 and 9 with the label and blurb.
        bare, with_blurbs = [8, 8, 8, 8, 4], [13, 13, 13, 13, 9]
        assert [
            [len(text.split()) for text in documents] for _, documents in harness.rerank.calls[1:]
        ] == [bare] * len(QUESTIONS) + [with_blurbs] * len(QUESTIONS) + [bare] * len(QUESTIONS)
        # And every question whole, for each of the three rerank rows.
        questions = [question for question, _ in QUESTIONS]
        assert [query for query, _ in harness.rerank.calls[1:]] == questions * 3

    def test_a_cap_unit_that_changes_mid_run_is_recorded_as_mixed(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The reranker's tokenizer loaded partway through the rerank rows."""
        readings = iter(["chars", "tokens"])

        def read_cap_unit() -> str:
            harness.timeline.append("cap unit")
            return next(readings)

        count_over_cap = cookbook.count_rerank_docs_over_cap

        def count_on_the_timeline(*args: Any, **kwargs: Any) -> dict[str, int]:
            harness.timeline.append("over-cap count")
            return count_over_cap(*args, **kwargs)

        monkeypatch.setattr(evaluate, "rerank_cap_unit", read_cap_unit)
        monkeypatch.setattr(cookbook, "count_rerank_docs_over_cap", count_on_the_timeline)

        document = harness.run()

        assert document["rerank_cap_counted_in"] == "mixed"
        # Read before the over-cap count it labels and the first rerank row,
        # then again after the last row.
        marks = {"rerank", "cap unit", "over-cap count", "stores open", "stores closed"}
        assert [event for event in harness.timeline if event in marks] == [
            "rerank",  # the ping
            "cap unit",
            "over-cap count",
            "stores open",
            *["rerank"] * (3 * len(QUESTIONS)),
            "cap unit",
            "stores closed",
        ]

    def test_the_document_is_written_as_it_is_returned(self, harness: Harness) -> None:
        document = harness.run()

        path = Path(document["results_path"])
        assert path.parent == harness.results_dir
        assert path.name.endswith("-cookbook.json")
        written = json.loads(path.read_text(encoding="utf-8"))
        assert written == {key: value for key, value in document.items() if key != "results_path"}

    def test_invalid_verbose_raises_before_anything_is_read(self, harness: Harness) -> None:
        with pytest.raises(ValueError, match="verbose"):
            run_cookbook_eval(cookbook_dir=harness.cookbook_dir / "missing", verbose=9)
        assert harness.requested == []
