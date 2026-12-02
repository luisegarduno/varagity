"""Unit tests for the cookbook retrieval eval (``varagity.eval.cookbook``).

The loader and the answer key run over small JSON and JSONL files in
``tmp_path``, with every id recomputed through the real ``derive_doc_id``.
The vendored dataset is then pinned as shipped: its checksums, its counts,
and the properties the identity mapping leans on. ``ingest_prechunked`` runs
over the loader's store fakes, on one shared timeline so the order of its
writes is exact. Last, ``run_cookbook_eval`` runs end to end over faked
stores and model clients: the live run needs Docker and the GPU services,
and ``tests/integration/test_cookbook_eval.py`` covers the real stores.
"""

import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tests.unit.test_hyde import FakeEmbeddings as BothModesEmbeddings
from tests.unit.test_loader import FakeBM25, FakeEmbeddings, FakeStore
from varagity.eval import cookbook
from varagity.eval.containers import EphemeralStores
from varagity.eval.cookbook import (
    COOKBOOK_DIR,
    CORPUS_FILE,
    GOLDEN_FILE,
    CookbookChunk,
    CookbookCorpus,
    ambiguous_golden,
    ingest_prechunked,
    load_cookbook_corpus,
    load_cookbook_golden,
    run_cookbook_eval,
)
from varagity.eval.datasets import ResolvedGoldenEntry
from varagity.eval.evaluate import K_VALUES, PINNED_EVAL_SETTINGS
from varagity.eval.strategies import NO_LLM_PER_QUERY, NONCONTEXTUAL_INDEX, config_key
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

    Every search returns what was stored, in the order it was stored.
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

    def search(
        self, query_vector: list[float], k: int, verbose: int | None = None
    ) -> list[RetrievedChunk]:
        ranked = [_retrieved(record, 1.0 - rank / 100) for rank, record in enumerate(self.records)]
        return ranked[:k]

    def fetch_by_identity(
        self, keys: list[tuple[str, int]]
    ) -> dict[tuple[str, int], RetrievedChunk]:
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
    """

    def __init__(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, hung_reranker: bool = False
    ) -> None:
        self.cookbook_dir = tmp_path / "cookbook"
        self.cookbook_dir.mkdir()
        self.results_dir = tmp_path / "results"
        write_corpus(self.cookbook_dir, three_documents())
        write_golden(self.cookbook_dir, *(golden_row(query, *pairs) for query, pairs in QUESTIONS))

        self.timeline: list[str] = []
        self.store = TimelineStore(self.timeline)
        self.bm25 = TimelineBM25(self.timeline)
        self.embeddings = BothModesEmbeddings()
        self.rerank = InOrderRerank(self.timeline, hung=hung_reranker)
        self.requested: list[str] = []
        models = {"embedding": self.embeddings, "rerank": self.rerank}

        def fake_get_model(model_type: str) -> Any:
            self.requested.append(model_type)
            return models[model_type]  # a KeyError for "default": this run has no LLM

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

    def run(self, **overrides: Any) -> dict[str, Any]:
        return run_cookbook_eval(
            cookbook_dir=self.cookbook_dir, results_dir=self.results_dir, verbose=0, **overrides
        )


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_names: None) -> Harness:
    return Harness(tmp_path, monkeypatch)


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
        assert document["pinned_settings"] == PINNED_EVAL_SETTINGS
        assert document["chunks_ingested"] == 5
        assert list(document["ingest_seconds"]) == ["noncontextual"]

    def test_it_measures_the_rows_without_an_llm_on_the_non_contextual_index(
        self, harness: Harness
    ) -> None:
        document = harness.run()

        assert document["indexes"] == [{"key": "noncontextual", "label": "non-contextual index"}]
        rows = [row for row in NO_LLM_PER_QUERY if NONCONTEXTUAL_INDEX.key in row.indexes]
        assert list(document["configs"]) == [config_key(row, NONCONTEXTUAL_INDEX) for row in rows]
        # Today those are the three of the six that need no blurbs.
        assert list(document["configs"]) == [
            "semantic_noncontextual",
            "hybrid_noncontextual",
            "hybrid_rerank_noncontextual",
        ]
        found = {str(k): 1.0 for k in K_VALUES}
        for row in rows:
            config = document["configs"][config_key(row, NONCONTEXTUAL_INDEX)]
            assert (config["label"], config["index"], config["six"]) == (
                row.label,
                "noncontextual",
                row.six,
            ), row.key
            assert isinstance(config["seconds"], float) and config["seconds"] >= 0, row.key
            # The real retrievers ran over the ingested chunks and found the golden ones.
            assert config["recall"] == config["pass"] == found, row.key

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

    def test_the_reranker_is_asked_once_before_the_stores_open(self, harness: Harness) -> None:
        harness.run()

        assert harness.timeline[:3] == ["rerank", "stores open", "create index"]
        assert harness.rerank.calls[0] == ("ping", ["pong"])
        assert harness.timeline[-1] == "stores closed"

    def test_a_reranker_that_stopped_answering_fails_the_run_before_any_store_opens(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_names: None
    ) -> None:
        hung = Harness(tmp_path, monkeypatch, hung_reranker=True)

        with pytest.raises(RuntimeError, match="restart infinity-embeddings"):
            hung.run()

        assert hung.timeline == ["rerank"]
        assert hung.rerank.calls == [("ping", ["pong"])]
        assert not hung.results_dir.exists()

    def test_a_malformed_answer_key_fails_before_the_reranker_is_asked(
        self, harness: Harness
    ) -> None:
        write_golden(harness.cookbook_dir, golden_row("q", ("d" * 64, 0)))

        with pytest.raises(ValueError, match=r"evaluation_set\.jsonl:1: golden chunk names"):
            harness.run()

        assert harness.timeline == []
        assert harness.requested == []

    def test_one_bare_ingest_and_no_llm(self, harness: Harness) -> None:
        harness.run()

        # One index: nothing is deleted, and nothing is written twice.
        assert not [event for event in harness.timeline if "delete" in event]
        assert len([event for event in harness.timeline if "postgres store" in event]) == 3
        assert len(harness.store.records) == 5
        assert all(record.context is None for record in harness.store.records)
        assert harness.embeddings.passages == [[HEADER, DECODE], [HEADER, ENCODE], [SOLVE]]
        # Only the embeddings service and the reranker are resolved.
        assert harness.requested == ["embedding", "rerank"]

    def test_the_stage_seam_reaches_the_ingest(self, harness: Harness) -> None:
        staged: list[str] = []

        def embed(texts: list[str], **keywords: Any) -> list[list[float]]:
            staged.append("embed")
            return embed_chunks(texts, **keywords)

        def store(records: list[ChunkRecord], vectors: list[list[float]], **keywords: Any) -> None:
            staged.append("store")
            store_chunks(records, vectors, **keywords)

        harness.run(stages=IngestStages(embed=embed, store=store))

        assert staged == ["embed", "store"] * 3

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

    def test_the_questions_are_asked_once_per_strategy(self, harness: Harness) -> None:
        harness.run()

        questions = [query for query, _ in QUESTIONS]
        # One query encoding per question for each of the three strategies…
        assert harness.embeddings.queries == questions * 3
        # …and, after the ping, one rerank per question for the rerank row,
        # over the chunks as they are (there is no blurb to append).
        assert [query for query, _ in harness.rerank.calls[1:]] == questions
        assert all(
            documents == [HEADER, DECODE, HEADER, ENCODE, SOLVE]
            for _, documents in harness.rerank.calls[1:]
        )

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
