"""The cookbook retrieval eval: the strategy table on Anthropic's dataset.

``eval cookbook`` measures retrieval on the evaluation dataset of
Anthropic's Contextual Retrieval cookbook, vendored byte-identical under
``data/eval/cookbook`` (its ``README.md`` records the source commit, the
checksums and the licenses). The dataset is two files:

- ``codebase_chunks.json`` — source files from open-source projects, each
  **already split into chunks**;
- ``evaluation_set.jsonl`` — questions, each with the chunks that answer
  it: the answer key.

The fixtures matrix (:mod:`varagity.eval.evaluate`) runs over a corpus of
fewer chunks than its deepest cut, so its recall@20 retrieves the whole
store. This dataset holds hundreds of chunks, and its answer key is public.

**Identity.** A document's ``doc_id`` comes from the production recipe
(:func:`~varagity.stores.records.derive_doc_id`) over the dataset's own
document uuid and the hash of its text, and a chunk's id is
``{doc_id}::{index}`` with the dataset's per-document chunk index. The
answer key names its golden chunks by exactly that pair (document uuid,
chunk index), so it resolves to ``chunk_id``s from the two files alone,
with no store round-trip — the property
:func:`~varagity.eval.datasets.resolve_golden` has over the fixtures
corpus. The cookbook's own labels (``doc_81_chunk_0``) are reported beside
our ids.

**Ingest.** The chunks go in as they are: :func:`ingest_prechunked`
replaces production's discover, parse and chunk stages with the dataset's
own chunks and keeps the rest of the per-file recipe — the record builder,
the delete order of a reingest, and the embed and store stages, behind the
same :class:`~varagity.ingest.loader.IngestStages` seam.

**Scoring.** A hit is the golden chunk itself, by ``chunk_id``. A few
golden chunks are license headers that several files of one project repeat
word for word, and the cookbook's own notebook, which compares chunk
*text*, also counts another file's copy there. :func:`ambiguous_golden`
lists those golden chunks in every results document, so a gap to the
notebook's numbers can be read against them.

**The run.** :func:`run_cookbook_eval` builds the non-contextual index —
the chunks as they are, no blurbs — and measures on it the strategy table's
rows that call no LLM per question
(:data:`~varagity.eval.strategies.NO_LLM_PER_QUERY`): semantic, hybrid and
hybrid + rerank. Nothing in the run calls an LLM. It goes through
:func:`~varagity.eval.evaluate.measure_strategies`, the loop the fixtures
matrix runs, under the matrix's
:data:`~varagity.eval.evaluate.PINNED_EVAL_SETTINGS`; the chunking pins
among them change nothing here, since no chunker runs. Before any container
starts, one tiny request goes to the reranker: one that has stopped
answering then fails the run in a single timeout, not after an ingest.
"""

import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from varagity.config import get_settings
from varagity.debug.show import check_verbose
from varagity.eval.containers import EphemeralStores, ephemeral_stores
from varagity.eval.datasets import GoldenChunkRef, ResolvedGoldenEntry
from varagity.eval.evaluate import (
    K_VALUES,
    PINNED_EVAL_SETTINGS,
    RESULTS_DIR,
    measure_strategies,
    write_results,
)
from varagity.eval.strategies import (
    NO_LLM_PER_QUERY,
    NONCONTEXTUAL_INDEX,
    EvalIndex,
    RetrieverDeps,
)
from varagity.ingest.loader import IngestStages
from varagity.models.embeddings import EmbeddingsClient
from varagity.models.registry import get_model
from varagity.stores.records import ChunkRecord, content_hash, derive_doc_id

logger = logging.getLogger(__name__)

# The vendored dataset (repo-root-relative, like every other eval input).
COOKBOOK_DIR = Path("data/eval/cookbook")
CORPUS_FILE = "codebase_chunks.json"
GOLDEN_FILE = "evaluation_set.jsonl"

# Where the vendored files came from; written into every results document.
DATASET_REPO = "anthropics/claude-cookbooks"
DATASET_COMMIT = "ed9b068"

# The `chunking_strategy` recorded on every chunk: the dataset's own cut,
# not a registered chunker's.
PRECHUNKED_STRATEGY = "cookbook_prechunked"

# The ingest stage functions themselves, untracked: the default stage seam
# here. The eval flow passes its Prefect tasks in their place.
PLAIN_STAGES = IngestStages()


class _RawChunk(BaseModel):
    """One chunk as ``codebase_chunks.json`` spells it (its other keys are ignored)."""

    original_index: int = Field(ge=0, strict=True)
    content: str


class _RawDocument(BaseModel):
    """One document as ``codebase_chunks.json`` spells it."""

    doc_id: str = Field(min_length=1)
    original_uuid: str = Field(min_length=1)
    content: str
    chunks: list[_RawChunk] = Field(min_length=1)


_RAW_DOCUMENTS = TypeAdapter(list[_RawDocument])


class _GoldenRow(BaseModel):
    """What the eval reads of one ``evaluation_set.jsonl`` line (the rest is ignored)."""

    query: str = Field(min_length=1)
    golden_chunk_uuids: list[tuple[str, Annotated[int, Field(ge=0, strict=True)]]] = Field(
        min_length=1
    )


@dataclass(frozen=True)
class CookbookChunk:
    """One pre-cut chunk of a cookbook document.

    Attributes:
        index: The chunk's position in its document, from 0. The dataset
            calls it ``original_index``; on a
            :class:`~varagity.stores.records.ChunkRecord` it is the
            ``chunk_index``, since the record's own ``original_index``
            counts across the whole corpus.
        content: The chunk's text.
    """

    index: int
    content: str


@dataclass(frozen=True)
class CookbookDocument:
    """One source file of the dataset, with the chunks it was cut into.

    Attributes:
        uuid: The dataset's ``original_uuid`` — the document id the answer
            key uses.
        label: The dataset's short name for it (``doc_81``), reported
            beside our ids.
        content: The whole file. In the vendored dataset a document's
            chunks concatenate back to it.
        chunks: Its chunks, in order; chunk ``i`` has index ``i``.
        doc_id: Our id for it:
            ``derive_doc_id(uuid, content_hash(content))``.
    """

    uuid: str
    label: str
    content: str
    chunks: tuple[CookbookChunk, ...]
    doc_id: str


@dataclass(frozen=True)
class CookbookCorpus:
    """The loaded ``codebase_chunks.json``.

    Attributes:
        documents: Every document, in file order.
        by_uuid: The same documents by their dataset uuid, which is how the
            answer key and the blurbs address them.
    """

    documents: tuple[CookbookDocument, ...]
    by_uuid: Mapping[str, CookbookDocument]


def _text_hash(text: str) -> str:
    """Hash a document's text the way production hashes a file's bytes.

    Args:
        text: The document's whole content.

    Returns:
        The sha256 hex digest of its UTF-8 bytes — the ``content_hash``
        half of its ``doc_id``, and the ``content_hash`` on its records.
    """
    return content_hash(text.encode("utf-8"))


def _chunk_label(document_label: str, index: int) -> str:
    """Name a chunk the way the dataset does.

    Args:
        document_label: The document's label (``doc_81``).
        index: The chunk's index in that document.

    Returns:
        The dataset's ``chunk_id`` for it: ``doc_81_chunk_0``.
    """
    return f"{document_label}_chunk_{index}"


def load_cookbook_corpus(path: Path) -> CookbookCorpus:
    """Load and validate the pre-chunked documents.

    Anything that would break the identity mapping fails the load: a
    repeated document uuid would leave the answer key pointing at two
    documents, and chunk indexes that don't count from 0 in order would let
    a golden index pass the store's chunk-count check while naming no
    chunk.

    Args:
        path: The ``codebase_chunks.json`` file.

    Returns:
        The corpus, each document with the ``doc_id`` an ingest will give
        it.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file is not valid JSON, is not a non-empty list
            of documents in the dataset's shape, repeats a document uuid,
            or numbers a document's chunks other than 0, 1, 2, … in order
            (the message names the file, and the document where there is
            one).
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not valid JSON — {exc}") from exc
    try:
        rows = _RAW_DOCUMENTS.validate_python(raw)
    except ValidationError as exc:
        raise ValueError(f"{path}: invalid cookbook corpus — {exc}") from exc
    if not rows:
        raise ValueError(f"{path}: cookbook corpus is empty")

    by_uuid: dict[str, CookbookDocument] = {}
    for row in rows:
        for position, chunk in enumerate(row.chunks):
            if chunk.original_index != position:
                raise ValueError(
                    f"{path}: {row.doc_id}: chunk {position} has original_index "
                    f"{chunk.original_index} — a document's chunks must count from 0, in order"
                )
        if row.original_uuid in by_uuid:
            raise ValueError(
                f"{path}: {row.doc_id} repeats the uuid of "
                f"{by_uuid[row.original_uuid].label} ({row.original_uuid})"
            )
        by_uuid[row.original_uuid] = CookbookDocument(
            uuid=row.original_uuid,
            label=row.doc_id,
            content=row.content,
            chunks=tuple(
                CookbookChunk(index=chunk.original_index, content=chunk.content)
                for chunk in row.chunks
            ),
            doc_id=derive_doc_id(row.original_uuid, _text_hash(row.content)),
        )
    documents = tuple(by_uuid.values())  # insertion order is file order
    logger.info(
        "loaded %d cookbook documents (%d chunks) from %s",
        len(documents),
        sum(len(document.chunks) for document in documents),
        path,
    )
    return CookbookCorpus(documents=documents, by_uuid=MappingProxyType(by_uuid))


def load_cookbook_golden(path: Path, corpus: CookbookCorpus) -> list[ResolvedGoldenEntry]:
    """Load the answer key and resolve it to the ``chunk_id``s an ingest writes.

    Each line's ``golden_chunk_uuids`` holds ``[document uuid, chunk
    index]`` pairs. A pair resolves through the corpus to
    ``{doc_id}::{index}`` — the id :func:`ingest_prechunked` gives that
    chunk — and keeps the dataset's label and index as its portable ref.

    Blank lines are ignored and any malformed line fails the load, as in
    :func:`~varagity.eval.datasets.load_golden`: a silently skipped
    question would quietly inflate every score. A question's text may
    repeat — the vendored key asks two of its questions twice, of different
    documents.

    Args:
        path: The ``evaluation_set.jsonl`` file.
        corpus: The loaded documents the pairs refer to.

    Returns:
        One resolved entry per question, in file order. Each ref's
        ``rel_source`` is the document's label and its ``chunk_index`` the
        dataset's chunk index.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a line is not valid JSON, lacks a question or its
            golden pairs, or names a document or a chunk the corpus doesn't
            hold (the message carries the 1-based line number), or if the
            file holds no questions.
    """
    entries: list[ResolvedGoldenEntry] = []
    # A JSONL line ends at "\n" and nowhere else. splitlines() would also
    # break on U+2028 and its kin, which a JSON string may hold unescaped —
    # and this file is not ASCII-escaped.
    for line_no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = _GoldenRow.model_validate(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: not valid JSON — {exc}") from exc
        except ValidationError as exc:
            raise ValueError(f"{path}:{line_no}: invalid answer-key entry — {exc}") from exc
        relevant: list[GoldenChunkRef] = []
        chunk_ids: list[str] = []
        for uuid, index in row.golden_chunk_uuids:
            document = corpus.by_uuid.get(uuid)
            if document is None:
                raise ValueError(
                    f"{path}:{line_no}: golden chunk names document {uuid!r}, "
                    "which the corpus doesn't hold"
                )
            if index >= len(document.chunks):
                raise ValueError(
                    f"{path}:{line_no}: golden chunk {index} of {document.label} doesn't "
                    f"exist — the document has {len(document.chunks)} chunk(s)"
                )
            relevant.append(GoldenChunkRef(rel_source=document.label, chunk_index=index))
            chunk_ids.append(f"{document.doc_id}::{index}")
        entries.append(ResolvedGoldenEntry(query=row.query, relevant=relevant, chunk_ids=chunk_ids))
    if not entries:
        raise ValueError(f"{path}: answer key is empty")
    logger.info("loaded %d cookbook questions from %s", len(entries), path)
    return entries


def ambiguous_golden(entries: Sequence[ResolvedGoldenEntry], corpus: CookbookCorpus) -> list[str]:
    """List the golden chunks whose text also sits at another position.

    The eval scores a hit by ``chunk_id``, so a retriever that returns
    another file's word-for-word copy of a golden chunk misses. That is
    deliberate — an answer cites a file, so the right file is what counts —
    but it is where these scores and a text-matching scorer's can part, so
    the run reports which golden chunks are affected.

    Args:
        entries: The answer key, resolved against ``corpus``.
        corpus: The documents the entries were resolved against.

    Returns:
        The dataset labels (``doc_81_chunk_0``) of every golden chunk whose
        exact text is also the text of another chunk in the corpus, each
        once, in answer-key order.
    """
    positions = Counter(chunk.content for document in corpus.documents for chunk in document.chunks)
    by_doc_id = {document.doc_id: document for document in corpus.documents}
    labels: dict[str, None] = {}  # an ordered set
    for entry in entries:
        for ref, chunk_id in zip(entry.relevant, entry.chunk_ids, strict=True):
            document = by_doc_id[chunk_id.split("::", 1)[0]]
            if positions[document.chunks[ref.chunk_index].content] > 1:
                labels.setdefault(_chunk_label(document.label, ref.chunk_index))
    return list(labels)


def _blurb(
    blurbs: Mapping[tuple[str, int], str] | None, document: CookbookDocument, chunk: CookbookChunk
) -> str | None:
    """Look up one chunk's situating blurb.

    Args:
        blurbs: Each chunk's blurb by ``(document uuid, chunk index)``, or
            ``None`` for an index without blurbs.
        document: The chunk's document.
        chunk: The chunk.

    Returns:
        The blurb; ``None`` when the index has none, or when the chunk's
        is empty (an empty blurb is no blurb).

    Raises:
        KeyError: If ``blurbs`` is given and lacks the chunk.
    """
    if blurbs is None:
        return None
    return blurbs[(document.uuid, chunk.index)] or None


def ingest_prechunked(
    corpus: CookbookCorpus,
    *,
    stores: EphemeralStores,
    embeddings: EmbeddingsClient,
    blurbs: Mapping[tuple[str, int], str] | None,
    reingest: bool,
    stages: IngestStages = PLAIN_STAGES,
    verbose: int,
) -> int:
    r"""Ingest the corpus's chunks as they are into both stores.

    Production ingest (:func:`~varagity.ingest.loader.ingest_corpus`) minus
    its discover, parse and chunk stages, which the dataset has already
    done. What follows them is kept: one
    :meth:`ChunkRecord.create <varagity.stores.records.ChunkRecord.create>`
    per chunk, the corpus-global index read once and counted on from there,
    a reingest deleting from BM25 before Postgres, and the embed and store
    stages called through ``stages`` — Elasticsearch first, the Postgres
    commit last.

    Each record's ``chunk_index`` is the dataset's chunk index, so its
    ``chunk_id`` is the one :func:`load_cookbook_golden` resolves the answer
    key to. Its provenance fields name the dataset document: ``source``
    carries the uuid, ``file_name`` the label. No chunker ran, so
    ``chunking_strategy`` is :data:`PRECHUNKED_STRATEGY` and the two chunk
    parameters are 0.

    Unlike production, one failing document fails the whole ingest: an eval
    scored over a partial index would silently under-report. And it takes
    no corpus lock — the stores are the run's own, out of any restore's
    reach.

    Args:
        corpus: The documents to ingest.
        stores: The run's stores.
        embeddings: Embeddings client for the passages.
        blurbs: Each chunk's situating blurb by ``(document uuid, chunk
            index)``, for a contextual index; ``None`` ingests the chunks
            bare. An empty blurb is stored as no blurb.
        reingest: Delete each document from both stores before writing it
            (the stores already hold another index of the same corpus).
        stages: Per-stage call seam; only ``embed`` and ``store`` are
            called. The plain stage functions by default
            (:data:`PLAIN_STAGES`); the eval flow passes its Prefect tasks,
            so each call is a tracked task run.
        verbose: Validated console verbosity.

    Returns:
        The number of chunks written.

    Raises:
        KeyError: If ``blurbs`` is given and lacks a chunk (nothing of that
            chunk's document, or of any later one, is written).
    """
    settings = get_settings()
    stores.bm25.create_index()
    # Read once, as a production run does, then counted on in-process.
    next_index = stores.store.next_original_index()
    written = 0
    for document in corpus.documents:
        if reingest:
            # BM25 first, as in production: if it fails, the Postgres
            # documents row still marks what there is to delete.
            stores.bm25.delete_document(document.doc_id)
            stores.store.delete_document(document.doc_id)
        digest = _text_hash(document.content)
        records = [
            ChunkRecord.create(
                doc_id=document.doc_id,
                original_index=next_index + chunk.index,
                chunk_index=chunk.index,
                source=f"cookbook:{document.uuid}",
                file_name=document.label,
                file_type="txt",
                page=None,
                content=chunk.content,
                context=_blurb(blurbs, document, chunk),
                chunk_size=0,
                chunk_overlap=0,
                chunking_strategy=PRECHUNKED_STRATEGY,
                embedding_model=settings.EMBEDDING_MODEL,
                content_hash=digest,
            )
            for chunk in document.chunks
        ]
        vectors = stages.embed(
            [record.contextualized_content for record in records],
            embeddings=embeddings,
            verbose=verbose,
        )
        stages.store(records, vectors, store=stores.store, bm25=stores.bm25)
        next_index += len(records)
        written += len(records)
    logger.info(
        "ingested %d pre-chunked chunk(s) of %d document(s)", written, len(corpus.documents)
    )
    return written


def run_cookbook_eval(
    *,
    cookbook_dir: Path = COOKBOOK_DIR,
    results_dir: Path = RESULTS_DIR,
    stages: IngestStages = PLAIN_STAGES,
    verbose: int | None = None,
) -> dict[str, Any]:
    """Measure the strategy table on the cookbook dataset; persist results.

    Loads the corpus and the answer key, asks the reranker one tiny
    question, then starts the ephemeral stores and hands
    :func:`~varagity.eval.evaluate.measure_strategies` the non-contextual
    index (the chunks as they are, through :func:`ingest_prechunked`) and
    the rows that call no LLM per question. Embeddings and the reranker
    resolve from settings — the live GPU services. No LLM is resolved or
    called.

    The reranker comes first because of how it fails: after a GPU
    out-of-memory error its worker stops answering while the container
    stays healthy, and only a restart brings it back. Asked before any
    container starts, it fails the run in one timeout with an error that
    names the fix.

    Args:
        cookbook_dir: The folder holding ``codebase_chunks.json`` and
            ``evaluation_set.jsonl`` (the vendored dataset; the results
            document's ``dataset`` block names its source commit).
        results_dir: Directory for the timestamped results JSON.
        stages: Ingest stage seam for :func:`ingest_prechunked` (the plain
            stage functions, or the Prefect tasks when invoked through the
            eval flow).
        verbose: Console verbosity (0–2); defaults to
            ``settings.DEFAULT_VERBOSE``.

    Returns:
        The results document (also written to ``results_dir``), with a
        ``"results_path"`` key naming the file. It uses the matrix
        document's keys where they apply, and adds ``dataset``,
        ``ambiguous_golden`` and each question's ``golden_labels``.

    Raises:
        ValueError: If ``verbose`` is invalid, a dataset file is malformed,
            the answer key doesn't match the ingested chunks, or the
            reranker rejects the request.
        FileNotFoundError: If a dataset file is missing.
        RuntimeError: If the reranker does not answer within its timeout.
        httpx.HTTPError: If the reranker is still unreachable, or still
            answering with a server error, after the client's retries.
    """
    verbose = check_verbose(get_settings().DEFAULT_VERBOSE if verbose is None else verbose)
    golden_path = cookbook_dir / GOLDEN_FILE
    corpus = load_cookbook_corpus(cookbook_dir / CORPUS_FILE)
    entries = load_cookbook_golden(golden_path, corpus)

    # Resolve the live model clients up front: a misconfigured endpoint
    # should fail before containers spin, not after an ingest.
    embeddings = get_model("embedding")
    rerank = get_model("rerank")
    # And a reranker that has stopped answering should fail here too.
    rerank.rerank("ping", ["pong"])

    with ephemeral_stores() as stores:

        def ingest_dataset(index: EvalIndex, reingest: bool) -> int:
            """Ingest the dataset's chunks as one index of the ephemeral stores.

            Args:
                index: The index to build. Only the non-contextual one is
                    asked for, which has no blurbs.
                reingest: Replace what the stores already hold.

            Returns:
                The chunks written.
            """
            return ingest_prechunked(
                corpus,
                stores=stores,
                embeddings=embeddings,
                blurbs=None,
                reingest=reingest,
                stages=stages,
                verbose=verbose,
            )

        run = measure_strategies(
            entries,
            deps=RetrieverDeps(stores=stores, embeddings=embeddings, rerank=rerank),
            ingest_index=ingest_dataset,
            strategies=NO_LLM_PER_QUERY,
            indexes=(NONCONTEXTUAL_INDEX,),
        )

    settings = get_settings()
    results: dict[str, Any] = {
        "kind": "cookbook_retrieval",
        "timestamp": datetime.now(UTC).isoformat(),
        "corpus": str(cookbook_dir),
        "golden_path": str(golden_path),
        "dataset": {
            "repo": DATASET_REPO,
            "commit": DATASET_COMMIT,
            "documents": len(corpus.documents),
            "chunks": sum(len(document.chunks) for document in corpus.documents),
        },
        "n_queries": len(entries),
        "k_values": list(K_VALUES),
        "embedding_model": settings.EMBEDDING_MODEL,
        "rerank_model": settings.RERANK_MODEL,
        "pinned_settings": dict(PINNED_EVAL_SETTINGS),
        "ambiguous_golden": ambiguous_golden(entries, corpus),
        "chunks_ingested": run.chunks,
        "ingest_seconds": run.ingest_seconds,
        "indexes": [{"key": index.key, "label": index.label} for index in run.indexes],
        "configs": run.configs,
        "per_query": [
            {
                "query": entry.query,
                "golden": entry.chunk_ids,
                "golden_labels": [
                    _chunk_label(ref.rel_source, ref.chunk_index) for ref in entry.relevant
                ],
                "golden_ranks": {config: ranks[position] for config, ranks in run.ranks.items()},
            }
            for position, entry in enumerate(entries)
        ],
    }
    results["results_path"] = str(write_results("cookbook", results, results_dir=results_dir))
    return results
