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

**Blurbs.** The contextual index needs a situating blurb for every chunk:
one LLM generation each, hundreds in all, and sampled, so no two fills
write the same words. They are written once and kept, in a
:class:`~varagity.eval.blurbs.BlurbCache` file under the dataset folder's
``blurbs/`` (gitignored), one file per LLM and prompt.
:func:`fill_blurb_cache` generates what the file lacks, with production's
own :func:`~varagity.context.contextual.fit_document_preamble` and
:func:`~varagity.context.contextual.situate_context`, and each blurb is on
disk as soon as it exists, so an interrupted fill resumes where it stopped.
The fit refuses the byte cut it falls back to when the server cannot count
a document's tokens, so no blurb is kept that was written against one.
A run whose cache is full calls no LLM and measures the blurbs the run
before it measured. :func:`check_served_model` makes sure the server has
loaded the model the file is named for: before anything is generated, and
again after each generation, before its blurb is written. A server
restarted with another model mid-fill therefore stops the fill, and none
of that model's blurbs goes into the file.

**The run.** :func:`run_cookbook_eval` fills the blurb cache, then builds
the two indexes in turn — the chunks as they are, then the same chunks each
with its blurb — and measures on each the strategy table's rows that call
no LLM per question (:data:`~varagity.eval.strategies.NO_LLM_PER_QUERY`):
semantic, hybrid and hybrid + rerank on both, plus BM25 and the
content-only rerank on the contextual one. It goes through
:func:`~varagity.eval.evaluate.measure_strategies`, the loop the fixtures
matrix runs, under the matrix's
:data:`~varagity.eval.evaluate.PINNED_EVAL_SETTINGS`; the chunking pins
among them change nothing here, since no chunker runs. Before the fill, and
so before any container starts, one tiny request goes to the reranker: one
that has stopped answering then fails the run in a single timeout, not
after a fill and an ingest.

**The rerank reports.** Two more things go into the results document, both
about what the reranker reads. :func:`count_rerank_docs_over_cap` counts
the rerank documents that the rerank rows' cap cuts, with and without
their blurbs. That cap is ``RERANK_MAX_DOC_TOKENS`` as the evals pin it,
never the host's. :func:`compare_rerank_inputs` sets the two rerank rows of
the contextual index side by side, question by question: the same candidate
pool judged as content + blurb, and as content alone.
"""

import json
import logging
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Annotated, Any

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from varagity.config import get_settings
from varagity.context.contextual import CONTEXTUAL_PROMPT, fit_document_preamble, situate_context
from varagity.debug.show import check_verbose
from varagity.eval.blurbs import BlurbCache
from varagity.eval.containers import EphemeralStores, ephemeral_stores
from varagity.eval.datasets import GoldenChunkRef, ResolvedGoldenEntry
from varagity.eval.evaluate import (
    K_VALUES,
    PINNED_EVAL_SETTINGS,
    RESULTS_DIR,
    RerankCapWatch,
    measure_strategies,
    write_results,
)
from varagity.eval.strategies import NO_LLM_PER_QUERY, EvalIndex, RetrieverDeps
from varagity.ingest.loader import IngestStages
from varagity.models.embeddings import EmbeddingsClient
from varagity.models.llm import LLMClient
from varagity.models.registry import get_model
from varagity.retrieval.reranked import rerank_document
from varagity.stores.records import ChunkRecord, RetrievedChunk, content_hash, derive_doc_id

logger = logging.getLogger(__name__)

# The vendored dataset (repo-root-relative, like every other eval input).
COOKBOOK_DIR = Path("data/eval/cookbook")
CORPUS_FILE = "codebase_chunks.json"
GOLDEN_FILE = "evaluation_set.jsonl"

# The blurb cache's folder, inside the dataset's. Gitignored: its files are
# one machine's LLM output, not part of the vendored dataset.
BLURBS_DIR = "blurbs"

# Where the vendored files came from; written into every results document.
DATASET_REPO = "anthropics/claude-cookbooks"
DATASET_COMMIT = "ed9b068"

# The `chunking_strategy` recorded on every chunk: the dataset's own cut,
# not a registered chunker's.
PRECHUNKED_STRATEGY = "cookbook_prechunked"

# The ingest stage functions themselves, untracked: the default stage seam
# here. The eval flow passes its Prefect tasks in their place.
PLAIN_STAGES = IngestStages()

# The two configs whose rerank inputs the run compares: the contextual
# index's candidate pool judged as content + blurb, and as content alone.
RERANK_WITH_BLURB_CONFIG = "hybrid_rerank_contextual"
RERANK_CONTENT_ONLY_CONFIG = "hybrid_rerank_content_only_contextual"
# The depth they are compared at.
RERANK_INPUT_K = 10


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
    """Hash a text the way production hashes a file's bytes.

    Args:
        text: A document's whole content, or one chunk's.

    Returns:
        The sha256 hex digest of its UTF-8 bytes. For a document, that is
        the ``content_hash`` half of its ``doc_id`` and the
        ``content_hash`` on its records; for a chunk, the ``chunk_sha256``
        its cached blurb is kept under.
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


@dataclass(frozen=True)
class BlurbFill:
    """What one fill of the blurb cache found and did.

    Attributes:
        reused: Chunks whose blurb the cache already held, written for the
            chunk's text as it is now.
        generated: Chunks whose blurb this fill generated.
        empty: Chunks whose blurb is empty, reused and generated alike. The
            LLM was asked and returned nothing usable. The cache keeps that
            like any other blurb, so a rerun never asks for it again, and
            the chunk is ingested without a blurb.
        generate_seconds: Wall-clock seconds the generating took; ``0.0``
            when nothing was generated.
    """

    reused: int
    generated: int
    empty: int
    generate_seconds: float


def _missing_chunks(document: CookbookDocument, cache: BlurbCache) -> list[CookbookChunk]:
    """List a document's chunks that the cache has no usable blurb for.

    Args:
        document: The document.
        cache: The blurb cache.

    Returns:
        The chunks without a cached blurb, or with one written for other
        chunk text, in order.

    Raises:
        ValueError: If the cache file was not written under this run's
            settings (on the cache's first use).
    """
    return [
        chunk
        for chunk in document.chunks
        if cache.lookup(document.uuid, chunk.index, _text_hash(chunk.content)) is None
    ]


def check_served_model(llm: LLMClient, base_model: str) -> None:
    """Make sure the LLM server has loaded the model a blurb cache is named for.

    The ``model`` field of a chat request is provenance, not routing: the
    server answers with whatever it has loaded. A blurb cache is named and
    headed with ``BASE_MODEL``, so a fill asks the server what it serves
    (:meth:`~varagity.models.llm.LLMClient.served_models`) before its first
    generation (:func:`fill_blurb_cache`), and again after each one, before
    that blurb is written (:func:`fill_document_blurbs`). A server restarted
    with another model mid-fill then stops the fill at that model's first
    blurb, which is not written.

    llama.cpp reports the path it was started with as the model's id. Under
    compose that is ``/models/<BASE_MODEL>``: the models volume is mounted
    at ``/models`` and no ``--alias`` is set. The check passes when an id's
    file name is ``base_model``. A ``base_model`` inside a subfolder of the
    volume has to match the id's last path components.

    Args:
        llm: The chat client whose server is asked.
        base_model: The configured model file (``settings.BASE_MODEL``).

    Raises:
        RuntimeError: If no served id names ``base_model``. The message
            gives the served ids and ``base_model``.
        openai.APIError: If the server still does not answer after the
            client's retries.
    """
    served = llm.served_models()
    wanted = PurePosixPath(base_model).parts
    if wanted and any(
        PurePosixPath(model_id).parts[-len(wanted) :] == wanted for model_id in served
    ):
        return
    raise RuntimeError(
        f"the LLM server serves {served}, not BASE_MODEL {base_model!r} — a blurb cache is "
        "named for the model that writes it, so no other model's blurb is written to it. "
        "Load BASE_MODEL, or set it to the model the server has."
    )


def fill_document_blurbs(
    document: CookbookDocument,
    cache: BlurbCache,
    llm: LLMClient,
    *,
    verbose: int | None = None,
) -> int:
    """Generate the blurbs one document still lacks, appending each to the cache.

    Production's contextualize stage for one document, with the cache in
    between: the document is fitted into the situating prompt once
    (:func:`~varagity.context.contextual.fit_document_preamble`), then each
    chunk without a usable blurb is situated
    (:func:`~varagity.context.contextual.situate_context`) and its blurb
    appended before the next one is asked for. The chunks share the one
    preamble, so llama.cpp reuses its prompt cache from the second call on.

    The fit is made with ``require_served_count``. A document too long to
    fit without a count needs the served model's own (llama.cpp's
    ``/tokenize``), and when that does not answer, an ingest falls back to
    a byte cut that can keep a fifth of what a counted cut keeps. The fill
    raises instead, before anything is generated: every later run would
    reuse blurbs written against that cut, and the cache file would not
    say so. The eval flow's task retries the document, as it does a failed
    generation.

    Between each generation and its append, the server is asked which
    model it has loaded (:func:`check_served_model`). llama.cpp answers
    with whatever it has loaded, so a server restarted with another model
    in the middle of a fill would otherwise go on writing that model's
    blurbs into the file named for the model the fill started with. A blurb
    is appended only when the server still serves the cache's model after
    generating it. That costs one ``GET /v1/models`` per blurb, beside a
    generation that takes seconds.

    What is missing is read from the cache on every call. A call that
    failed halfway has therefore left its blurbs behind, and the next call
    for the document starts at the first chunk still without one. That is
    what a retry of the eval flow's task does.

    A chunk the LLM returns nothing usable for gets an empty blurb, cached
    like any other. ``situate_context`` warns about it without knowing
    which chunk it was, so a second warning here names the chunk.

    Args:
        document: The document to fill.
        cache: The blurb cache to read and append to.
        llm: The chat client that writes the blurbs.
        verbose: Console verbosity (0–2); defaults to
            ``settings.DEFAULT_VERBOSE``.

    Returns:
        The number of blurbs generated; 0 when the document already had
        them all, in which case the LLM is not called and the document is
        not fitted.

    Raises:
        ValueError: If ``verbose`` is invalid, or the cache file was not
            written under this run's settings.
        RuntimeError: If the document needs a served token count and the
            server cannot give one (llama.cpp's ``/tokenize``); nothing is
            generated then. Or if, once a blurb is generated, the server
            serves another model than the one the cache is named for. That
            blurb is not appended, and the ones appended before it stay in
            the cache. The message gives the served ids.
        openai.APIError: If a generation, or the question of which model
            the server has loaded, still fails after the client's retries.
    """
    missing = _missing_chunks(document, cache)
    if not missing:
        return 0
    preamble = fit_document_preamble(document.content, llm=llm, require_served_count=True)
    for chunk in missing:
        blurb = situate_context(preamble, chunk.content, llm=llm, verbose=verbose)
        # After the generation, before the append. A check before it could
        # pass and the server switch models before the generation ran, and
        # one per document misses a switch inside the document whenever the
        # client's own retries bridge the restart.
        check_served_model(llm, cache.llm)
        if not blurb:
            logger.warning(
                "%s got an empty blurb — it is cached empty, so no later run asks again; "
                "delete its line in %s to have it generated once more",
                _chunk_label(document.label, chunk.index),
                cache.path,
            )
        cache.append(document.uuid, chunk.index, _text_hash(chunk.content), blurb)
    return len(missing)


def fill_blurb_cache(
    corpus: CookbookCorpus,
    cache: BlurbCache,
    llm: LLMClient,
    *,
    fill_document: Callable[..., int] = fill_document_blurbs,
    verbose: int | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> BlurbFill:
    """Generate every blurb the cache lacks for the corpus, and count what it took.

    The cache file is read from disk first. A chunk needs a blurb when the
    file has none for it, or has one written for other chunk text. Each
    document with such a chunk is then filled, one at a time, through
    ``fill_document``.

    When there is something to generate, the server is first asked which
    model it has loaded (:func:`check_served_model`), so a server with
    another model fails the fill before anything is generated.
    :func:`fill_document_blurbs` asks again after each generation, before
    the blurb is written, so a server restarted with another model mid-fill
    stops it there. A cache file is thus never written by another model
    than the one it is named for. When there is nothing to generate, no
    request goes to the LLM server at all.

    Args:
        corpus: The documents whose chunks need blurbs.
        cache: The blurb cache for this LLM and prompt.
        llm: The chat client that writes the blurbs.
        fill_document: Fills one document. Called as
            ``fill_document(document, cache, llm, verbose=verbose)``; it
            must leave every chunk of the document with a blurb in
            ``cache``, or raise. :func:`fill_document_blurbs` by default;
            the eval flow passes its Prefect task, so each document is a
            tracked task run that a retry resumes.
        verbose: Console verbosity (0–2), passed to ``fill_document``;
            defaults to ``settings.DEFAULT_VERBOSE``.
        clock: Monotonic clock in seconds (the test seam).

    Returns:
        The fill's counts and the time the generating took.

    Raises:
        ValueError: If the cache file was not written under this run's
            settings. The message says to delete the file to regenerate
            it. Nothing is generated.
        RuntimeError: If the server has another model loaded: before the
            first generation (nothing is generated), or after a later one
            (that blurb is not written, and the ones written before it stay
            in the cache). Also if a document needs a served token count
            that the server cannot give (the blurbs written before it
            stay), or ``fill_document`` returned with a chunk of its
            document still without a blurb.
        openai.APIError: If the server cannot be asked for its model, or a
            generation still fails after the client's retries. The blurbs
            written so far stay in the cache.
    """
    cache.load()
    todo: list[tuple[CookbookDocument, int]] = []
    for document in corpus.documents:
        n_missing = len(_missing_chunks(document, cache))
        if n_missing:
            todo.append((document, n_missing))
    n_chunks = sum(len(document.chunks) for document in corpus.documents)
    n_to_generate = sum(n_missing for _, n_missing in todo)

    seconds = 0.0
    if todo:
        # Asked only when there is something to generate: a run whose cache
        # is full makes no request to the LLM server.
        check_served_model(llm, cache.llm)
        logger.info(
            "blurb cache %s has %d of %d blurb(s) — generating %d, over %d document(s)",
            cache.path,
            n_chunks - n_to_generate,
            n_chunks,
            n_to_generate,
            len(todo),
        )
        started = clock()
        for position, (document, n_missing) in enumerate(todo, start=1):
            logger.info(
                "situating %d chunk(s) of %s (document %d of %d)",
                n_missing,
                document.label,
                position,
                len(todo),
            )
            fill_document(document, cache, llm, verbose=verbose)
            left = _missing_chunks(document, cache)
            if left:
                # Caught here and not at the ingest, which would take a blurb
                # written for other chunk text without noticing.
                raise RuntimeError(
                    f"{document.label}: {len(left)} chunk(s) still have no blurb in "
                    f"{cache.path} after the fill (chunk {left[0].index} is the first)"
                )
        seconds = round(clock() - started, 2)

    empty = sum(
        1
        for document in corpus.documents
        for chunk in document.chunks
        if cache.lookup(document.uuid, chunk.index, _text_hash(chunk.content)) == ""
    )
    logger.info(
        "blurb cache %s: %d reused, %d generated, %d empty",
        cache.path,
        n_chunks - n_to_generate,
        n_to_generate,
        empty,
    )
    return BlurbFill(
        reused=n_chunks - n_to_generate,
        generated=n_to_generate,
        empty=empty,
        generate_seconds=seconds,
    )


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


def count_rerank_docs_over_cap(
    corpus: CookbookCorpus, blurbs: Mapping[tuple[str, int], str], *, max_tokens: int
) -> dict[str, int]:
    """Count the rerank documents the cap cuts, with and without their blurbs.

    Every chunk is one rerank document, built the way the rerank rows build
    it (:func:`~varagity.retrieval.reranked.rerank_document`): the chunk
    alone for the content-only row, the chunk then its blurb otherwise. A
    document is over the cap when capping it at ``max_tokens`` gives other
    text than leaving it whole. On the content-only side that is a chunk
    cut short. On the other it is also a blurb trimmed or dropped, which
    means the reranker judged that chunk on less than the index holds.

    The count is in whatever the cap counts in: the reranker's tokens, or
    characters when its tokenizer could not be loaded
    (:func:`~varagity.models.rerank.rerank_cap_unit`).

    Args:
        corpus: The documents whose chunks are counted.
        blurbs: Each chunk's blurb by ``(document uuid, chunk index)``. An
            empty one is no blurb, as in the index.
        max_tokens: The cap the rerank rows are measured under
            (``RERANK_MAX_DOC_TOKENS`` as the evals pin it:
            :attr:`RerankCapWatch.max_doc_tokens
            <varagity.eval.evaluate.RerankCapWatch.max_doc_tokens>`).

    Returns:
        The number of chunks over the cap as ``content_only``, and as
        ``content_and_blurb``.

    Raises:
        KeyError: If ``blurbs`` lacks a chunk.
        ValueError: If ``max_tokens`` is negative.
    """
    over = {"content_only": 0, "content_and_blurb": 0}
    for document in corpus.documents:
        for chunk in document.chunks:
            candidate = RetrievedChunk(
                chunk_id=f"{document.doc_id}::{chunk.index}",
                doc_id=document.doc_id,
                original_index=chunk.index,
                content=chunk.content,
                context=_blurb(blurbs, document, chunk),
                metadata={},
                score=0.0,
            )
            for name, include_context in (("content_only", False), ("content_and_blurb", True)):
                whole = rerank_document(
                    candidate, include_context=include_context, max_tokens=sys.maxsize
                )
                capped = rerank_document(
                    candidate, include_context=include_context, max_tokens=max_tokens
                )
                if capped != whole:
                    over[name] += 1
    return over


def _golden_in_top_k(golden_ranks: Mapping[str, int | None], k: int) -> int:
    """Count one question's golden chunks that a config ranked in its top k.

    Args:
        golden_ranks: Each golden ``chunk_id``'s 1-based rank, ``None``
            where the config did not retrieve it.
        k: The depth.

    Returns:
        The number of golden chunks ranked ``k`` or better.
    """
    return sum(1 for rank in golden_ranks.values() if rank is not None and rank <= k)


def compare_rerank_inputs(
    ranks: Mapping[str, Sequence[Mapping[str, int | None]]], *, k: int = RERANK_INPUT_K
) -> dict[str, int]:
    """Compare the contextual index's two rerank rows, question by question.

    Both rows rerank the same hybrid candidate pool. One has the reranker
    judge each candidate as content + blurb
    (:data:`RERANK_WITH_BLURB_CONFIG`), the other as content alone
    (:data:`RERANK_CONTENT_ONLY_CONFIG`). Two averages can sit close
    together while the rows disagree on many questions, so this counts the
    questions each row wins on recall@k.

    A question's recall@k is the share of its golden chunks in the top k.
    Both rows divide by the same number of golden chunks, so the row with
    more of them in its top k has the higher recall.

    Args:
        ranks: Each config's golden ranks per question, in answer-key order
            (a :class:`~varagity.eval.evaluate.StrategyRun`'s ``ranks``).
        k: The depth to compare at.

    Returns:
        ``k``, then the number of questions where content + blurb has the
        higher recall@k (``content_and_blurb_better``), where content alone
        has (``content_only_better``), and where they are equal
        (``tied``).

    Raises:
        KeyError: If ``ranks`` lacks either config.
        ValueError: If the two configs don't cover the same number of
            questions.
    """
    counts = {"content_and_blurb_better": 0, "content_only_better": 0, "tied": 0}
    for with_blurb, content_only in zip(
        ranks[RERANK_WITH_BLURB_CONFIG], ranks[RERANK_CONTENT_ONLY_CONFIG], strict=True
    ):
        difference = _golden_in_top_k(with_blurb, k) - _golden_in_top_k(content_only, k)
        if difference > 0:
            counts["content_and_blurb_better"] += 1
        elif difference < 0:
            counts["content_only_better"] += 1
        else:
            counts["tied"] += 1
    return {"k": k, **counts}


def run_cookbook_eval(
    *,
    cookbook_dir: Path = COOKBOOK_DIR,
    results_dir: Path = RESULTS_DIR,
    stages: IngestStages = PLAIN_STAGES,
    fill_document: Callable[..., int] = fill_document_blurbs,
    verbose: int | None = None,
) -> dict[str, Any]:
    """Measure the strategy table on the cookbook dataset; persist results.

    The steps run in this order, so that whatever can fail without the
    stores fails before they start.

    1. Load the corpus and the answer key.
    2. Ask the reranker one tiny question.
    3. Fill the blurb cache (:func:`fill_blurb_cache`). This is the only
       step that calls the LLM, and it calls none when the cache is full.
    4. Read the caps the rerank rows will be measured under, and what they
       count in (:meth:`RerankCapWatch.start
       <varagity.eval.evaluate.RerankCapWatch.start>`): the pinned
       ``RERANK_MAX_DOC_TOKENS`` and ``RERANK_MAX_QUERY_TOKENS``, whatever
       the host env sets. Then count the rerank documents over the document
       cap (:func:`count_rerank_docs_over_cap`).
    5. Start the ephemeral stores and hand
       :func:`~varagity.eval.evaluate.measure_strategies` both indexes and
       the rows that call no LLM per question. Each index is one
       :func:`ingest_prechunked`: the chunks as they are, then the same
       chunks with the cache's blurbs. The loop analyzes the tables after
       each, so both indexes are searched exactly and neither one's scores
       depend on when autovacuum ran.
    6. Read what the cap counts in again, compare the two rerank inputs
       (:func:`compare_rerank_inputs`) and write the results document.

    The model clients resolve from settings — the live GPU services.

    The reranker comes first because of how it fails: after a GPU
    out-of-memory error its worker stops answering while the container
    stays healthy, and only a restart brings it back. Asked before the fill
    and before any container starts, it fails the run in one timeout with
    an error that names the fix.

    Args:
        cookbook_dir: The folder holding ``codebase_chunks.json`` and
            ``evaluation_set.jsonl`` (the vendored dataset; the results
            document's ``dataset`` block names its source commit). The
            blurb cache is read from, and written to, its ``blurbs/``
            subfolder.
        results_dir: Directory for the timestamped results JSON.
        stages: Ingest stage seam for :func:`ingest_prechunked` (the plain
            stage functions, or the Prefect tasks when invoked through the
            eval flow).
        fill_document: Per-document seam of the blurb fill
            (:func:`fill_blurb_cache`): :func:`fill_document_blurbs`, or
            its Prefect task when invoked through the eval flow.
        verbose: Console verbosity (0–2); defaults to
            ``settings.DEFAULT_VERBOSE``.

    Returns:
        The results document (also written to ``results_dir``), with a
        ``"results_path"`` key naming the file. It uses the matrix
        document's keys where they apply, and adds ``dataset``,
        ``ambiguous_golden`` and each question's ``golden_labels``. For the
        contextual index it also holds ``chat_model`` (the LLM that wrote
        the blurbs) and ``blurbs`` (the cache file and the fill's counts,
        a :class:`BlurbFill`). For the rerank rows it holds
        ``rerank_max_doc_tokens`` (the document cap they and the over-cap
        count used), ``rerank_max_query_tokens`` (the question cap they
        used), ``rerank_cap_counted_in`` (``"tokens"``; ``"chars"`` when the
        reranker's tokenizer could not be loaded; ``"mixed"`` when it loaded
        partway through the run — the matrix's three fields, from
        :class:`~varagity.eval.evaluate.RerankCapWatch`),
        ``rerank_docs_over_cap`` and ``rerank_input``, the
        question-by-question comparison.

    Raises:
        ValueError: If ``verbose`` is invalid, a dataset file is malformed,
            the blurb cache file was not written under this run's settings,
            the answer key doesn't match the ingested chunks, or the
            reranker rejects the request.
        FileNotFoundError: If a dataset file is missing.
        RuntimeError: If the reranker does not answer within its timeout,
            or blurbs are missing and the LLM server has another model
            loaded than ``BASE_MODEL``, from the start or since a restart
            during the fill, or gives no served token count for a document
            whose fit needs one (the blurbs written before either stay in
            the cache).
        httpx.HTTPError: If the reranker is still unreachable, or still
            answering with a server error, after the client's retries.
        openai.APIError: If a blurb generation still fails after the
            client's retries. The blurbs written until then stay in the
            cache, and the next run resumes from them.
    """
    settings = get_settings()
    verbose = check_verbose(settings.DEFAULT_VERBOSE if verbose is None else verbose)
    golden_path = cookbook_dir / GOLDEN_FILE
    corpus = load_cookbook_corpus(cookbook_dir / CORPUS_FILE)
    entries = load_cookbook_golden(golden_path, corpus)

    # Resolve the live model clients up front: a misconfigured endpoint
    # should fail before containers spin, not after an ingest.
    embeddings = get_model("embedding")
    rerank = get_model("rerank")
    llm = get_model("default")
    # And a reranker that has stopped answering should fail here too,
    # before a fill that can take hours.
    rerank.rerank("ping", ["pong"])

    cache = BlurbCache(
        cookbook_dir / BLURBS_DIR,
        llm=settings.BASE_MODEL,
        prompt=CONTEXTUAL_PROMPT,
        dataset_commit=DATASET_COMMIT,
        settings=settings,
    )
    fill = fill_blurb_cache(corpus, cache, llm, fill_document=fill_document, verbose=verbose)
    blurbs = cache.blurbs()
    # The caps the rerank rows will be measured under (the pinned ones, not
    # the host's), and the unit they count in from here: the over-cap count
    # is the first thing that unit labels. Read again after the last row.
    rerank_cap = RerankCapWatch.start()
    over_cap = count_rerank_docs_over_cap(corpus, blurbs, max_tokens=rerank_cap.max_doc_tokens)

    with ephemeral_stores() as stores:

        def ingest_dataset(index: EvalIndex, reingest: bool) -> int:
            """Ingest the dataset's chunks as one index of the ephemeral stores.

            Args:
                index: The index to build: the chunks bare, or each with
                    its cached blurb.
                reingest: Replace what the stores already hold.

            Returns:
                The chunks written.
            """
            return ingest_prechunked(
                corpus,
                stores=stores,
                embeddings=embeddings,
                blurbs=blurbs if index.contextualize else None,
                reingest=reingest,
                stages=stages,
                verbose=verbose,
            )

        run = measure_strategies(
            entries,
            deps=RetrieverDeps(stores=stores, embeddings=embeddings, rerank=rerank),
            ingest_index=ingest_dataset,
            strategies=NO_LLM_PER_QUERY,
        )
        rerank_cap_fields = rerank_cap.finish()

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
        "chat_model": settings.BASE_MODEL,
        "pinned_settings": dict(PINNED_EVAL_SETTINGS),
        "blurbs": {"cache": str(cache.path), **asdict(fill)},
        **rerank_cap_fields,
        "rerank_docs_over_cap": over_cap,
        "rerank_input": compare_rerank_inputs(run.ranks),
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
