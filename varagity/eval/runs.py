"""Saved eval runs: the read side of :func:`~varagity.eval.evaluate.write_results`.

Every eval target saves one JSON document per run in
:data:`~varagity.eval.evaluate.RESULTS_DIR`, named
``{YYYYMMDDTHHMMSSZ}-{tag}.json`` (``20261203T224004Z-cookbook.json``).
This module reads them back for the ``/evals`` page — the API's eval
routes list and open them through it, and so does the Phoenix importer
(:mod:`varagity.eval.phoenix`) — and never writes.

**What counts as a run** is decided by the file name alone
(:data:`RUN_NAME`, a real UTC date, a ``.json`` suffix), so the folder's
``.gitkeep`` and anything else dropped beside the runs never list. A run's
*name* is the file's stem: the id the page puts in its URL, which
:func:`run_path` turns back into the file — by the same rule, so a name
the list would never show never opens either.

**A file that won't parse still lists**, as kind ``unreadable``: a run
caught half-written (the eval writes its file in one go, not atomically)
or damaged by hand is visible rather than silently missing. Opening one
(:func:`load_run`) raises :class:`RunUnreadableError` instead.

**Chartable** is one rule, :func:`is_chartable`: a matrix or cookbook run
whose configs carry the label and index group the strategy table
(:mod:`varagity.eval.strategies`) gives them. Runs saved before the table
existed carry neither, so they open as tables only.
"""

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from varagity.paths import resolve_contained

logger = logging.getLogger(__name__)

RUN_NAME = re.compile(r"^\d{8}T\d{6}Z-[a-z]+$")
"""A run file's stem: the UTC stamp ``write_results`` puts first, then the eval's tag."""

CHART_KINDS = frozenset({"retrieval_matrix", "cookbook_retrieval"})
"""The document kinds whose configs come from the strategy table — the only ones the page charts."""

UNREADABLE_KIND = "unreadable"
"""The kind a run lists under when its file is not a JSON object."""

UNKNOWN_KIND = "unknown"
"""The kind a run lists under when its file is a JSON object that names no kind."""

# The stamp at the head of every run name (``write_results``' own format).
_STAMP_FORMAT = "%Y%m%dT%H%M%SZ"
_STAMP_LENGTH = len("20261203T224004Z")


class RunUnreadableError(ValueError):
    """A run file that is there, but is not a JSON object.

    A run caught half-written (the eval writes its file in one go, not
    atomically) or damaged by hand: it still lists, as
    :data:`UNREADABLE_KIND`, but there is no document to open.
    """


@dataclass(frozen=True)
class RunSummary:
    """One saved run, as the ``/evals`` picker lists it.

    :class:`varagity.api.schemas.EvalRunOut` mirrors it field for field.

    Attributes:
        name: The file's stem (``20261203T224004Z-cookbook``) — the run's id.
        kind: The document's ``kind`` (``retrieval_matrix``,
            ``cookbook_retrieval``, ``chat_eval``, ``ocr_benchmark``,
            ``graph_eval``); :data:`UNREADABLE_KIND` when the file is not a
            JSON object, :data:`UNKNOWN_KIND` when it is one without a kind.
        timestamp: When the run was saved (UTC): the document's
            ``timestamp``, else the stamp in its name.
        corpus: What the run measured, when the file says: a cookbook run's
            dataset as ``repo@commit``, else the corpus path, else the
            conversation fixtures folder, else a graph run's corpus stem.
        n_queries: How many questions it asked: ``n_queries``, else a chat
            run's ``n_turns``, else an OCR run's ``n_scanned_queries``.
        chartable: Whether the page can chart it (:func:`is_chartable`).
        size_bytes: The file's size.
    """

    name: str
    kind: str
    timestamp: datetime
    corpus: str | None
    n_queries: int | None
    chartable: bool
    size_bytes: int


def list_runs(results_dir: Path) -> list[RunSummary]:
    """List the saved runs in a results folder, newest first.

    Reads every run file on each call — the folder holds a few dozen small
    documents, and a run saved a moment ago must list at once. A file that
    can't be read at all (it vanished mid-listing, or its permissions deny
    this process) is skipped with a warning; one that reads but won't parse
    lists as :data:`UNREADABLE_KIND`.

    Args:
        results_dir: The folder ``write_results`` saves into.

    Returns:
        One summary per run file, newest first (by the UTC stamp in the
        name — the moment the file was written); empty when the folder is
        missing.
    """
    if not results_dir.is_dir():
        return []
    root = results_dir.resolve()
    summaries: list[RunSummary] = []
    for path in results_dir.iterdir():
        if path.suffix != ".json" or _name_stamp(path.stem) is None:
            continue
        # A symlink that leads out of the folder is not one of its runs.
        resolved = resolve_contained(path, root)
        if resolved is None or not resolved.is_file():
            continue
        try:
            raw = resolved.read_bytes()
        except OSError as error:
            logger.warning("skipping eval run %s: %s", path.name, error)
            continue
        summaries.append(summarize_run(path.stem, _parse(raw), size_bytes=len(raw)))
    summaries.sort(key=lambda summary: summary.name, reverse=True)
    return summaries


def newest_chartable(results_dir: Path) -> RunSummary | None:
    """Find the newest run the page can chart — the run bare ``/evals`` opens on.

    Args:
        results_dir: The folder ``write_results`` saves into.

    Returns:
        The newest chartable run's summary (:func:`is_chartable`), or
        ``None`` when the folder holds none (or is missing).
    """
    return next((summary for summary in list_runs(results_dir) if summary.chartable), None)


def run_path(results_dir: Path, name: str) -> Path | None:
    """Find a saved run's file from the run's name.

    The rule every requested name goes through, and the one that decides
    what lists: the name must be a run name (:data:`RUN_NAME` with a real
    date), and ``{name}.json`` must be a file inside the folder, symlinks
    followed. So a path, a hidden name, a file name with its ``.json``, or a
    symlink leading out of the folder is simply not a run here.

    Args:
        results_dir: The folder ``write_results`` saves into.
        name: The requested run name (``20261203T224004Z-cookbook``).

    Returns:
        The run file's resolved path, or ``None`` when no run by that name
        is saved there (the folder missing included).
    """
    if _name_stamp(name) is None or not results_dir.is_dir():
        return None
    target = resolve_contained(results_dir / f"{name}.json", results_dir.resolve())
    if target is None or not target.is_file():
        return None
    return target


def load_run(path: Path) -> dict[str, Any]:
    """Read one run file whole, as written.

    Args:
        path: The run's file (:func:`run_path`).

    Returns:
        The run's document.

    Raises:
        RunUnreadableError: If the file is not a JSON object — a run caught
            half-written, or one damaged by hand.
        OSError: If the file can't be read at all: it vanished since it was
            found (:class:`FileNotFoundError`), or this process may not
            read it.
    """
    document = _parse(path.read_bytes())
    if document is None:
        raise RunUnreadableError(f"{path.name} is not a JSON object")
    return document


def summarize_run(name: str, document: Mapping[str, Any] | None, *, size_bytes: int) -> RunSummary:
    """Summarize one run file as a row of the list.

    Every read is guarded: the documents changed shape as the evals grew
    (the oldest matrix runs have no labels, the oldest graph runs no corpus
    stem), so a missing or mistyped field reads as absent, never as an
    error.

    Args:
        name: The run's name (the file's stem).
        document: The parsed file, or ``None`` when it is not a JSON object.
        size_bytes: The file's size.

    Returns:
        The run's summary.

    Raises:
        ValueError: If ``name`` is not a run name (:data:`RUN_NAME` with a
            real date).
    """
    stamp = _name_stamp(name)
    if stamp is None:
        raise ValueError(f"not an eval run name: {name!r}")
    if document is None:
        return RunSummary(
            name=name,
            kind=UNREADABLE_KIND,
            timestamp=stamp,
            corpus=None,
            n_queries=None,
            chartable=False,
            size_bytes=size_bytes,
        )
    return RunSummary(
        name=name,
        kind=_text(document.get("kind")) or UNKNOWN_KIND,
        timestamp=_document_stamp(document) or stamp,
        corpus=_corpus(document),
        n_queries=_first_count(document, ("n_queries", "n_turns", "n_scanned_queries")),
        chartable=is_chartable(document),
        size_bytes=size_bytes,
    )


def is_chartable(document: Mapping[str, Any]) -> bool:
    """Report whether the page can chart a run: its configs say where they belong.

    The chart draws one facet per index group the run names and labels
    every bar with its config's own label, so it needs a matrix or cookbook
    run (:data:`CHART_KINDS`) that lists its index groups and whose every
    config carries a label and an index. Runs saved before the strategy
    table carry neither.

    Args:
        document: The parsed run file.

    Returns:
        ``True`` when the run can be charted.
    """
    if document.get("kind") not in CHART_KINDS:
        return False
    indexes = document.get("indexes")
    if not isinstance(indexes, list) or not indexes:
        return False
    if not all(
        isinstance(index, Mapping)
        and _text(index.get("key")) is not None
        and _text(index.get("label")) is not None
        for index in indexes
    ):
        return False
    configs = document.get("configs")
    if not isinstance(configs, Mapping) or not configs:
        return False
    return all(
        isinstance(config, Mapping)
        and _text(config.get("label")) is not None
        and _text(config.get("index")) is not None
        for config in configs.values()
    )


def _name_stamp(name: str) -> datetime | None:
    """The UTC moment a run name records, or ``None`` when it is not a run name.

    Args:
        name: A file stem.

    Returns:
        The stamp at the head of the name, when the name matches
        :data:`RUN_NAME` and the stamp is a real date and time.
    """
    if RUN_NAME.fullmatch(name) is None:
        return None
    try:
        return datetime.strptime(name[:_STAMP_LENGTH], _STAMP_FORMAT).replace(tzinfo=UTC)
    except ValueError:  # a stamp-shaped name with an impossible date
        return None


def _parse(raw: bytes) -> dict[str, Any] | None:
    """Parse a run file, or ``None`` when it is not a JSON object.

    Args:
        raw: The file's bytes.

    Returns:
        The document, or ``None`` for anything that isn't valid JSON (a
        truncated write) or isn't an object.
    """
    try:
        document = json.loads(raw)
    except (ValueError, RecursionError):  # JSONDecodeError and UnicodeDecodeError are ValueErrors
        return None
    return document if isinstance(document, dict) else None


def _text(value: Any) -> str | None:
    """A non-empty string field's value, or ``None`` for anything else.

    Args:
        value: A field read from a run document.

    Returns:
        ``value`` when it is a non-empty string.
    """
    return value if isinstance(value, str) and value else None


def _count(value: Any) -> int | None:
    """An integer field's value, or ``None`` for anything else (booleans included).

    Args:
        value: A field read from a run document.

    Returns:
        ``value`` when it is an integer and not a boolean.
    """
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _first_count(document: Mapping[str, Any], keys: tuple[str, ...]) -> int | None:
    """The first of ``keys`` the document holds as an integer.

    Args:
        document: The parsed run file.
        keys: The candidate fields, in order of preference.

    Returns:
        The first integer value found, or ``None``.
    """
    for key in keys:
        value = _count(document.get(key))
        if value is not None:
            return value
    return None


def _document_stamp(document: Mapping[str, Any]) -> datetime | None:
    """The document's own ``timestamp``, in UTC, when it has a readable one.

    Args:
        document: The parsed run file.

    Returns:
        The parsed timestamp (a naive one is read as UTC, the only zone the
        evals write), or ``None`` when it is absent or unparsable.
    """
    value = _text(document.get("timestamp"))
    if value is None:
        return None
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp.astimezone(UTC)


def _corpus(document: Mapping[str, Any]) -> str | None:
    """What the run measured, in the precedence the list shows it.

    A cookbook run's dataset names it best (``anthropics/claude-cookbooks@ed9b068``
    rather than the local folder it was unpacked into); matrix, chat and OCR
    runs record their corpus path; a graph run keeps a dict of corpus
    statistics under ``corpus``, so it falls through to its ``corpus_stem``
    (absent from the oldest graph runs, which then name no corpus).

    Args:
        document: The parsed run file.

    Returns:
        The corpus description, or ``None`` when the file names none.
    """
    dataset = document.get("dataset")
    if isinstance(dataset, Mapping):
        repo = _text(dataset.get("repo"))
        if repo is not None:
            commit = _text(dataset.get("commit"))
            return f"{repo}@{commit}" if commit is not None else repo
    for key in ("corpus", "conversations_dir", "corpus_stem"):
        value = _text(document.get(key))
        if value is not None:
            return value
    return None
