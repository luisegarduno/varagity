"""The eval's blurb cache: situating blurbs kept between runs, per LLM and prompt.

A situating blurb costs one LLM generation per chunk, and it is sampled, so
the same chunk gets other words on the next run. An eval that builds its
contextual index from a fixed, pre-chunked dataset therefore keeps its
blurbs: a later run reuses them, calls no LLM, and measures the very index
the earlier run measured.

**The file.** One append-only JSONL file per LLM and prompt, named
``<llm>.<first 8 hex digits of the prompt's sha256>.jsonl``, so a new model
or a new prompt starts a new file beside the old one. Its first line is a
header that says what wrote the blurbs; every later line is one chunk's::

    {"header": {"llm": "…", "prompt_sha256": "…", "dataset_commit": "…",
                "temperature": 0.6, "llm_context_tokens": 16384,
                "contextualize_max_tokens": 2048}}
    {"doc_uuid": "…", "index": 0, "chunk_sha256": "…", "blurb": "…"}

A line is appended, and on disk, as soon as its blurb exists. A run that
stops halfway loses at most the blurb it was writing, and the next run
resumes from the file. When a chunk has two lines, the later one counts.

**Reading it back** trusts nothing it cannot check:

- A header that is not this run's is refused, and the error says to delete
  the file to regenerate it. Blurbs written under another temperature,
  context window or dataset are never reused silently.
- A torn last line (a write cut short) is dropped with a warning, and cut
  off the file so the next append starts on a line of its own.
- A line that does not parse is skipped with a warning: its chunk is a miss.
- A blurb written for other chunk text (its ``chunk_sha256`` differs) is a
  miss too (:meth:`BlurbCache.lookup`).

An empty blurb is a blurb like any other: the LLM was asked and returned
nothing usable, and asking again on every run would never fill the cache.

This module is the file format only. It knows nothing of the dataset whose
blurbs it holds: :mod:`varagity.eval.cookbook` decides what is missing and
generates it. One process writes a cache file at a time.
"""

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from varagity.config import Settings

logger = logging.getLogger(__name__)

# The one key of the file's first line.
_HEADER_KEY = "header"


class _BlurbLine(BaseModel):
    """One chunk's line, as the file spells it."""

    doc_uuid: str = Field(min_length=1)
    index: int = Field(ge=0, strict=True)
    chunk_sha256: str = Field(min_length=1)
    blurb: str


@dataclass(frozen=True)
class _CachedBlurb:
    """A blurb the cache holds, with the hash of the chunk text it was written for."""

    chunk_sha256: str
    blurb: str


class BlurbCache:
    """One LLM's blurbs for one prompt, in one append-only file.

    Nothing is read until the cache is first used. :meth:`load` reads the
    file again from disk; the other methods read it once and then answer
    from memory, which :meth:`append` keeps in step with the file.

    Attributes:
        path: The cache file (which may not exist yet).
        llm: The name of the LLM whose blurbs these are.
        header: What the file's first line records: the LLM, the prompt's
            sha256, the dataset commit, and the generation settings.
    """

    path: Path
    llm: str
    header: dict[str, Any]

    def __init__(
        self,
        directory: Path,
        *,
        llm: str,
        prompt: str,
        dataset_commit: str,
        settings: Settings,
    ) -> None:
        """Name the cache file; nothing is read or written yet.

        Args:
            directory: The folder that holds the cache files (created on
                the first append).
            llm: The name of the LLM that writes the blurbs
                (``BASE_MODEL``). It leads the file name, with any path
                separator replaced, and is recorded in the header.
            prompt: The situating prompt template. Its sha256 goes in the
                header, and the first 8 hex digits in the file name.
            dataset_commit: The commit of the dataset the chunks come from.
            settings: The settings the blurbs are generated under. The
                header records ``LLM_TEMPERATURE``, ``LLM_CONTEXT_TOKENS``
                and ``CONTEXTUALIZE_MAX_TOKENS``.
        """
        prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        self.llm = llm
        self.header = {
            "llm": llm,
            "prompt_sha256": prompt_sha256,
            "dataset_commit": dataset_commit,
            "temperature": settings.LLM_TEMPERATURE,
            "llm_context_tokens": settings.LLM_CONTEXT_TOKENS,
            "contextualize_max_tokens": settings.CONTEXTUALIZE_MAX_TOKENS,
        }
        # One flat folder: a model in a subfolder of the models volume still
        # gets a file of its own here, never a folder.
        stem = llm.replace("/", "_").replace("\\", "_")
        self.path = directory / f"{stem}.{prompt_sha256[:8]}.jsonl"
        self._cached: dict[tuple[str, int], _CachedBlurb] | None = None
        self._has_header = False

    def load(self) -> dict[tuple[str, int], str]:
        """Read the cache file from disk, replacing what was in memory.

        A missing or empty file is an empty cache. A torn last line is
        dropped, with a warning, and cut off the file. A line that is not a
        blurb line is skipped, with a warning. Where a chunk has several
        lines, the last one counts.

        Returns:
            Each cached blurb by ``(document uuid, chunk index)``, whatever
            chunk text it was written for (:meth:`lookup` checks that).

        Raises:
            ValueError: If the file's first line is not this run's header.
                The message names what differs and says to delete the file
                to regenerate it.
        """
        self._cached = self._read()
        return self.blurbs()

    def lookup(self, doc_uuid: str, index: int, chunk_sha256: str) -> str | None:
        """Look up the blurb cached for one chunk's current text.

        Args:
            doc_uuid: The chunk's document uuid.
            index: The chunk's index in that document.
            chunk_sha256: The sha256 of the chunk's text as it is now.

        Returns:
            The blurb (``""`` for a cached empty one), or ``None`` when the
            chunk has none or its blurb was written for other text.

        Raises:
            ValueError: If the file's first line is not this run's header
                (on first use; see :meth:`load`).
        """
        cached = self._loaded().get((doc_uuid, index))
        if cached is None or cached.chunk_sha256 != chunk_sha256:
            return None
        return cached.blurb

    def append(self, doc_uuid: str, index: int, chunk_sha256: str, blurb: str) -> None:
        """Add one chunk's blurb to the file, and to memory.

        The line is on disk when this returns. The header goes first when
        the file has none yet. A chunk that already has a line gets
        another, which replaces the earlier one on every later read.

        Args:
            doc_uuid: The chunk's document uuid.
            index: The chunk's index in that document.
            chunk_sha256: The sha256 of the chunk text the blurb was
                written for.
            blurb: The blurb; ``""`` when the LLM returned nothing usable.

        Raises:
            ValueError: If the file's first line is not this run's header
                (on first use; see :meth:`load`), or an argument could not
                be read back (an empty uuid or hash, a negative index).
                Nothing is written either way.
        """
        cached = self._loaded()
        line = _BlurbLine(doc_uuid=doc_uuid, index=index, chunk_sha256=chunk_sha256, blurb=blurb)
        data = _encode(line.model_dump())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as file:
            # The file is empty when it is new, and when it was removed
            # since it was read.
            if not self._has_header or file.tell() == 0:
                data = _encode({_HEADER_KEY: self.header}) + data
            file.write(data)  # one write, flushed as the file closes
        self._has_header = True
        cached[(doc_uuid, index)] = _CachedBlurb(chunk_sha256=chunk_sha256, blurb=blurb)

    def blurbs(self) -> dict[tuple[str, int], str]:
        """Return every cached blurb, in the shape an ingest takes.

        Returns:
            Each blurb by ``(document uuid, chunk index)``, as a new dict.

        Raises:
            ValueError: If the file's first line is not this run's header
                (on first use; see :meth:`load`).
        """
        return {key: cached.blurb for key, cached in self._loaded().items()}

    def _loaded(self) -> dict[tuple[str, int], _CachedBlurb]:
        """Return the in-memory cache, reading the file on first use.

        Returns:
            The cached blurbs by ``(document uuid, chunk index)``.

        Raises:
            ValueError: If the file's first line is not this run's header.
        """
        if self._cached is None:
            self._cached = self._read()
        return self._cached

    def _read(self) -> dict[tuple[str, int], _CachedBlurb]:
        """Read the file, dropping a torn last line and skipping bad ones.

        Returns:
            The file's blurbs by ``(document uuid, chunk index)``; empty
            for a missing or empty file.

        Raises:
            ValueError: If the file's first line is not this run's header.
        """
        self._has_header = False
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return {}
        # A line ends at "\n" and nowhere else, and every line is written
        # whole with its newline: bytes after the last one are a torn write.
        body, _, torn = raw.rpartition(b"\n")
        if torn:
            logger.warning(
                "blurb cache %s ends in a torn line (%d bytes) — dropping it; "
                "its blurb will be generated again",
                self.path,
                len(torn),
            )
            os.truncate(self.path, len(raw) - len(torn))
        cached: dict[tuple[str, int], _CachedBlurb] = {}
        for line_no, line in enumerate(body.split(b"\n"), start=1):
            if not line.strip():
                continue
            if not self._has_header:
                self._check_header(line)
                self._has_header = True
                continue
            try:
                row = _BlurbLine.model_validate_json(line)
            except ValueError:
                logger.warning(
                    "blurb cache %s: line %d is not a blurb line — skipping it; "
                    "its blurb will be generated again",
                    self.path,
                    line_no,
                )
                continue
            cached[(row.doc_uuid, row.index)] = _CachedBlurb(
                chunk_sha256=row.chunk_sha256, blurb=row.blurb
            )
        return cached

    def _check_header(self, line: bytes) -> None:
        """Refuse a file whose first line is not this run's header.

        Args:
            line: The file's first line.

        Raises:
            ValueError: If the line is not a header, or its header differs
                from :attr:`header` in any field.
        """
        try:
            first = json.loads(line)
        except ValueError:
            first = None
        found = first.get(_HEADER_KEY) if isinstance(first, dict) else None
        if found == self.header:
            return
        if isinstance(found, dict):
            differing = sorted(
                name
                for name in found.keys() | self.header.keys()
                if name not in found or name not in self.header or found[name] != self.header[name]
            )
            detail = "; ".join(
                f"{name}: {found.get(name)!r} in the file, {self.header.get(name)!r} for this run"
                for name in differing
            )
        else:
            detail = "its first line is not a header"
        raise ValueError(
            f"{self.path}: this blurb cache was not written under this run's settings "
            f"({detail}) — delete {self.path} to regenerate"
        )


def _encode(row: dict[str, Any]) -> bytes:
    r"""Spell one line of the file.

    Args:
        row: The line's JSON object.

    Returns:
        The object as one line of ASCII JSON, with its newline. Non-ASCII
        text is ``\u``-escaped, so the line holds no byte that could end it
        early and never fails to encode.
    """
    return json.dumps(row).encode("ascii") + b"\n"
