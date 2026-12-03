"""Unit tests for the eval's blurb cache (``varagity.eval.blurbs``).

Every test works on a real cache file under ``tmp_path``. Most read it back
through a second ``BlurbCache`` on the same file, which is how a later run
meets what an earlier one left. The damaged files (a torn last line, another
run's header, a line that is not JSON) are written byte for byte. A write
that fails partway is a file whose write reaches the disk only in part
before it raises (``cut_short``), as on a full disk.
"""

import errno
import hashlib
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

import pytest

from varagity.config import get_settings
from varagity.eval.blurbs import BlurbCache

LLM = "test-llm.gguf"
PROMPT = "Situate {chunk_content} within {doc_content}."
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode()).hexdigest()
COMMIT = "ed9b068"

UUID_A, UUID_B = "a" * 64, "b" * 64
SHA_1, SHA_2 = "1" * 64, "2" * 64

# The header a cache opened by `open_cache` under `generation_settings` writes.
HEADER: dict[str, Any] = {
    "llm": LLM,
    "prompt_sha256": PROMPT_SHA256,
    "dataset_commit": COMMIT,
    "temperature": 0.6,
    "llm_context_tokens": 16384,
    "contextualize_max_tokens": 2048,
}

LOGGER = "varagity.eval.blurbs"


@pytest.fixture(autouse=True)
def generation_settings(settings_env: Callable[..., None]) -> None:
    settings_env(LLM_TEMPERATURE=0.6, LLM_CONTEXT_TOKENS=16384, CONTEXTUALIZE_MAX_TOKENS=2048)


def open_cache(directory: Path, **overrides: Any) -> BlurbCache:
    """A cache on ``directory`` for the test LLM and prompt, under the current settings."""
    arguments: dict[str, Any] = {
        "llm": LLM,
        "prompt": PROMPT,
        "dataset_commit": COMMIT,
        "settings": get_settings(),
        **overrides,
    }
    return BlurbCache(directory, **arguments)


def blurb_line(doc_uuid: str, index: int, chunk_sha256: str, blurb: str) -> dict[str, Any]:
    """One chunk's line, as the file spells it."""
    return {"doc_uuid": doc_uuid, "index": index, "chunk_sha256": chunk_sha256, "blurb": blurb}


def encoded(row: dict[str, Any]) -> bytes:
    return json.dumps(row).encode("ascii") + b"\n"


def lines_of(path: Path) -> list[Any]:
    """The file's lines, parsed, blank ones left out."""
    return [json.loads(line) for line in path.read_bytes().split(b"\n") if line.strip()]


HEADER_LINE = encoded({"header": HEADER})
LINE_A0 = encoded(blurb_line(UUID_A, 0, SHA_1, "one"))


class CutShortFile:
    """The file an append opens, on a disk that fills up partway through the write.

    Only the first ``keep`` bytes written reach the file, and then ``error``
    is raised: at ``write()``, or at the close, which is where buffered I/O
    raises it for a line that fits in the buffer.
    """

    def __init__(self, file: BinaryIO, *, keep: int, at: str, error: OSError) -> None:
        self.file, self.keep, self.at, self.error = file, keep, at, error
        self.pending = b""

    def tell(self) -> int:
        return self.file.tell()

    def write(self, data: bytes) -> int:
        self.pending += data
        if self.at == "write":
            self.cut_short()
        return len(data)

    def close(self) -> None:
        try:
            if self.at == "close":
                self.cut_short()
        finally:
            self.file.close()

    def cut_short(self) -> None:
        self.file.write(self.pending[: self.keep])
        self.file.flush()
        raise self.error

    def __enter__(self) -> "CutShortFile":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


@pytest.fixture
def cut_short(monkeypatch: pytest.MonkeyPatch) -> Callable[..., OSError]:
    """Make the next append to a cache file fail, ``at`` its open, write or close.

    Called as ``cut_short(path, keep=…, at=…)``; returns the error the append
    meets. Every other open of every file goes through untouched.
    """
    real_open = Path.open

    def arm(path: Path, *, keep: int = 0, at: str = "close") -> OSError:
        error = OSError(errno.ENOSPC, "No space left on device")
        armed = True

        def open_(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            nonlocal armed
            if not (armed and self == path and mode == "ab"):
                return real_open(self, mode, *args, **kwargs)
            armed = False
            if at == "open":
                raise error
            return CutShortFile(real_open(self, mode), keep=keep, at=at, error=error)

        monkeypatch.setattr(Path, "open", open_)
        return error

    return arm


class TestTheFile:
    def test_it_is_named_for_the_llm_and_the_prompt(self, tmp_path: Path) -> None:
        cache = open_cache(tmp_path)

        assert cache.path == tmp_path / f"{LLM}.{PROMPT_SHA256[:8]}.jsonl"
        assert cache.llm == LLM

    def test_another_llm_or_another_prompt_is_another_file(self, tmp_path: Path) -> None:
        paths = {
            open_cache(tmp_path).path,
            open_cache(tmp_path, llm="other.gguf").path,
            open_cache(tmp_path, prompt=f"{PROMPT} Briefly.").path,
        }

        assert len(paths) == 3

    def test_a_model_in_a_subfolder_still_gets_one_flat_file(self, tmp_path: Path) -> None:
        cache = open_cache(tmp_path, llm="qwen/q8\\model.gguf")

        assert cache.path == tmp_path / f"qwen_q8_model.gguf.{PROMPT_SHA256[:8]}.jsonl"
        # The header keeps the name as it is configured.
        assert cache.header["llm"] == "qwen/q8\\model.gguf"

    def test_the_header_records_what_writes_the_blurbs(self, tmp_path: Path) -> None:
        assert open_cache(tmp_path).header == HEADER

    def test_naming_it_reads_and_writes_nothing(self, tmp_path: Path) -> None:
        cache = open_cache(tmp_path / "blurbs")

        assert not (tmp_path / "blurbs").exists()
        assert cache.blurbs() == {}  # and a missing folder is an empty cache
        assert not (tmp_path / "blurbs").exists()


class TestAppend:
    def test_the_first_append_creates_the_folder_and_writes_the_header_first(
        self, tmp_path: Path
    ) -> None:
        cache = open_cache(tmp_path / "data" / "blurbs")

        cache.append(UUID_A, 0, SHA_1, "Opens the decoder.")

        assert cache.path.read_bytes() == (
            encoded({"header": HEADER})
            + encoded(blurb_line(UUID_A, 0, SHA_1, "Opens the decoder."))
        )

    def test_each_line_is_on_disk_when_append_returns(self, tmp_path: Path) -> None:
        cache = open_cache(tmp_path)

        cache.append(UUID_A, 0, SHA_1, "one")
        assert lines_of(cache.path) == [{"header": HEADER}, blurb_line(UUID_A, 0, SHA_1, "one")]

        cache.append(UUID_B, 4, SHA_2, "two")
        # The header is written once; the file only grows.
        assert lines_of(cache.path) == [
            {"header": HEADER},
            blurb_line(UUID_A, 0, SHA_1, "one"),
            blurb_line(UUID_B, 4, SHA_2, "two"),
        ]

    def test_append_keeps_memory_in_step_with_the_file(self, tmp_path: Path) -> None:
        cache = open_cache(tmp_path)

        cache.append(UUID_A, 0, SHA_1, "one")

        assert cache.lookup(UUID_A, 0, SHA_1) == "one"
        assert cache.blurbs() == {(UUID_A, 0): "one"}

    def test_the_file_is_ascii_and_a_blurb_never_ends_its_line_early(self, tmp_path: Path) -> None:
        blurb = "Größe in m² a second line\nand a third \U0001d11e"
        cache = open_cache(tmp_path)

        cache.append(UUID_A, 0, SHA_1, blurb)

        raw = cache.path.read_bytes()
        assert raw.isascii()
        assert raw.count(b"\n") == 2  # the header's and the blurb's
        assert open_cache(tmp_path).load() == {(UUID_A, 0): blurb}

    @pytest.mark.parametrize(
        ("doc_uuid", "index", "chunk_sha256"),
        [("", 0, SHA_1), (UUID_A, -1, SHA_1), (UUID_A, 0, "")],
        ids=["an empty uuid", "a negative index", "an empty hash"],
    )
    def test_a_line_that_could_not_be_read_back_is_not_written(
        self, tmp_path: Path, doc_uuid: str, index: int, chunk_sha256: str
    ) -> None:
        cache = open_cache(tmp_path)

        with pytest.raises(ValueError):
            cache.append(doc_uuid, index, chunk_sha256, "a blurb")

        assert not cache.path.exists()
        assert cache.blurbs() == {}

    def test_a_file_removed_after_it_was_read_gets_its_header_again(self, tmp_path: Path) -> None:
        cache = open_cache(tmp_path)
        cache.append(UUID_A, 0, SHA_1, "one")
        cache.path.unlink()

        cache.append(UUID_A, 1, SHA_2, "two")

        assert lines_of(cache.path) == [{"header": HEADER}, blurb_line(UUID_A, 1, SHA_2, "two")]


class TestAFailedAppend:
    """A write that fails partway, then the retry on the same cache.

    The eval flow's task retries a document on the very cache object whose
    append failed, and that object answers from memory: nothing the failed
    write left may reach the retry's line.
    """

    @pytest.mark.parametrize("at", ["write", "close"])
    @pytest.mark.parametrize(
        "keep",
        [30, len(HEADER_LINE) + 40, len(HEADER_LINE) + len(LINE_A0) - 1],
        ids=["inside the header", "inside the line", "all but the newline"],
    )
    def test_a_new_files_first_append_and_its_retry_leave_one_header_and_the_line(
        self, tmp_path: Path, cut_short: Callable[..., OSError], keep: int, at: str
    ) -> None:
        cache = open_cache(tmp_path)
        cut_short(cache.path, keep=keep, at=at)

        with pytest.raises(OSError):
            cache.append(UUID_A, 0, SHA_1, "one")
        assert cache.lookup(UUID_A, 0, SHA_1) is None  # so the retry generates it again
        cache.append(UUID_A, 0, SHA_1, "one")

        assert cache.path.read_bytes() == HEADER_LINE + LINE_A0
        assert open_cache(tmp_path).load() == {(UUID_A, 0): "one"}

    @pytest.mark.parametrize("at", ["write", "close"])
    def test_an_append_mid_file_and_its_retry_leave_no_merged_line(
        self, tmp_path: Path, cut_short: Callable[..., OSError], at: str
    ) -> None:
        cache = open_cache(tmp_path)
        cache.append(UUID_A, 0, SHA_1, "one")
        cache.append(UUID_A, 1, SHA_1, "two")
        before = cache.path.read_bytes()
        cut_short(cache.path, keep=40, at=at)

        with pytest.raises(OSError):
            cache.append(UUID_B, 0, SHA_2, "three")
        assert cache.path.read_bytes() == before  # cut back off the file
        assert cache.lookup(UUID_B, 0, SHA_2) is None
        cache.append(UUID_B, 0, SHA_2, "three")

        assert cache.path.read_bytes() == before + encoded(blurb_line(UUID_B, 0, SHA_2, "three"))
        assert open_cache(tmp_path).load() == {
            (UUID_A, 0): "one",
            (UUID_A, 1): "two",
            (UUID_B, 0): "three",
        }

    @pytest.mark.parametrize("at", ["open", "write", "close"])
    def test_it_raises_its_own_error_and_reads_the_file_again_on_the_next_use(
        self, tmp_path: Path, cut_short: Callable[..., OSError], at: str
    ) -> None:
        cache = open_cache(tmp_path)
        cache.append(UUID_A, 0, SHA_1, "one")
        before = cache.path.read_bytes()
        error = cut_short(cache.path, keep=10, at=at)

        with pytest.raises(OSError) as raised:
            cache.append(UUID_B, 0, SHA_2, "two")

        assert raised.value is error
        assert cache.path.read_bytes() == before
        # Memory was forgotten: a line written behind the cache's back since
        # is there on its next use.
        open_cache(tmp_path).append(UUID_B, 1, SHA_2, "three")
        assert cache.blurbs() == {(UUID_A, 0): "one", (UUID_B, 1): "three"}

    def test_a_cut_that_fails_too_leaves_the_write_error_and_the_next_read_drops_the_rest(
        self,
        tmp_path: Path,
        cut_short: Callable[..., OSError],
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        cache = open_cache(tmp_path)
        cache.append(UUID_A, 0, SHA_1, "one")
        before = cache.path.read_bytes()
        line = encoded(blurb_line(UUID_B, 0, SHA_2, "two"))
        error = cut_short(cache.path, keep=40, at="close")

        def refuse(path: Any, length: int) -> None:
            raise PermissionError(errno.EACCES, "Permission denied")

        with monkeypatch.context() as patched, caplog.at_level(logging.WARNING, logger=LOGGER):
            patched.setattr(os, "truncate", refuse)
            with pytest.raises(OSError) as raised:
                cache.append(UUID_B, 0, SHA_2, "two")

        assert raised.value is error
        assert "a failed append could not be cut back off the file" in caplog.text
        assert cache.path.read_bytes() == before + line[:40]
        # The retry reads the file again, which cuts the torn line off first.
        cache.append(UUID_B, 0, SHA_2, "two")
        assert cache.path.read_bytes() == before + line

    def test_the_retry_still_ends_a_last_line_that_lost_its_newline(
        self, tmp_path: Path, cut_short: Callable[..., OSError]
    ) -> None:
        unterminated = HEADER_LINE + LINE_A0[:-1]
        cache = open_cache(tmp_path)
        cache.path.write_bytes(unterminated)
        cut_short(cache.path, keep=1, at="close")  # the newline that ends line 2 gets out

        with pytest.raises(OSError):
            cache.append(UUID_B, 0, SHA_2, "two")
        assert cache.path.read_bytes() == unterminated
        cache.append(UUID_B, 0, SHA_2, "two")

        assert cache.path.read_bytes() == HEADER_LINE + LINE_A0 + encoded(
            blurb_line(UUID_B, 0, SHA_2, "two")
        )


class TestReadingItBack:
    def test_a_later_run_reads_what_an_earlier_one_wrote(self, tmp_path: Path) -> None:
        earlier = open_cache(tmp_path)
        earlier.append(UUID_A, 0, SHA_1, "one")
        earlier.append(UUID_B, 3, SHA_2, "two")

        later = open_cache(tmp_path)

        assert later.load() == {(UUID_A, 0): "one", (UUID_B, 3): "two"}
        assert later.blurbs() == {(UUID_A, 0): "one", (UUID_B, 3): "two"}

    @pytest.mark.parametrize(
        "content", [None, b"", b"\n\n  \n"], ids=["missing", "empty", "blank lines only"]
    )
    def test_a_file_with_nothing_in_it_is_an_empty_cache_that_still_gets_its_header(
        self, tmp_path: Path, content: bytes | None
    ) -> None:
        cache = open_cache(tmp_path)
        if content is not None:
            cache.path.write_bytes(content)

        assert cache.load() == {}
        cache.append(UUID_A, 0, SHA_1, "one")

        assert lines_of(cache.path) == [{"header": HEADER}, blurb_line(UUID_A, 0, SHA_1, "one")]
        assert open_cache(tmp_path).load() == {(UUID_A, 0): "one"}

    def test_a_chunk_written_twice_reads_as_its_later_line(self, tmp_path: Path) -> None:
        cache = open_cache(tmp_path)
        cache.append(UUID_A, 0, SHA_1, "for the old text")

        cache.append(UUID_A, 0, SHA_2, "for the new text")

        for reader in (cache, open_cache(tmp_path)):
            assert reader.blurbs() == {(UUID_A, 0): "for the new text"}
            assert reader.lookup(UUID_A, 0, SHA_2) == "for the new text"
            assert reader.lookup(UUID_A, 0, SHA_1) is None
        # Append-only: the earlier line is still in the file.
        assert len(lines_of(cache.path)) == 3

    def test_load_reads_the_file_again_and_the_other_methods_answer_from_memory(
        self, tmp_path: Path
    ) -> None:
        reader = open_cache(tmp_path)
        assert reader.load() == {}
        open_cache(tmp_path).append(UUID_A, 0, SHA_1, "one")  # written behind the reader's back

        assert reader.blurbs() == {}
        assert reader.lookup(UUID_A, 0, SHA_1) is None
        assert reader.load() == {(UUID_A, 0): "one"}
        assert reader.lookup(UUID_A, 0, SHA_1) == "one"

    def test_blurbs_hands_out_a_dict_of_its_own(self, tmp_path: Path) -> None:
        cache = open_cache(tmp_path)
        cache.append(UUID_A, 0, SHA_1, "one")

        cache.blurbs().clear()
        cache.load().clear()

        assert cache.blurbs() == {(UUID_A, 0): "one"}


class TestLookup:
    def test_a_blurb_is_found_under_the_hash_of_the_text_it_was_written_for(
        self, tmp_path: Path
    ) -> None:
        open_cache(tmp_path).append(UUID_A, 2, SHA_1, "one")

        assert open_cache(tmp_path).lookup(UUID_A, 2, SHA_1) == "one"

    def test_a_blurb_written_for_other_chunk_text_is_a_miss(self, tmp_path: Path) -> None:
        open_cache(tmp_path).append(UUID_A, 2, SHA_1, "one")
        later = open_cache(tmp_path)

        assert later.lookup(UUID_A, 2, SHA_2) is None
        # It is still in the file, and `blurbs()` still lists it: the fill replaces it.
        assert later.blurbs() == {(UUID_A, 2): "one"}

    def test_a_chunk_without_a_line_is_a_miss(self, tmp_path: Path) -> None:
        open_cache(tmp_path).append(UUID_A, 2, SHA_1, "one")
        later = open_cache(tmp_path)

        assert later.lookup(UUID_A, 3, SHA_1) is None
        assert later.lookup(UUID_B, 2, SHA_1) is None

    def test_an_empty_blurb_is_a_hit(self, tmp_path: Path) -> None:
        """The LLM was asked and returned nothing usable; asking again would never end."""
        open_cache(tmp_path).append(UUID_A, 0, SHA_1, "")
        later = open_cache(tmp_path)

        assert later.lookup(UUID_A, 0, SHA_1) == ""
        assert later.blurbs() == {(UUID_A, 0): ""}


class TestADamagedFile:
    def test_a_torn_last_line_is_dropped_with_a_warning_and_cut_off_the_file(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        cache = open_cache(tmp_path)
        cache.append(UUID_A, 0, SHA_1, "one")
        whole = cache.path.read_bytes()
        torn = encoded(blurb_line(UUID_B, 1, SHA_2, "two"))[:40]
        cache.path.write_bytes(whole + torn)

        later = open_cache(tmp_path)
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            assert later.load() == {(UUID_A, 0): "one"}

        assert "ends in a torn line (40 bytes)" in caplog.text
        assert later.lookup(UUID_B, 1, SHA_2) is None
        assert later.path.read_bytes() == whole

    def test_the_append_after_a_torn_line_starts_on_a_line_of_its_own(self, tmp_path: Path) -> None:
        cache = open_cache(tmp_path)
        cache.append(UUID_A, 0, SHA_1, "one")
        with cache.path.open("ab") as file:
            file.write(encoded(blurb_line(UUID_B, 1, SHA_2, "two"))[:40])

        later = open_cache(tmp_path)
        later.append(UUID_B, 1, SHA_2, "two, generated again")

        assert lines_of(later.path) == [
            {"header": HEADER},
            blurb_line(UUID_A, 0, SHA_1, "one"),
            blurb_line(UUID_B, 1, SHA_2, "two, generated again"),
        ]

    def test_a_whole_last_line_whose_newline_an_editor_deleted_is_kept(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Deleting the last line from the end of the one before takes its newline too."""
        cache = open_cache(tmp_path)
        for index, blurb in enumerate(["zero", "one", "two"]):
            cache.append(UUID_A, index, SHA_1, blurb)
        edited = cache.path.read_bytes().rsplit(b"\n", 2)[0]  # line 2 deleted, and line 1's newline
        cache.path.write_bytes(edited)

        later = open_cache(tmp_path)
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            assert later.load() == {(UUID_A, 0): "zero", (UUID_A, 1): "one"}

        assert caplog.records == []
        assert later.path.read_bytes() == edited  # reading it changes nothing
        later.append(UUID_A, 2, SHA_1, "two, generated again")
        # The append ends line 1 before it writes its own.
        assert later.path.read_bytes() == edited + b"\n" + encoded(
            blurb_line(UUID_A, 2, SHA_1, "two, generated again")
        )
        assert open_cache(tmp_path).load() == {
            (UUID_A, 0): "zero",
            (UUID_A, 1): "one",
            (UUID_A, 2): "two, generated again",
        }

    def test_a_header_alone_without_its_newline_is_kept(self, tmp_path: Path) -> None:
        cache = open_cache(tmp_path)
        cache.path.write_bytes(HEADER_LINE[:-1])

        assert cache.load() == {}
        assert cache.path.read_bytes() == HEADER_LINE[:-1]

        cache.append(UUID_A, 0, SHA_1, "one")
        assert cache.path.read_bytes() == HEADER_LINE + LINE_A0

    def test_a_torn_header_is_an_empty_cache(self, tmp_path: Path) -> None:
        cache = open_cache(tmp_path)
        cache.path.write_bytes(encoded({"header": HEADER})[:30])

        assert cache.load() == {}
        assert cache.path.read_bytes() == b""

        cache.append(UUID_A, 0, SHA_1, "one")
        assert lines_of(cache.path) == [{"header": HEADER}, blurb_line(UUID_A, 0, SHA_1, "one")]

    def test_a_line_that_is_not_a_blurb_line_is_skipped_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        cache = open_cache(tmp_path)
        cache.append(UUID_A, 0, SHA_1, "one")
        with cache.path.open("ab") as file:
            file.write(b"{not json\n")
            file.write(encoded({**blurb_line(UUID_A, 1, SHA_1, "index as text"), "index": "1"}))
            file.write(encoded({"doc_uuid": UUID_A, "index": 2, "chunk_sha256": SHA_1}))
            file.write(encoded(blurb_line(UUID_B, 0, SHA_2, "two")))

        later = open_cache(tmp_path)
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            loaded = later.load()

        # The lines around the bad ones are kept.
        assert loaded == {(UUID_A, 0): "one", (UUID_B, 0): "two"}
        warnings = [record.getMessage() for record in caplog.records]
        assert [message.split(": ", 1)[1].split(" is not")[0] for message in warnings] == [
            "line 3",
            "line 4",
            "line 5",
        ]
        assert all("is not a blurb line" in message for message in warnings)
        # Their chunks are misses, so a fill writes them again.
        assert later.lookup(UUID_A, 1, SHA_1) is None
        assert later.lookup(UUID_A, 2, SHA_1) is None


class TestAnotherRunsFile:
    """A header that is not this run's: the file is refused, and never written to."""

    @pytest.mark.parametrize(
        ("setting", "value", "detail"),
        [
            ("LLM_TEMPERATURE", 0.2, "temperature: 0.6 in the file, 0.2 for this run"),
            (
                "LLM_CONTEXT_TOKENS",
                32768,
                "llm_context_tokens: 16384 in the file, 32768 for this run",
            ),
            (
                "CONTEXTUALIZE_MAX_TOKENS",
                1024,
                "contextualize_max_tokens: 2048 in the file, 1024 for this run",
            ),
        ],
    )
    def test_blurbs_generated_under_other_settings_are_refused(
        self,
        tmp_path: Path,
        settings_env: Callable[..., None],
        setting: str,
        value: float,
        detail: str,
    ) -> None:
        open_cache(tmp_path).append(UUID_A, 0, SHA_1, "one")
        settings_env(**{setting: value})
        cache = open_cache(tmp_path)
        before = cache.path.read_bytes()

        with pytest.raises(ValueError) as refused:
            cache.load()

        message = str(refused.value)
        assert message.startswith(f"{cache.path}: this blurb cache was not written under")
        assert f"({detail})" in message
        assert message.endswith(f"delete {cache.path} to regenerate")
        # Every other way in is refused too, and nothing is written.
        for use in (
            lambda: cache.lookup(UUID_A, 0, SHA_1),
            lambda: cache.blurbs(),
            lambda: cache.append(UUID_B, 0, SHA_2, "two"),
        ):
            with pytest.raises(ValueError, match="to regenerate"):
                use()
        assert cache.path.read_bytes() == before

    @pytest.mark.parametrize(
        "content",
        [
            encoded({"header": {**HEADER, "temperature": 0.7}})
            + LINE_A0
            + encoded(blurb_line(UUID_B, 0, SHA_2, "two"))[:40],
            encoded({"header": {**HEADER, "temperature": 0.7}}) + LINE_A0[:-1],
            encoded({"header": {**HEADER, "temperature": 0.7}})[:-1],
            b"{not json\n" + LINE_A0[:40],
        ],
        ids=[
            "a torn last line",
            "a last line without its newline",
            "a header alone without its newline",
            "no header, then a torn line",
        ],
    )
    def test_a_refused_file_is_left_byte_for_byte_whatever_it_ends_in(
        self, tmp_path: Path, content: bytes
    ) -> None:
        """The header is checked before anything is cut off the file."""
        cache = open_cache(tmp_path)
        cache.path.write_bytes(content)

        for use in (
            cache.load,
            lambda: cache.lookup(UUID_A, 0, SHA_1),
            cache.blurbs,
            lambda: cache.append(UUID_B, 1, SHA_2, "three"),
        ):
            with pytest.raises(ValueError, match="to regenerate"):
                use()

        assert cache.path.read_bytes() == content

    def test_blurbs_for_another_dataset_commit_are_refused(self, tmp_path: Path) -> None:
        open_cache(tmp_path).append(UUID_A, 0, SHA_1, "one")

        with pytest.raises(
            ValueError, match="dataset_commit: 'ed9b068' in the file, '0000000' for this run"
        ):
            open_cache(tmp_path, dataset_commit="0000000").load()

    def test_a_file_copied_under_another_models_name_is_refused(self, tmp_path: Path) -> None:
        written = open_cache(tmp_path)
        written.append(UUID_A, 0, SHA_1, "one")
        renamed = open_cache(tmp_path, llm="other.gguf")
        renamed.path.write_bytes(written.path.read_bytes())

        with pytest.raises(
            ValueError, match="llm: 'test-llm.gguf' in the file, 'other.gguf' for this run"
        ):
            renamed.load()

    def test_every_differing_field_is_named(
        self, tmp_path: Path, settings_env: Callable[..., None]
    ) -> None:
        open_cache(tmp_path).append(UUID_A, 0, SHA_1, "one")
        settings_env(LLM_TEMPERATURE=0.2, LLM_CONTEXT_TOKENS=32768)

        with pytest.raises(ValueError) as refused:
            open_cache(tmp_path).load()

        assert (
            "(llm_context_tokens: 16384 in the file, 32768 for this run; "
            "temperature: 0.6 in the file, 0.2 for this run)"
        ) in str(refused.value)

    @pytest.mark.parametrize(
        ("header", "detail"),
        [
            (
                {name: value for name, value in HEADER.items() if name != "temperature"},
                "temperature: None in the file, 0.6 for this run",
            ),
            ({**HEADER, "seed": 7}, "seed: 7 in the file, None for this run"),
        ],
        ids=["a field short", "a field over"],
    )
    def test_a_header_of_another_shape_is_refused(
        self, tmp_path: Path, header: dict[str, Any], detail: str
    ) -> None:
        cache = open_cache(tmp_path)
        cache.path.write_bytes(encoded({"header": header}))

        with pytest.raises(ValueError) as refused:
            cache.load()

        assert f"({detail})" in str(refused.value)

    @pytest.mark.parametrize(
        "first_line",
        [
            b"{not json",
            encoded(blurb_line(UUID_A, 0, SHA_1, "one")).rstrip(b"\n"),
            b'["header"]',
            b'{"header": "v1"}',
        ],
        ids=["not JSON", "a blurb line", "not an object", "a header that is not an object"],
    )
    def test_a_file_that_does_not_open_with_a_header_is_refused(
        self, tmp_path: Path, first_line: bytes
    ) -> None:
        cache = open_cache(tmp_path)
        content = first_line + b"\n" + encoded(blurb_line(UUID_A, 1, SHA_1, "two"))
        cache.path.write_bytes(content)

        with pytest.raises(ValueError, match="its first line is not a header") as refused:
            cache.load()

        assert str(refused.value).endswith(f"delete {cache.path} to regenerate")
        with pytest.raises(ValueError, match="to regenerate"):
            cache.append(UUID_B, 0, SHA_2, "two")
        assert cache.path.read_bytes() == content
