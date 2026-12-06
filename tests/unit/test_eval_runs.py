"""Unit tests for the read side of the saved eval runs (``varagity.eval.runs``).

The run files are built from the hand-built documents in
``test_cli_eval.py`` — the exact shapes each eval writes — plus the fields
those leave out (``timestamp``, and the corpus path the writers record), so
what is under test is how each kind of file becomes one row of the list.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.unit.test_cli_eval import chat_doc, cookbook_doc, graph_doc, matrix_doc, ocr_doc
from varagity.eval import runs
from varagity.eval.evaluate import write_results
from varagity.eval.runs import (
    CHART_KINDS,
    RUN_NAME,
    UNKNOWN_KIND,
    UNREADABLE_KIND,
    RunSummary,
    RunUnreadableError,
    is_chartable,
    list_runs,
    load_run,
    newest_chartable,
    run_path,
    summarize_run,
)

COOKBOOK_RUN = "20261203T224004Z-cookbook"


def write_run(results_dir: Path, name: str, document: Any) -> Path:
    """Save ``document`` as ``write_results`` does: indented JSON plus a newline."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{name}.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path


def stamped(document: dict[str, Any], name: str, **extra: Any) -> dict[str, Any]:
    """``document`` with the ``timestamp`` its writer gives it (inside its name's second)."""
    stamp = datetime.strptime(name[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    timestamp = stamp + timedelta(microseconds=430108)
    return {**document, "timestamp": timestamp.isoformat(), **extra}


def only(results_dir: Path) -> RunSummary:
    (summary,) = list_runs(results_dir)
    return summary


class TestSummaryPerKind:
    def test_matrix(self, tmp_path: Path) -> None:
        name = "20261202T195022Z-matrix"
        path = write_run(
            tmp_path, name, stamped(matrix_doc(), name, corpus="tests/fixtures/corpus")
        )
        assert only(tmp_path) == RunSummary(
            name=name,
            kind="retrieval_matrix",
            timestamp=datetime(2026, 12, 2, 19, 50, 22, 430108, tzinfo=UTC),
            corpus="tests/fixtures/corpus",
            n_queries=11,
            chartable=True,
            size_bytes=path.stat().st_size,
        )

    def test_cookbook_names_its_dataset_before_its_local_folder(self, tmp_path: Path) -> None:
        document = stamped(cookbook_doc(), COOKBOOK_RUN, corpus="data/eval/cookbook")
        write_run(tmp_path, COOKBOOK_RUN, document)
        summary = only(tmp_path)
        assert summary.kind == "cookbook_retrieval"
        assert summary.corpus == "anthropics/claude-cookbooks@ed9b068"
        assert summary.n_queries == 248
        assert summary.chartable is True

    def test_chat_counts_its_turns(self, tmp_path: Path) -> None:
        name = "20260719T081214Z-chat"
        document = stamped(
            chat_doc(),
            name,
            corpus="tests/fixtures/corpus",
            conversations_dir="tests/fixtures/conversations",
        )
        write_run(tmp_path, name, document)
        summary = only(tmp_path)
        assert summary.kind == "chat_eval"
        assert summary.corpus == "tests/fixtures/corpus"
        assert summary.n_queries == 4  # n_turns
        assert summary.chartable is False

    def test_ocr_counts_its_scanned_queries(self, tmp_path: Path) -> None:
        name = "20260711T172924Z-ocr"
        write_run(tmp_path, name, stamped(ocr_doc(), name, corpus="tests/fixtures/corpus"))
        summary = only(tmp_path)
        assert summary.kind == "ocr_benchmark"
        assert summary.n_queries == 4  # n_scanned_queries
        assert summary.chartable is False

    def test_graph_falls_through_its_corpus_dict_to_the_stem(self, tmp_path: Path) -> None:
        name = "20260803T142803Z-graph"
        write_run(tmp_path, name, stamped(graph_doc(), name))
        summary = only(tmp_path)
        assert summary.kind == "graph_eval"
        assert summary.corpus == "smoke"  # corpus_stem: "corpus" holds statistics
        assert summary.n_queries == 3
        assert summary.chartable is False

    def test_an_old_graph_file_names_no_corpus(self, tmp_path: Path) -> None:
        name = "20260727T064146Z-graph"
        document = stamped(graph_doc(), name)
        del document["corpus_stem"]
        write_run(tmp_path, name, document)
        assert only(tmp_path).corpus is None


class TestFieldFallbacks:
    @pytest.mark.parametrize(
        ("fields", "corpus"),
        [
            ({"dataset": {"repo": "owner/repo"}, "corpus": "local"}, "owner/repo"),
            ({"dataset": {"commit": "abc"}, "corpus": "local"}, "local"),
            ({"dataset": "owner/repo", "corpus": "local"}, "local"),
            ({"corpus": "", "conversations_dir": "convos"}, "convos"),
            ({"corpus": {"messages": 3}, "conversations_dir": "convos"}, "convos"),
            ({"corpus_stem": "full-mt500"}, "full-mt500"),
            ({"corpus_stem": 7}, None),
            ({}, None),
        ],
    )
    def test_corpus_precedence(self, fields: dict[str, Any], corpus: str | None) -> None:
        summary = summarize_run(COOKBOOK_RUN, {"kind": "chat_eval", **fields}, size_bytes=1)
        assert summary.corpus == corpus

    @pytest.mark.parametrize(
        ("fields", "n_queries"),
        [
            ({"n_queries": 3, "n_turns": 21, "n_scanned_queries": 4}, 3),
            ({"n_turns": 21, "n_scanned_queries": 4}, 21),
            ({"n_scanned_queries": 4}, 4),
            ({"n_queries": True, "n_turns": 21}, 21),  # a boolean is not a count
            ({"n_queries": "248"}, None),
            ({}, None),
        ],
    )
    def test_question_count_precedence(self, fields: dict[str, Any], n_queries: int | None) -> None:
        summary = summarize_run(COOKBOOK_RUN, {"kind": "chat_eval", **fields}, size_bytes=1)
        assert summary.n_queries == n_queries

    def test_a_timestamp_with_an_offset_reads_in_utc(self) -> None:
        document = {"kind": "chat_eval", "timestamp": "2026-12-03T17:40:04-05:00"}
        summary = summarize_run(COOKBOOK_RUN, document, size_bytes=1)
        assert summary.timestamp == datetime(2026, 12, 3, 22, 40, 4, tzinfo=UTC)
        assert summary.timestamp.utcoffset() == timedelta(0)

    def test_a_naive_timestamp_reads_as_utc(self) -> None:
        document = {"kind": "chat_eval", "timestamp": "2026-12-03T22:40:04"}
        summary = summarize_run(COOKBOOK_RUN, document, size_bytes=1)
        assert summary.timestamp == datetime(2026, 12, 3, 22, 40, 4, tzinfo=UTC)
        assert summary.timestamp.tzinfo == UTC

    @pytest.mark.parametrize("timestamp", [None, "yesterday", 1733265604, ""])
    def test_no_readable_timestamp_falls_back_to_the_name(self, timestamp: Any) -> None:
        document = {"kind": "chat_eval", "timestamp": timestamp}
        summary = summarize_run(COOKBOOK_RUN, document, size_bytes=1)
        assert summary.timestamp == datetime(2026, 12, 3, 22, 40, 4, tzinfo=UTC)

    def test_an_object_without_a_kind_is_unknown(self) -> None:
        summary = summarize_run(COOKBOOK_RUN, {"kind": 3, "n_queries": 5}, size_bytes=9)
        assert summary.kind == UNKNOWN_KIND
        assert summary.n_queries == 5
        assert summary.chartable is False

    def test_a_name_that_is_not_a_run_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not an eval run name"):
            summarize_run("notes", {"kind": "chat_eval"}, size_bytes=1)


class TestChartable:
    def test_the_chart_kinds(self) -> None:
        assert sorted(CHART_KINDS) == ["cookbook_retrieval", "retrieval_matrix"]

    def test_matrix_and_cookbook_runs_from_the_strategy_table_are_charted(self) -> None:
        assert is_chartable(matrix_doc())
        assert is_chartable(cookbook_doc())

    def test_a_matrix_from_before_the_strategy_table_is_not(self) -> None:
        """No indexes, and configs that carry only their scores."""
        document = matrix_doc()
        del document["indexes"]
        document["configs"] = {
            key: {"recall": config["recall"], "pass": config["pass"]}
            for key, config in document["configs"].items()
        }
        assert not is_chartable(document)

    @pytest.mark.parametrize("missing", ["label", "index"])
    def test_one_config_without_its_label_or_index_is_enough_to_refuse(self, missing: str) -> None:
        document = cookbook_doc()
        last = list(document["configs"])[-1]
        del document["configs"][last][missing]
        assert not is_chartable(document)

    @pytest.mark.parametrize(
        "indexes",
        [None, [], {"contextual": "Contextual"}, [{"key": "contextual"}], ["contextual"]],
    )
    def test_the_index_groups_must_be_listed_with_their_labels(self, indexes: Any) -> None:
        document = matrix_doc()
        document["indexes"] = indexes
        assert not is_chartable(document)

    @pytest.mark.parametrize("configs", [None, {}, [], {"semantic_contextual": "0.9"}])
    def test_the_configs_must_be_objects(self, configs: Any) -> None:
        document = matrix_doc()
        document["configs"] = configs
        assert not is_chartable(document)

    @pytest.mark.parametrize("document", [chat_doc(), ocr_doc(), graph_doc()])
    def test_other_kinds_never_are(self, document: dict[str, Any]) -> None:
        # Even with the strategy table's fields grafted on.
        table = matrix_doc()
        grafted = {**document, "indexes": table["indexes"], "configs": table["configs"]}
        assert not is_chartable(grafted)


class TestListing:
    def test_newest_first(self, tmp_path: Path) -> None:
        names = [
            "20260711T172629Z-matrix",
            "20261203T224004Z-cookbook",
            "20260719T080009Z-chat",
            "20261202T195022Z-matrix",
            "20260803T142803Z-graph",
        ]
        for name in names:
            write_run(tmp_path, name, {"kind": "chat_eval"})
        assert [summary.name for summary in list_runs(tmp_path)] == sorted(names, reverse=True)

    def test_a_missing_folder_lists_nothing(self, tmp_path: Path) -> None:
        assert list_runs(tmp_path / "results") == []

    def test_an_empty_folder_lists_nothing(self, tmp_path: Path) -> None:
        assert list_runs(tmp_path) == []

    def test_only_files_named_like_runs_list(self, tmp_path: Path) -> None:
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        (tmp_path / ".gitkeep").write_bytes(b"")
        (tmp_path / "notes.txt").write_text("not a run", encoding="utf-8")
        for stray in (
            "20261203T224004Z-cookbook.json.bak",  # a backup copy
            "20261203T224004Z-Cookbook.json",  # the tag is lower case
            "20261203T224004Z-cookbook.JSON",
            "20261203T224004-cookbook.json",  # no Z
            "20261203T224004Z-cookbook-copy.json",
            "20261399T999999Z-matrix.json",  # stamp-shaped, but no such moment
            "latest.json",
        ):
            (tmp_path / stray).write_text("{}", encoding="utf-8")
        (tmp_path / "20261203T230000Z-folder.json").mkdir()  # a directory, not a file
        assert [summary.name for summary in list_runs(tmp_path)] == [COOKBOOK_RUN]

    def test_a_symlink_out_of_the_folder_does_not_list(self, tmp_path: Path) -> None:
        results_dir = tmp_path / "results"
        outside = write_run(tmp_path, "20261203T224004Z-elsewhere", {"kind": "chat_eval"})
        results_dir.mkdir()
        (results_dir / "20261203T224004Z-linked.json").symlink_to(outside)
        assert list_runs(results_dir) == []

    def test_a_symlink_inside_the_folder_lists(self, tmp_path: Path) -> None:
        target = write_run(tmp_path, COOKBOOK_RUN, {"kind": "chat_eval"})
        (tmp_path / "20261203T230000Z-chat.json").symlink_to(target)
        assert [summary.name for summary in list_runs(tmp_path)] == [
            "20261203T230000Z-chat",
            COOKBOOK_RUN,
        ]


class TestNewestChartable:
    def test_skips_newer_runs_the_page_cannot_chart(self, tmp_path: Path) -> None:
        write_run(
            tmp_path, "20261202T195022Z-matrix", stamped(matrix_doc(), "20261202T195022Z-matrix")
        )
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        write_run(tmp_path, "20261204T080000Z-chat", stamped(chat_doc(), "20261204T080000Z-chat"))
        old_matrix = {key: value for key, value in matrix_doc().items() if key != "indexes"}
        write_run(tmp_path, "20261205T080000Z-matrix", old_matrix)  # before the strategy table
        newest = newest_chartable(tmp_path)
        assert newest is not None
        assert newest.name == COOKBOOK_RUN
        assert newest == next(s for s in list_runs(tmp_path) if s.name == COOKBOOK_RUN)

    def test_none_when_no_run_is_charted(self, tmp_path: Path) -> None:
        write_run(tmp_path, "20261204T080000Z-chat", stamped(chat_doc(), "20261204T080000Z-chat"))
        write_run(tmp_path, "20261204T090000Z-ocr", ocr_doc())
        assert newest_chartable(tmp_path) is None

    def test_none_for_a_missing_folder(self, tmp_path: Path) -> None:
        assert newest_chartable(tmp_path / "results") is None


class TestUnreadableRuns:
    def test_a_half_written_run_still_lists(self, tmp_path: Path) -> None:
        name = "20261203T230000Z-cookbook"
        full = json.dumps(stamped(cookbook_doc(), COOKBOOK_RUN), indent=2)
        (tmp_path / f"{name}.json").write_text(full[:100], encoding="utf-8")
        assert only(tmp_path) == RunSummary(
            name=name,
            kind=UNREADABLE_KIND,
            timestamp=datetime(2026, 12, 3, 23, 0, 0, tzinfo=UTC),
            corpus=None,
            n_queries=None,
            chartable=False,
            size_bytes=100,
        )

    @pytest.mark.parametrize(
        "content",
        [b"", b"[1, 2, 3]", b'"a string"', b"null", b"\xff\xfe\x00garbage", b"[" * 100_000],
    )
    def test_anything_but_a_json_object_is_unreadable(self, tmp_path: Path, content: bytes) -> None:
        (tmp_path / f"{COOKBOOK_RUN}.json").write_bytes(content)
        summary = only(tmp_path)
        assert summary.kind == UNREADABLE_KIND
        assert summary.size_bytes == len(content)

    def test_a_file_that_cannot_be_read_is_skipped_with_a_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        write_run(tmp_path, COOKBOOK_RUN, {"kind": "cookbook_retrieval"})
        write_run(tmp_path, "20261203T230000Z-chat", {"kind": "chat_eval"})
        read_bytes = Path.read_bytes

        def deny_the_cookbook(path: Path) -> bytes:
            if path.name.startswith(COOKBOOK_RUN):
                raise PermissionError(13, "Permission denied", str(path))
            return read_bytes(path)

        monkeypatch.setattr(Path, "read_bytes", deny_the_cookbook)
        with caplog.at_level("WARNING", logger=runs.__name__):
            listed = list_runs(tmp_path)
        assert [summary.name for summary in listed] == ["20261203T230000Z-chat"]
        assert f"skipping eval run {COOKBOOK_RUN}.json" in caplog.text


class TestRunPath:
    def test_finds_a_saved_run(self, tmp_path: Path) -> None:
        path = write_run(tmp_path, COOKBOOK_RUN, {"kind": "cookbook_retrieval"})
        assert run_path(tmp_path, COOKBOOK_RUN) == path.resolve()

    def test_every_listed_run_opens(self, tmp_path: Path) -> None:
        """The name rule is the listing's: whatever lists, opens."""
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        write_run(tmp_path, "20260711T172924Z-ocr", ocr_doc())
        (tmp_path / "20261203T230000Z-cookbook.json").write_text("{", encoding="utf-8")
        (tmp_path / ".gitkeep").write_bytes(b"")
        listed = list_runs(tmp_path)
        assert len(listed) == 3
        for summary in listed:
            assert run_path(tmp_path, summary.name) == (tmp_path / f"{summary.name}.json").resolve()

    @pytest.mark.parametrize(
        "name",
        [
            "secrets",
            ".env",
            f"{COOKBOOK_RUN}.json",  # the file's name, not the run's
            "20261203T224004Z-Cookbook",  # the tag is lower case
            "20261203T224004Z-cookbook-copy",
            "20261399T999999Z-matrix",  # stamp-shaped, but no such moment
        ],
    )
    def test_a_name_the_list_would_not_show_never_opens(self, tmp_path: Path, name: str) -> None:
        """Even with a file of exactly that name in the folder."""
        write_run(tmp_path, name, {"kind": "chat_eval"})
        assert list_runs(tmp_path) == []
        assert run_path(tmp_path, name) is None

    @pytest.mark.parametrize(
        "name",
        [
            "",
            f"../{COOKBOOK_RUN}",
            f"results/{COOKBOOK_RUN}",
            f"{COOKBOOK_RUN}\n",
            f"{COOKBOOK_RUN}/",
        ],
    )
    def test_a_path_is_not_a_run_name(self, tmp_path: Path, name: str) -> None:
        results_dir = tmp_path / "results"
        write_run(results_dir, COOKBOOK_RUN, {"kind": "cookbook_retrieval"})
        write_run(tmp_path, COOKBOOK_RUN, {"kind": "cookbook_retrieval"})  # beside the folder
        assert run_path(results_dir, name) is None

    def test_a_run_that_was_never_saved_is_none(self, tmp_path: Path) -> None:
        write_run(tmp_path, COOKBOOK_RUN, {"kind": "cookbook_retrieval"})
        assert run_path(tmp_path, "20261203T224005Z-cookbook") is None

    def test_a_missing_folder_holds_no_run(self, tmp_path: Path) -> None:
        assert run_path(tmp_path / "results", COOKBOOK_RUN) is None

    def test_a_directory_named_like_a_run_is_none(self, tmp_path: Path) -> None:
        (tmp_path / f"{COOKBOOK_RUN}.json").mkdir()
        assert run_path(tmp_path, COOKBOOK_RUN) is None

    def test_a_symlink_out_of_the_folder_is_none(self, tmp_path: Path) -> None:
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        outside = write_run(tmp_path, "20261203T224004Z-elsewhere", {"kind": "chat_eval"})
        (results_dir / f"{COOKBOOK_RUN}.json").symlink_to(outside)
        assert run_path(results_dir, COOKBOOK_RUN) is None

    def test_a_symlink_inside_the_folder_opens_its_target(self, tmp_path: Path) -> None:
        target = write_run(tmp_path, COOKBOOK_RUN, {"kind": "cookbook_retrieval"})
        (tmp_path / "20261203T230000Z-chat.json").symlink_to(target)
        assert run_path(tmp_path, "20261203T230000Z-chat") == target.resolve()


class TestLoadRun:
    def test_reads_the_document_as_written(self, tmp_path: Path) -> None:
        document = stamped(cookbook_doc(), COOKBOOK_RUN)
        path = write_run(tmp_path, COOKBOOK_RUN, document)
        assert load_run(path) == document

    def test_a_half_written_run_is_unreadable(self, tmp_path: Path) -> None:
        full = json.dumps(stamped(cookbook_doc(), COOKBOOK_RUN), indent=2)
        path = tmp_path / f"{COOKBOOK_RUN}.json"
        path.write_text(full[:100], encoding="utf-8")
        with pytest.raises(RunUnreadableError, match=f"{COOKBOOK_RUN}.json is not a JSON object"):
            load_run(path)

    @pytest.mark.parametrize(
        "content",
        [b"", b"[1, 2, 3]", b'"a string"', b"null", b"\xff\xfe\x00garbage", b"[" * 100_000],
    )
    def test_anything_but_a_json_object_is_unreadable(self, tmp_path: Path, content: bytes) -> None:
        path = tmp_path / f"{COOKBOOK_RUN}.json"
        path.write_bytes(content)
        with pytest.raises(RunUnreadableError):
            load_run(path)

    def test_unreadable_is_a_value_error(self) -> None:
        """Callers that only tell good input from bad can catch ValueError."""
        assert issubclass(RunUnreadableError, ValueError)

    def test_a_file_that_is_gone_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_run(tmp_path / f"{COOKBOOK_RUN}.json")


class TestRunName:
    @pytest.mark.parametrize(
        "name", ["20261203T224004Z-cookbook", "20260711T172924Z-ocr", "20260727T064146Z-graph"]
    )
    def test_what_write_results_names(self, name: str) -> None:
        assert RUN_NAME.fullmatch(name)

    def test_what_write_results_writes_lists(self, tmp_path: Path) -> None:
        """The rule tracks the writer's own file name."""
        path = write_results("cookbook", {"kind": "cookbook_retrieval"}, results_dir=tmp_path)
        summary = only(tmp_path)
        assert summary.name == path.stem
        assert abs(datetime.now(UTC) - summary.timestamp) < timedelta(minutes=1)
