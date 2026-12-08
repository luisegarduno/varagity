"""Unit tests for the read side of the saved eval runs (``varagity.eval.runs``).

The run files are built from the hand-built documents in
``test_cli_eval.py`` — the exact shapes each eval writes — plus the fields
those leave out (``timestamp``, and the corpus path the writers record), so
what is under test is how each kind of file becomes one row of the list.
Last, the one write-side check beside them: the results folder an eval
proves it can write before it measures anything (``ensure_results_writable``).
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.unit.test_cli_eval import (
    chat_doc,
    cookbook_doc,
    deny_writes,
    graph_doc,
    matrix_doc,
    ocr_doc,
)
from varagity.eval import runs
from varagity.eval.evaluate import ResultsUnwritable, ensure_results_writable, write_results
from varagity.eval.runs import (
    CHART_KINDS,
    RUN_NAME,
    UNKNOWN_KIND,
    UNREADABLE_KIND,
    RunSummary,
    RunUnreadableError,
    chart_k_values,
    is_chartable,
    list_runs,
    load_run,
    newest_chartable,
    run_path,
    summarize_run,
)

COOKBOOK_RUN = "20261203T224004Z-cookbook"

# A kind no string, as a run edited by hand or a foreign file under a run's
# name may hold: neither value hashes, so neither can be looked up in a set.
UNHASHABLE_KINDS = [
    pytest.param(["retrieval_matrix"], id="list"),
    pytest.param({"name": "retrieval_matrix"}, id="object"),
]

# A timestamp that parses, but whose moment in UTC falls outside the years a
# datetime holds (1 to 9999), as a run edited by hand may hold: read in UTC,
# the first is in year 0 and the second in year 10000.
OUT_OF_RANGE_TIMESTAMPS = [
    pytest.param("0001-01-01T00:00:00+01:00", id="before-year-1"),
    pytest.param("9999-12-31T23:59:59-05:00", id="after-year-9999"),
]

# Run-named symlinks that never reach a file, as a link made by hand may be:
# one that points at itself, and a pair that point at each other (each name →
# its link's target). Python 3.12's Path.resolve() raises RuntimeError on
# either. All three are newer than COOKBOOK_RUN.
LOOPS = {
    "20261204T000000Z-matrix": "20261204T000000Z-matrix",
    "20261205T000000Z-matrix": "20261205T000000Z-cookbook",
    "20261205T000000Z-cookbook": "20261205T000000Z-matrix",
}

# A path with a byte that isn't UTF-8, as Python hands it to an eval: the byte
# decoded with surrogateescape, to a lone surrogate (U+DCE9). json.dumps writes
# it as the escape \udce9 and json.loads reads it back, but pydantic-core —
# which writes the API's responses — refuses to encode it.
PATH_NOT_UTF8 = b"/home/u/caf\xe9/varagity/data/eval/graph".decode("utf-8", "surrogateescape")

# Run files holding a lone surrogate (written as json.dumps writes one) where
# the list's row shows it: the run's kind, or the corpus it names.
SURROGATES_THE_ROW_SHOWS = [
    pytest.param(b'{"kind": "retrieval_matri\\udce9", "n_queries": 11}\n', id="kind"),
    pytest.param(
        b'{"kind": "retrieval_matrix", "corpus": "caf\\udce9", "n_queries": 11}\n', id="corpus"
    ),
    pytest.param(
        b'{"kind": "cookbook_retrieval", "dataset": {"repo": "caf\\udce9", "commit": "ed9b068"}}\n',
        id="dataset",
    ),
]

# Nesting deeper than pydantic-core's serializer goes (its depth guard trips
# past 255 levels), though well within what json.loads reads (about 1,000).
TOO_DEEP = 300


def graph_run_saved_at(path: str) -> bytes:
    """A graph run, as ``write_results`` saves one from a checkout at ``path``.

    A graph eval records its corpus as an absolute path (as it does its
    engines' workdirs), which the list's row never shows.
    """
    document = {**graph_doc(), "corpus_path": f"{path}/corpus/smoke.db"}
    return (json.dumps(document, indent=2) + "\n").encode()


def nested_run(levels: int) -> bytes:
    """A run file whose ``deep`` field nests ``levels`` empty lists."""
    return b'{"kind": "retrieval_matrix", "deep": ' + b"[" * levels + b"]" * levels + b"}\n"


def nested(levels: int) -> list[Any]:
    """``levels`` lists, each the only item of the one around it."""
    value: list[Any] = []
    for _ in range(levels - 1):
        value = [value]
    return value


# Run files whose row alone the API could send, but whose document it can't:
# a lone surrogate the row doesn't show (in a value or in a key), or nesting
# too deep. They are as unreadable as any other: the list checks each run
# whole, as opening it does.
UNSENDABLE_BEYOND_THE_ROW = [
    pytest.param(graph_run_saved_at(PATH_NOT_UTF8), id="surrogate-in-a-path"),
    pytest.param(b'{"kind": "chat_eval", "turns": [{"caf\\udce9": 1}]}\n', id="surrogate-in-a-key"),
    pytest.param(nested_run(TOO_DEEP), id="too-deep"),
]

# Charted runs the API can't send, though the row the list shows for each
# could be: a cookbook run (its row names its dataset, never the folder it
# was unpacked into) saved in the same checkout as PATH_NOT_UTF8, and one
# nesting too deep. Each would chart, were it readable.
UNSENDABLE_CHARTED_RUNS = [
    pytest.param(
        {**cookbook_doc(), "corpus": PATH_NOT_UTF8.replace("/graph", "/cookbook")},
        id="surrogate-in-a-path",
    ),
    pytest.param({**cookbook_doc(), "deep": nested(TOO_DEEP)}, id="too-deep"),
]

# What a hand-edited run's k_values may hold that leaves the page no k to chart
# at (every eval saves [5, 10, 20]): its kValues() keeps only what it reads as a
# finite number, and JSON's true is none, though Python reads it as an int.
# MISSING drops the field (with_k_values).
MISSING: Any = object()
NO_CHART_K = [
    pytest.param(MISSING, id="missing"),
    pytest.param([], id="empty"),
    pytest.param([True], id="true"),
    pytest.param(["5"], id="string"),
    pytest.param([None], id="null"),
]


def with_k_values(document: dict[str, Any], k_values: Any) -> dict[str, Any]:
    """``document`` with ``k_values`` in place of its own, or with none for :data:`MISSING`."""
    changed = {key: value for key, value in document.items() if key != "k_values"}
    if k_values is not MISSING:
        changed["k_values"] = k_values
    return changed


def write_run(results_dir: Path, name: str, document: Any) -> Path:
    """Save ``document`` as ``write_results`` does: indented JSON plus a newline."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{name}.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path


def write_loops(results_dir: Path) -> None:
    """Link each of :data:`LOOPS` in ``results_dir`` as ``ln -s`` would, by its target's name."""
    results_dir.mkdir(parents=True, exist_ok=True)
    for name, target in LOOPS.items():
        (results_dir / f"{name}.json").symlink_to(f"{target}.json")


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

    @pytest.mark.parametrize("timestamp", OUT_OF_RANGE_TIMESTAMPS)
    def test_a_timestamp_with_no_moment_in_utc_falls_back_to_the_name(self, timestamp: str) -> None:
        """It parses, but converting it to UTC overflows: as unreadable as any other."""
        document = {"kind": "chat_eval", "timestamp": timestamp}
        summary = summarize_run(COOKBOOK_RUN, document, size_bytes=1)
        assert summary.timestamp == datetime(2026, 12, 3, 22, 40, 4, tzinfo=UTC)

    def test_an_object_without_a_kind_is_unknown(self) -> None:
        summary = summarize_run(COOKBOOK_RUN, {"kind": 3, "n_queries": 5}, size_bytes=9)
        assert summary.kind == UNKNOWN_KIND
        assert summary.n_queries == 5
        assert summary.chartable is False

    @pytest.mark.parametrize("kind", UNHASHABLE_KINDS)
    def test_a_kind_that_is_no_string_reads_as_absent(self, kind: Any) -> None:
        """Even on a run the strategy table wrote: only a string names a kind."""
        document = {**matrix_doc(), "kind": kind}
        assert not is_chartable(document)
        summary = summarize_run(COOKBOOK_RUN, document, size_bytes=9)
        assert summary.kind == UNKNOWN_KIND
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

    @pytest.mark.parametrize("k_values", NO_CHART_K)
    def test_a_run_whose_k_values_hold_no_k_the_page_reads_is_not(self, k_values: Any) -> None:
        """Its configs are the strategy table's, but the chart has no k to draw at."""
        document = with_k_values(cookbook_doc(), k_values)
        assert chart_k_values(document) == []
        assert not is_chartable(document)

    def test_one_k_is_enough(self) -> None:
        document = with_k_values(cookbook_doc(), [5])
        assert chart_k_values(document) == [5]
        assert is_chartable(document)

    @pytest.mark.parametrize(
        ("k_values", "read"),
        [
            pytest.param([5, 10, 20], [5, 10, 20], id="the-evals"),
            pytest.param([True, "10", None, 20, 5], [20, 5], id="the-numbers-among-the-rest"),
            pytest.param([2.5, 0, -3], [2.5, 0, -3], id="any-finite-number"),
            pytest.param([float("nan"), float("inf"), -float("inf")], [], id="nan-and-infinities"),
            pytest.param([10**400, 2**1023], [2**1023], id="past-a-double"),
            pytest.param({"5": 5}, [], id="an-object"),
            pytest.param(5, [], id="a-bare-number"),
        ],
    )
    def test_reads_k_values_as_the_page_does(self, k_values: Any, read: list[Any]) -> None:
        """kValues() in web/lib/evals.ts: the finite numbers, in file order.

        NaN and the infinities reach the page as null (pydantic-core writes them
        so), and an int past a double's range as Infinity (JSON.parse reads it so).
        """
        assert chart_k_values({"k_values": k_values}) == read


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

    @pytest.mark.parametrize("kind", UNHASHABLE_KINDS)
    def test_a_run_whose_kind_is_no_string_lists_beside_the_rest(
        self, tmp_path: Path, kind: Any
    ) -> None:
        name = "20261204T000000Z-matrix"
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        write_run(tmp_path, name, {**matrix_doc(), "kind": kind})
        assert [(s.name, s.kind, s.chartable) for s in list_runs(tmp_path)] == [
            (name, UNKNOWN_KIND, False),
            (COOKBOOK_RUN, "cookbook_retrieval", True),
        ]

    @pytest.mark.parametrize("timestamp", OUT_OF_RANGE_TIMESTAMPS)
    def test_a_run_whose_timestamp_has_no_moment_in_utc_lists_at_its_names_stamp(
        self, tmp_path: Path, timestamp: str
    ) -> None:
        name = "20261204T080000Z-chat"
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        write_run(tmp_path, name, {**chat_doc(), "timestamp": timestamp})
        assert [(s.name, s.timestamp) for s in list_runs(tmp_path)] == [
            (name, datetime(2026, 12, 4, 8, 0, 0, tzinfo=UTC)),
            (COOKBOOK_RUN, datetime(2026, 12, 3, 22, 40, 4, 430108, tzinfo=UTC)),
        ]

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

    def test_a_symlink_loop_does_not_list_but_the_runs_beside_it_do(self, tmp_path: Path) -> None:
        """Not a RuntimeError: one looping link would leave the page with no list at all."""
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        write_run(tmp_path, "20260719T080009Z-chat", {"kind": "chat_eval"})
        write_loops(tmp_path)
        assert [summary.name for summary in list_runs(tmp_path)] == [
            COOKBOOK_RUN,
            "20260719T080009Z-chat",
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

    @pytest.mark.parametrize("kind", UNHASHABLE_KINDS)
    def test_skips_a_newer_run_whose_kind_is_no_string(self, tmp_path: Path, kind: Any) -> None:
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        write_run(tmp_path, "20261204T000000Z-matrix", {**matrix_doc(), "kind": kind})
        newest = newest_chartable(tmp_path)
        assert newest is not None
        assert newest.name == COOKBOOK_RUN

    @pytest.mark.parametrize("document", UNSENDABLE_CHARTED_RUNS)
    def test_skips_a_newer_charted_run_the_api_cant_send(
        self, tmp_path: Path, document: dict[str, Any]
    ) -> None:
        """Its only fault lies beyond its row, but it won't open, so it lists as unreadable."""
        newer = "20261204T000000Z-cookbook"
        assert is_chartable(document)  # were it readable
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        write_run(tmp_path, newer, document)
        newest = newest_chartable(tmp_path)
        assert newest is not None
        assert newest.name == COOKBOOK_RUN
        assert [(s.name, s.kind, s.chartable) for s in list_runs(tmp_path)] == [
            (newer, UNREADABLE_KIND, False),
            (COOKBOOK_RUN, "cookbook_retrieval", True),
        ]

    @pytest.mark.parametrize("k_values", NO_CHART_K)
    def test_skips_a_newer_run_whose_k_values_hold_no_k_the_page_reads(
        self, tmp_path: Path, k_values: Any
    ) -> None:
        """Labelled by the strategy table, but with no k to chart at: it lists as table only."""
        newer = "20261204T000000Z-cookbook"
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        write_run(tmp_path, newer, with_k_values(stamped(cookbook_doc(), newer), k_values))
        newest = newest_chartable(tmp_path)
        assert newest is not None
        assert newest.name == COOKBOOK_RUN
        assert [(s.name, s.kind, s.chartable) for s in list_runs(tmp_path)] == [
            (newer, "cookbook_retrieval", False),
            (COOKBOOK_RUN, "cookbook_retrieval", True),
        ]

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

    @pytest.mark.parametrize("content", SURROGATES_THE_ROW_SHOWS)
    def test_a_lone_surrogate_in_what_the_row_shows_is_unreadable(
        self, tmp_path: Path, content: bytes
    ) -> None:
        """The API couldn't send the row, and one such row would fail the whole list."""
        name = "20261204T000000Z-matrix"
        write_run(tmp_path, COOKBOOK_RUN, stamped(cookbook_doc(), COOKBOOK_RUN))
        (tmp_path / f"{name}.json").write_bytes(content)
        assert list_runs(tmp_path) == [
            RunSummary(
                name=name,
                kind=UNREADABLE_KIND,
                timestamp=datetime(2026, 12, 4, 0, 0, 0, tzinfo=UTC),
                corpus=None,
                n_queries=None,
                chartable=False,
                size_bytes=len(content),
            ),
            summarize_run(
                COOKBOOK_RUN,
                stamped(cookbook_doc(), COOKBOOK_RUN),
                size_bytes=(tmp_path / f"{COOKBOOK_RUN}.json").stat().st_size,
            ),
        ]

    @pytest.mark.parametrize("content", UNSENDABLE_BEYOND_THE_ROW)
    def test_what_the_row_doesnt_show_is_unreadable_all_the_same(
        self, tmp_path: Path, content: bytes
    ) -> None:
        """Its row alone could be sent, but the list checks each run whole, as opening it does."""
        (tmp_path / f"{COOKBOOK_RUN}.json").write_bytes(content)
        assert only(tmp_path) == RunSummary(
            name=COOKBOOK_RUN,
            kind=UNREADABLE_KIND,
            timestamp=datetime(2026, 12, 3, 22, 40, 4, tzinfo=UTC),
            corpus=None,
            n_queries=None,
            chartable=False,
            size_bytes=len(content),
        )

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

    @pytest.mark.parametrize("name", sorted(LOOPS))
    def test_a_symlink_loop_is_none(self, tmp_path: Path, name: str) -> None:
        write_run(tmp_path, COOKBOOK_RUN, {"kind": "cookbook_retrieval"})
        write_loops(tmp_path)
        assert run_path(tmp_path, name) is None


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

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param(graph_run_saved_at(PATH_NOT_UTF8), id="surrogate-in-a-path"),
            pytest.param(b'{"turns": [{"caf\\udce9": 1}]}\n', id="surrogate-in-a-key"),
            pytest.param(b'{"corpus": "caf\\udce9"}\n', id="surrogate-in-the-row"),
            pytest.param(nested_run(TOO_DEEP), id="too-deep-lists"),
            pytest.param(
                b'{"deep": ' + b'{"a": ' * TOO_DEEP + b"1" + b"}" * TOO_DEEP + b"}\n",
                id="too-deep-objects",
            ),
        ],
    )
    def test_a_document_the_api_cant_send_is_unreadable(
        self, tmp_path: Path, content: bytes
    ) -> None:
        """It parses, but its response would fail: pydantic-core refuses it whole."""
        path = tmp_path / f"{COOKBOOK_RUN}.json"
        path.write_bytes(content)
        assert isinstance(json.loads(content), dict)  # a JSON object, as far as json goes
        with pytest.raises(
            RunUnreadableError, match=f"{COOKBOOK_RUN}.json holds text that isn't UTF-8"
        ):
            load_run(path)
        assert only(tmp_path).kind == UNREADABLE_KIND  # and the list agrees

    def test_a_surrogate_pair_is_text(self, tmp_path: Path) -> None:
        """What json.dumps writes for a character past the BMP reads back as one character."""
        document = {**stamped(chat_doc(), COOKBOOK_RUN), "note": "done \U0001f389"}
        path = write_run(tmp_path, COOKBOOK_RUN, document)
        assert b"\\ud83c\\udf89" in path.read_bytes()
        assert load_run(path) == document
        assert only(tmp_path).kind == "chat_eval"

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


class TestResultsFolderCheck:
    def test_a_writable_folder_passes_and_keeps_only_its_runs(self, tmp_path: Path) -> None:
        """The file it writes to prove it can is gone again."""
        run = write_run(tmp_path, COOKBOOK_RUN, cookbook_doc())
        ensure_results_writable(tmp_path)
        assert list(tmp_path.iterdir()) == [run]

    def test_a_missing_folder_is_created(self, tmp_path: Path) -> None:
        results_dir = tmp_path / "data" / "eval" / "results"
        ensure_results_writable(results_dir)
        assert results_dir.is_dir()
        assert list(results_dir.iterdir()) == []

    def test_a_folder_it_cannot_write_names_the_likely_cause_and_the_fix(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        deny_writes(monkeypatch)
        with pytest.raises(ResultsUnwritable) as raised:
            ensure_results_writable(tmp_path)
        assert str(raised.value) == (
            f"{tmp_path} can't be written (Permission denied), so the run would be lost. "
            "Docker likely recreated the folder root-owned while it was missing: "
            f'reclaim it with `sudo chown -R "$USER" {tmp_path}`'
        )

    def test_any_other_failure_names_the_folder_and_the_error_only(self, tmp_path: Path) -> None:
        """No Docker hint where it isn't the likely cause: a file in the folder's place."""
        in_the_way = tmp_path / "results"
        in_the_way.write_text("not a folder\n", encoding="utf-8")
        with pytest.raises(ResultsUnwritable) as raised:
            ensure_results_writable(in_the_way)
        assert str(raised.value) == (
            f"{in_the_way} can't be written (File exists), so the run would be lost"
        )
