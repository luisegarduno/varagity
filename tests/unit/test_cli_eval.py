"""Unit tests for the CLI's eval dispatch and result rendering.

The eval flows themselves need Docker plus the live GPU services, so they
are stubbed at the CLI module boundary (like ``test_cli.py`` does for the
ingest/query flows), and so is the Phoenix importer (``eval phoenix``,
tested on its own in ``test_eval_phoenix.py``); these tests cover the
``eval`` subcommand routing, the results-folder check every target that
saves a run makes before its flow starts (pointed at a scratch folder,
never the repo's ``data/eval/results``), and
the table renderers over faithful result documents — the exact shapes
:func:`varagity.eval.evaluate.run_matrix`,
:func:`varagity.eval.cookbook.run_cookbook_eval`,
:func:`varagity.eval.evaluate.run_chat_eval`,
:func:`varagity.eval.graph_eval.run_graph_eval`, and
:func:`varagity.eval.ocr_benchmark.run_ocr_benchmark` return.

Documents carry a single k value to keep the tables narrow, and the shared
console is widened for the module so asserted tokens are never wrapped
mid-word by rich's 80-column non-terminal default.

The matrix and cookbook documents are built from the strategy table itself,
as their runners build them, and what the tests expect of each table is
derived from the same rows: a new strategy needs no edit here.
"""

import errno
import os
import tempfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, NoReturn

import pytest
from rich.console import Console

from varagity.cli import app as cli_app
from varagity.config import get_settings
from varagity.debug.show import console
from varagity.eval.phoenix import PhoenixImport, PhoenixImportError
from varagity.eval.strategies import (
    CONTEXTUAL_INDEX,
    INDEXES,
    NO_LLM_PER_QUERY,
    NONCONTEXTUAL_INDEX,
    STRATEGIES,
    SWEEP_STRATEGIES,
    EvalIndex,
    Strategy,
    config_key,
)


@pytest.fixture(autouse=True)
def _fresh_settings() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _wide_console() -> Iterator[None]:
    saved = console.width
    console.width = 200
    yield
    console.width = saved


@pytest.fixture(autouse=True)
def results_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder the CLI checks before an eval: a scratch one, not there yet."""
    folder = tmp_path / "results"
    monkeypatch.setattr(cli_app, "RESULTS_DIR", folder)
    return folder


def deny_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse every temporary file, as a folder the user can't write would.

    Patched rather than chmod-ed: the suite may run as root, whom no mode
    bit stops.
    """

    def denied(*args: Any, **kwargs: Any) -> NoReturn:
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(kwargs.get("dir")))

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", denied)


def _scores(base: float, k_values: tuple[int, ...]) -> dict[str, Any]:
    return {
        "recall": {str(k): base for k in k_values},
        "pass": {str(k): round(base + 0.005, 3) for k in k_values},
    }


def _table_configs(
    strategies: Sequence[Strategy], indexes: Sequence[EvalIndex], n_queries: int
) -> dict[str, Any]:
    """The configs of ``strategies`` on each of ``indexes`` they list.

    As ``measure_strategies`` writes them. Config ``n`` (from 1, in table
    order) scores ``0.35 + n / 20`` and took ``n`` seconds per question.
    """
    configs: dict[str, Any] = {}
    for index in indexes:
        for strategy in strategies:
            if index.key in strategy.indexes:
                n = len(configs) + 1
                configs[config_key(strategy, index)] = {
                    "label": strategy.label,
                    "index": index.key,
                    "six": strategy.six,
                    "seconds": float(n * n_queries),
                    **_scores(0.35 + n / 20, (5,)),
                }
    return configs


# ── retrieval matrix ─────────────────────────────────────────────────────

_N_QUERIES = 11


def matrix_doc(*, with_sweep: bool = True) -> dict[str, Any]:
    """A matrix document over the whole strategy table, as ``run_matrix`` writes it.

    Config ``n`` (from 1, in table order) scores ``0.35 + n / 20`` and took
    ``n`` seconds per question.
    """
    doc: dict[str, Any] = {
        "kind": "retrieval_matrix",
        "n_queries": _N_QUERIES,
        "k_values": [5],
        "chunks_ingested": 42,
        "indexes": [{"key": index.key, "label": index.label} for index in INDEXES],
        "configs": _table_configs(STRATEGIES, INDEXES, _N_QUERIES),
        "rerank_max_doc_tokens": 768,
        "rerank_max_query_tokens": 256,
        "rerank_cap_counted_in": "tokens",
        "results_path": "/data/eval/results/20260721-matrix.json",
    }
    if with_sweep:
        doc["chunker_sweep"] = {
            chunker: {
                "chunks": chunks,
                "ingest_seconds": ingest_seconds,
                "unresolved_facts": unresolved,
                "configs": {
                    strategy.key: {
                        "label": strategy.label,
                        "index": CONTEXTUAL_INDEX.key,
                        "six": strategy.six,
                        "seconds": 2.2,
                        **_scores(base + position / 100, (5,)),
                    }
                    for position, strategy in enumerate(SWEEP_STRATEGIES)
                },
            }
            for chunker, chunks, ingest_seconds, unresolved, base in (
                ("recursive_character", 42, 12.34, [], 0.61),
                ("markdown_aware", 39, 8.9, ["stray-fact"], 0.71),
            )
        }
    return doc


def _body_rows(out: str, title: str) -> list[list[str]]:
    """The body rows of the table titled ``title``, one list of cells per row.

    The first cell keeps its indentation (minus the cell's own padding), so
    a row under an index heading reads ``"  label"``; the rest are stripped.
    """
    lines = out.splitlines()
    start = next(position for position, line in enumerate(lines) if title in line)
    rows: list[list[str]] = []
    for line in lines[start + 1 :]:
        if line.startswith("└"):
            break
        if line.startswith("│"):
            first, *rest = line.strip("│").split("│")
            rows.append([first[1:].rstrip(), *(cell.strip() for cell in rest)])
    return rows


class TestEvalDispatch:
    def test_eval_runs_matrix_flow_and_renders(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[int] = []
        monkeypatch.setattr(
            cli_app, "eval_flow", lambda verbose: seen.append(verbose) or matrix_doc()
        )
        with console.capture() as capture:
            assert cli_app.run(["-v", "0", "eval"]) == 0
        assert seen == [0]
        out = capture.get()
        assert "Retrieval matrix" in out
        assert "11 golden queries" in out
        assert "42 chunks" in out
        # Every row of the table rendered, first to last, with its scores.
        n_configs = len(matrix_doc()["configs"])
        assert "0.400" in out and f"{0.35 + n_configs / 20:.3f}" in out
        assert "HyDE" in out
        assert "recall@5" in out and "pass@5" in out and "s/question" in out
        assert "Chunker sweep" in out
        assert "20260721-matrix.json" in out

    def test_eval_renders_a_matrix_file_from_before_the_strategy_table(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No indexes, labels or timings: raw keys, ungrouped, a dash for each time."""
        doc = {
            "kind": "retrieval_matrix",
            "n_queries": _N_QUERIES,
            "k_values": [5],
            "chunks_ingested": 42,
            "configs": {
                "semantic_noncontextual": _scores(0.4, (5,)),
                "hyde_rerank_contextual": _scores(0.9, (5,)),
            },
            "results_path": "/data/eval/results/20260721-matrix.json",
        }
        monkeypatch.setattr(cli_app, "eval_flow", lambda verbose: doc)
        with console.capture() as capture:
            assert cli_app.run(["-v", "0", "eval"]) == 0
        out = capture.get()
        assert _body_rows(out, "Retrieval matrix") == [
            ["semantic_noncontextual", "0.400", "0.405", "—"],
            ["hyde_rerank_contextual", "0.900", "0.905", "—"],
        ]
        assert "Chunker sweep" not in out

    def test_eval_cookbook_runs_the_cookbook_flow_and_renders(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[int] = []
        monkeypatch.setattr(
            cli_app, "cookbook_eval_flow", lambda verbose: seen.append(verbose) or cookbook_doc()
        )
        # The target replaces the default run: the fixtures matrix stays out of it.
        monkeypatch.setattr(cli_app, "eval_flow", lambda verbose: seen.append(-1) or matrix_doc())
        with console.capture() as capture:
            assert cli_app.run(["-v", "0", "eval", "cookbook"]) == 0
        assert seen == [0]
        out = capture.get()
        assert "Cookbook retrieval" in out
        assert "248 queries" in out
        assert "737 chunks" in out
        assert "recall@5" in out and "pass@5" in out and "s/question" in out
        assert "20261202-cookbook.json" in out
        assert "Retrieval matrix" not in out

    def test_eval_cookbook_takes_its_own_verbose_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[int] = []
        monkeypatch.setattr(
            cli_app, "cookbook_eval_flow", lambda verbose: seen.append(verbose) or cookbook_doc()
        )
        with console.capture():
            assert cli_app.run(["eval", "cookbook", "-v", "2"]) == 0
        assert seen == [2]

    def test_eval_ocr_runs_benchmark_flow(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[int] = []
        monkeypatch.setattr(
            cli_app, "ocr_benchmark_flow", lambda verbose: seen.append(verbose) or ocr_doc()
        )
        with console.capture() as capture:
            assert cli_app.run(["-v", "0", "eval", "ocr"]) == 0
        assert seen == [0]
        assert "OCR intrinsic quality" in capture.get()

    def test_eval_chat_runs_chat_eval_flow(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[int] = []
        monkeypatch.setattr(
            cli_app, "chat_eval_flow", lambda verbose: seen.append(verbose) or chat_doc()
        )
        with console.capture() as capture:
            assert cli_app.run(["-v", "0", "eval", "chat"]) == 0
        assert seen == [0]
        assert "Chat-engine eval" in capture.get()

    def test_eval_graph_defaults_to_the_smoke_profile_and_every_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[dict[str, Any]] = []
        monkeypatch.setattr(
            cli_app, "graph_eval_flow", lambda **kwargs: seen.append(kwargs) or graph_doc()
        )
        with console.capture() as capture:
            assert cli_app.run(["-v", "0", "eval", "graph"]) == 0
        assert seen == [
            {
                "profile": "smoke",
                "engines": None,  # every registered engine
                "mode": None,
                "skip_build": False,
                "message_target": None,  # the profile's own size
                "verbose": 0,
            }
        ]
        assert "GraphRAG bake-off" in capture.get()

    def test_eval_graph_passes_every_flag_through(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``--engine`` is repeatable; the rest are the Phase-5 scheduling knobs."""
        seen: list[dict[str, Any]] = []
        monkeypatch.setattr(
            cli_app, "graph_eval_flow", lambda **kwargs: seen.append(kwargs) or graph_doc()
        )
        with console.capture():
            assert (
                cli_app.run(
                    [
                        "eval",
                        "graph",
                        "-v",
                        "0",
                        "--profile",
                        "full",
                        "--engine",
                        "lightrag",
                        "--engine",
                        "cognee",
                        "--mode",
                        "global",
                        "--skip-build",
                        "--message-target",
                        "1000",
                    ]
                )
                == 0
            )
        assert seen == [
            {
                "profile": "full",
                "engines": ["lightrag", "cognee"],
                "mode": "global",
                "skip_build": True,
                "message_target": 1000,
                "verbose": 0,
            }
        ]

    def test_eval_graph_rejects_an_unknown_profile(self) -> None:
        with pytest.raises(SystemExit):
            cli_app.run(["eval", "graph", "--profile", "enormous"])

    def test_eval_graph_rejects_a_non_numeric_message_target(self) -> None:
        with pytest.raises(SystemExit):
            cli_app.run(["eval", "graph", "--message-target", "lots"])

    def test_eval_phoenix_imports_the_newest_charted_run_into_localhost(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No flow runs: the target only uploads a saved run."""
        seen: list[tuple[str | None, dict[str, Any]]] = []

        def import_run(name: str | None, **options: Any) -> PhoenixImport:
            seen.append((name, options))
            return PhoenixImport(
                run="20261203T224004Z-cookbook",
                examples=248,
                experiments=tuple(f"config_{n}" for n in range(8)),
                url="http://localhost:6006/datasets/RGF0YXNldDox/experiments",
            )

        monkeypatch.setattr(cli_app, "import_run", import_run)
        monkeypatch.setattr(cli_app, "eval_flow", lambda verbose: pytest.fail("ran the matrix"))
        with console.capture() as capture:
            assert cli_app.run(["eval", "phoenix"]) == 0
        assert seen == [(None, {"base_url": "http://localhost:6006", "replace": False})]
        out = capture.get()
        assert "20261203T224004Z-cookbook" in out
        assert "248 questions, 8 experiments" in out
        assert "http://localhost:6006/datasets/RGF0YXNldDox/experiments" in out

    def test_eval_phoenix_passes_the_run_and_every_flag_through(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[str | None, dict[str, Any]]] = []

        def import_run(name: str | None, **options: Any) -> PhoenixImport:
            seen.append((name, options))
            return PhoenixImport(run=str(name), examples=20, experiments=("a",), url="u")

        monkeypatch.setattr(cli_app, "import_run", import_run)
        argv = ["eval", "phoenix", "20261202T195022Z-matrix", "--url", "http://phoenix:6006"]
        with console.capture():
            assert cli_app.run([*argv, "--replace", "-v", "0"]) == 0
        assert seen == [
            ("20261202T195022Z-matrix", {"base_url": "http://phoenix:6006", "replace": True})
        ]

    def test_eval_phoenix_says_why_in_one_line_and_exits_1(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A refusal is no crash."""

        def import_run(name: str | None, **options: Any) -> PhoenixImport:
            raise PhoenixImportError(
                "Phoenix isn't answering at http://localhost:6006 "
                "([Errno 111] Connection refused): start it with "
                "`docker compose --profile phoenix up -d --wait phoenix`, or name its address "
                "with --url"
            )

        monkeypatch.setattr(cli_app, "import_run", import_run)
        console.width = 60  # narrower than the message: still one line
        with console.capture() as capture:
            assert cli_app.run(["eval", "phoenix", "20260719T081214Z-chat"]) == 1
        (line,) = capture.get().splitlines()
        assert line.startswith("Not importing: Phoenix isn't answering")
        assert "([Errno 111] Connection refused)" in line

    def test_eval_phoenix_echoes_the_run_name_as_typed(self) -> None:
        """The real importer refuses it before Phoenix; rich must not eat ``[red]``."""
        with console.capture() as capture:
            assert cli_app.run(["eval", "phoenix", "[red]20261203T224004Z-cookbook"]) == 1
        assert capture.get() == (
            "Not importing: no eval run named '[red]20261203T224004Z-cookbook' is saved in "
            "data/eval/results\n"
        )

    @pytest.mark.parametrize(
        "base_url",
        ["http://[fd00::1]:6006", "http://localhost:6006/x[/x]"],
        ids=["ipv6-host", "closing-tag-in-path"],
    )
    def test_eval_phoenix_prints_the_dataset_url_as_phoenix_gave_it(
        self, base_url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The URL is built from ``--url``, so rich must not read its brackets as markup.

        Unescaped, ``[fd00::1]`` reads as a style tag and drops out of the
        line, and ``[/x]`` raises once the import has already finished.
        """
        monkeypatch.setattr(
            cli_app,
            "import_run",
            lambda name, **options: PhoenixImport(
                run="20261203T224004Z-cookbook",
                examples=248,
                experiments=tuple(f"config_{n}" for n in range(8)),
                url=f"{options['base_url']}/datasets/RGF0YXNldDox/experiments",
            ),
        )
        with console.capture() as capture:
            assert cli_app.run(["eval", "phoenix", "--url", base_url]) == 0
        assert capture.get() == (
            "Imported 20261203T224004Z-cookbook into Phoenix: 248 questions, 8 experiments. "
            f"Open {base_url}/datasets/RGF0YXNldDox/experiments\n"
        )

    def test_eval_phoenix_rejects_a_second_run(self) -> None:
        with pytest.raises(SystemExit):
            cli_app.run(["eval", "phoenix", "20261202T195022Z-matrix", "20261203T224004Z-cookbook"])


# Each eval target that saves a run, and the flow that measures it.
# ``eval phoenix`` saves nothing, so it is not here.
SAVING_EVALS = {
    "eval": "eval_flow",
    "eval cookbook": "cookbook_eval_flow",
    "eval ocr": "ocr_benchmark_flow",
    "eval chat": "chat_eval_flow",
    "eval graph": "graph_eval_flow",
}


class TestResultsFolderCheck:
    """A run is saved only once its eval has finished, so the folder is checked first."""

    @pytest.mark.parametrize(("command", "flow"), SAVING_EVALS.items())
    def test_a_missing_folder_is_created_before_the_flow_starts(
        self, command: str, flow: str, results_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ready: list[bool] = []

        class Measuring(Exception):
            pass

        def measure(**options: Any) -> NoReturn:
            ready.append(results_dir.is_dir())
            raise Measuring

        monkeypatch.setattr(cli_app, flow, measure)
        with pytest.raises(Measuring):
            cli_app.run(["-v", "0", *command.split()])
        assert ready == [True]

    @pytest.mark.parametrize("command", SAVING_EVALS)
    def test_a_folder_it_cannot_write_stops_the_eval_before_it_measures(
        self, command: str, results_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One line naming the folder, the likely cause and the fix; exit 1."""
        deny_writes(monkeypatch)
        for flow in SAVING_EVALS.values():
            monkeypatch.setattr(cli_app, flow, lambda **options: pytest.fail("measured"))
        console.width = 60  # narrower than the message: still one line
        with console.capture() as capture:
            assert cli_app.run(["-v", "0", *command.split()]) == 1
        (line,) = capture.get().splitlines()
        assert line == (
            f"Not evaluating: {results_dir} can't be written (Permission denied), so the run "
            "would be lost. Docker likely recreated the folder root-owned while it was "
            f'missing: reclaim it with `sudo chown -R "$USER" {results_dir}`'
        )

    def test_eval_phoenix_only_reads_so_it_skips_the_check(
        self, results_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        deny_writes(monkeypatch)
        monkeypatch.setattr(
            cli_app,
            "import_run",
            lambda name, **options: PhoenixImport(run="r", examples=1, experiments=("a",), url="u"),
        )
        with console.capture():
            assert cli_app.run(["eval", "phoenix"]) == 0
        assert not results_dir.exists()


def _matrix_rows(doc: dict[str, Any]) -> list[list[str]]:
    with console.capture() as capture:
        cli_app._show_matrix_results(doc)
    return _body_rows(capture.get(), "Retrieval matrix")


class TestShowMatrixResults:
    def test_rows_sit_under_their_index_in_table_order(self) -> None:
        rows = _matrix_rows(matrix_doc())

        expected: list[str] = []
        for index in INDEXES:
            expected.append(index.label)
            expected += [f"  {s.label}" for s in STRATEGIES if index.key in s.indexes]
        assert [row[0] for row in rows] == expected
        # A heading is a row of its own, with no numbers.
        assert [row[1:] for row in rows if not row[0].startswith(" ")] == [["", "", ""]] * len(
            INDEXES
        )

    def test_each_row_shows_its_scores_and_seconds_per_question(self) -> None:
        doc = matrix_doc()

        rows = [row for row in _matrix_rows(doc) if row[0].startswith(" ")]

        # Config n scores 0.35 + n / 20 and took n × n_queries seconds.
        assert [row[1:] for row in rows] == [
            [f"{0.35 + n / 20:.3f}", f"{0.355 + n / 20:.3f}", f"{n:.2f}"]
            for n in range(1, len(doc["configs"]) + 1)
        ]

    def test_a_config_without_a_label_prints_its_raw_key(self) -> None:
        doc = matrix_doc(with_sweep=False)
        key, config = next(iter(doc["configs"].items()))
        label = config.pop("label")

        first = _matrix_rows(doc)[1]  # the row under the first index heading

        assert first[0] == f"  {key}" != f"  {label}"

    def test_a_config_without_seconds_shows_a_dash(self) -> None:
        doc = matrix_doc(with_sweep=False)
        del next(iter(doc["configs"].values()))["seconds"]

        rows = [row for row in _matrix_rows(doc) if row[0].startswith(" ")]

        assert rows[0][-1] == "—"
        assert all(row[-1] != "—" for row in rows[1:])

    def test_a_config_under_no_listed_index_follows_the_groups(self) -> None:
        """Nothing in a document is dropped for want of a heading."""
        doc = matrix_doc(with_sweep=False)
        doc["indexes"] = doc["indexes"][:1]

        rows = _matrix_rows(doc)

        listed, unlisted = INDEXES[0], INDEXES[1]
        assert [row[0] for row in rows] == [
            listed.label,
            *(f"  {s.label}" for s in STRATEGIES if listed.key in s.indexes),
            *(s.label for s in STRATEGIES if unlisted.key in s.indexes),
        ]

    def test_rows_outside_the_six_print_dim_under_bold_headings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Styles only show on a terminal, so this one renders to a styled console."""
        styled = Console(force_terminal=True, color_system="standard", width=200)
        monkeypatch.setattr(cli_app, "console", styled)
        with styled.capture() as capture:
            cli_app._show_configs(matrix_doc(), "Retrieval matrix")
        first_cells = [
            line.split("│")[1] for line in capture.get().splitlines() if line.startswith("│")
        ]

        bold, dim = "\x1b[1m", "\x1b[2m"
        expected: list[tuple[bool, bool]] = []
        for index in INDEXES:
            expected.append((True, False))  # the heading
            expected += [(False, not s.six) for s in STRATEGIES if index.key in s.indexes]
        assert [(bold in cell, dim in cell) for cell in first_cells] == expected

    def test_the_sweep_lists_each_methods_label(self) -> None:
        with console.capture() as capture:
            cli_app._show_matrix_results(matrix_doc())
        out = capture.get()

        rows = _body_rows(out, "Chunker sweep")
        labels = [strategy.label for strategy in SWEEP_STRATEGIES]
        assert [row[3] for row in rows] == labels * 2  # once per chunker
        # Strategy, chunks and ingest seconds (.1f) lead each chunker's first row.
        assert [row[:3] for row in rows if row[0]] == [
            ["recursive_character", "42", "12.3"],
            ["markdown_aware", "39", "8.9"],
        ]
        assert rows[0][4:] == ["0.610", "0.615"]
        # The unresolved-facts warning names the strategy's missing fact.
        assert "stray-fact" in out
        assert "guaranteed misses" in out

    def test_a_sweep_from_before_the_strategy_table_prints_its_raw_keys(self) -> None:
        doc = matrix_doc()
        doc["chunker_sweep"] = {
            "recursive_character": {
                "chunks": 42,
                "ingest_seconds": 12.34,
                "unresolved_facts": [],
                "configs": {"semantic": _scores(0.61, (5,)), "reranked": _scores(0.71, (5,))},
            }
        }
        with console.capture() as capture:
            cli_app._show_matrix_results(doc)

        rows = _body_rows(capture.get(), "Chunker sweep")
        assert [row[3] for row in rows] == ["semantic", "reranked"]

    def test_pre_sweep_result_files_render_no_sweep_table(self) -> None:
        """Older matrix documents (no chunker_sweep key) still render."""
        with console.capture() as capture:
            cli_app._show_matrix_results(matrix_doc(with_sweep=False))
        out = capture.get()
        assert "Retrieval matrix" in out
        assert "Chunker sweep" not in out


# ── cookbook retrieval eval ──────────────────────────────────────────────

_COOKBOOK_QUERIES = 248
_CHAT_MODEL = "Qwythos-9B-Claude-Mythos-5-1M-Q8_0.gguf"
_COOKBOOK_PATH = "/data/eval/results/20261202-cookbook.json"

# What `run_cookbook_eval` measures on each index: the rows that list it and
# call no LLM per question.
_COOKBOOK_ROWS = {
    index.key: [s for s in NO_LLM_PER_QUERY if index.key in s.indexes] for index in INDEXES
}

# The rerank caps a run measured under and the unit they counted in, which the
# matrix and chat documents record too: a file from before them has none.
_RERANK_CAP_KEYS = ("rerank_max_doc_tokens", "rerank_max_query_tokens", "rerank_cap_counted_in")

# The keys the contextual index brought: a file from before it has none of them.
_CONTEXTUAL_KEYS = (
    "chat_model",
    "blurbs",
    *_RERANK_CAP_KEYS,
    "rerank_docs_over_cap",
    "rerank_input",
)


def cookbook_doc() -> dict[str, Any]:
    """A cookbook document, as ``run_cookbook_eval`` writes it.

    Both indexes and the rows without an LLM call on each. Config ``n``
    (from 1, in table order) scores ``0.35 + n / 20`` and took ``n`` seconds
    per question. The run reused most of its blurbs and generated the rest.
    """
    return {
        "kind": "cookbook_retrieval",
        "dataset": {
            "repo": "anthropics/claude-cookbooks",
            "commit": "ed9b068",
            "documents": 90,
            "chunks": 737,
        },
        "n_queries": _COOKBOOK_QUERIES,
        "k_values": [5],
        "chat_model": _CHAT_MODEL,
        "blurbs": {
            "cache": f"data/eval/cookbook/blurbs/{_CHAT_MODEL}.0a1b2c3d.jsonl",
            "reused": 700,
            "generated": 37,
            "empty": 1,
            "generate_seconds": 412.5,
        },
        "rerank_max_doc_tokens": 768,
        "rerank_max_query_tokens": 256,
        "rerank_cap_counted_in": "tokens",
        "rerank_docs_over_cap": {"content_only": 1, "content_and_blurb": 23},
        "rerank_input": {
            "k": 10,
            "content_and_blurb_better": 14,
            "content_only_better": 9,
            "tied": 225,
        },
        "ambiguous_golden": ["doc_33_chunk_0", "doc_81_chunk_0"],
        "chunks_ingested": 737,
        "indexes": [{"key": index.key, "label": index.label} for index in INDEXES],
        "configs": _table_configs(NO_LLM_PER_QUERY, INDEXES, _COOKBOOK_QUERIES),
        "results_path": _COOKBOOK_PATH,
    }


def _cookbook_output(doc: dict[str, Any]) -> str:
    with console.capture() as capture:
        cli_app._show_cookbook_results(doc)
    return capture.get()


def _after_the_table(out: str) -> list[str]:
    """The lines printed under the one table."""
    lines = out.rstrip().splitlines()
    (end,) = [position for position, line in enumerate(lines) if line.startswith("└")]
    return lines[end + 1 :]


class TestShowCookbookResults:
    def test_the_title_counts_the_questions_and_the_chunks(self) -> None:
        out = _cookbook_output(cookbook_doc())

        assert "Cookbook retrieval" in out
        assert "248 queries" in out
        assert "737 chunks" in out

    def test_the_rows_sit_under_the_index_they_were_measured_on(self) -> None:
        rows = _body_rows(_cookbook_output(cookbook_doc()), "Cookbook retrieval")

        expected: list[str] = []
        for index in INDEXES:
            expected.append(index.label)
            expected += [f"  {strategy.label}" for strategy in _COOKBOOK_ROWS[index.key]]
        assert [row[0] for row in rows] == expected
        # Today: three rows on the bare chunks, five on the chunks with blurbs.
        assert [len(_COOKBOOK_ROWS[index.key]) for index in INDEXES] == [3, 5]
        # A heading is a row of its own, with no numbers.
        assert [row[1:] for row in rows if not row[0].startswith(" ")] == [["", "", ""]] * 2

    def test_each_row_shows_its_scores_and_seconds_per_question(self) -> None:
        rows = _body_rows(_cookbook_output(cookbook_doc()), "Cookbook retrieval")

        # Config n scores 0.35 + n / 20 and took n × n_queries seconds.
        assert [row[1:] for row in rows if row[0].startswith(" ")] == [
            [f"{0.35 + n / 20:.3f}", f"{0.355 + n / 20:.3f}", f"{n:.2f}"]
            for n in range(1, len(cookbook_doc()["configs"]) + 1)
        ]

    def test_three_notes_follow_the_table_and_the_path_comes_last(self) -> None:
        out = _cookbook_output(cookbook_doc())

        assert "Chunker sweep" not in out
        assert _after_the_table(out) == [
            f" Blurbs: {_CHAT_MODEL} · 700 cached, 37 generated",
            " Rerank input, contextual hybrid + rerank, recall@10 per question:",
            "   content + blurb better on 14 · content only better on 9 · the rest tied",
            " Rerank documents over the 768-token cap: "
            "content + blurb 23 of 737 · content only 1 of 737",
            f"Results written to {_COOKBOOK_PATH}",
        ]

    def test_a_run_that_generated_nothing_says_so(self) -> None:
        doc = cookbook_doc()
        doc["blurbs"].update(reused=737, generated=0, generate_seconds=0.0)

        notes = _after_the_table(_cookbook_output(doc))

        assert notes[0] == f" Blurbs: {_CHAT_MODEL} · 737 cached, 0 generated"

    def test_a_cap_counted_in_characters_is_named_as_one(self) -> None:
        """The reranker's tokenizer could not be loaded, so the cap counted characters."""
        doc = cookbook_doc()
        doc["rerank_cap_counted_in"] = "chars"
        doc["rerank_docs_over_cap"] = {"content_only": 512, "content_and_blurb": 640}

        notes = _after_the_table(_cookbook_output(doc))

        assert notes[3] == (
            " Rerank documents over the 768-character cap: "
            "content + blurb 640 of 737 · content only 512 of 737"
        )

    def test_a_cap_that_changed_unit_mid_run_is_named_as_both(self) -> None:
        """The reranker's tokenizer loaded partway through the rerank rows."""
        doc = cookbook_doc()
        doc["rerank_cap_counted_in"] = "mixed"

        notes = _after_the_table(_cookbook_output(doc))

        assert notes[3] == (
            " Rerank documents over the 768-character, then 768-token, cap: "
            "content + blurb 23 of 737 · content only 1 of 737"
        )

    def test_a_model_name_prints_as_it_is_spelled(self) -> None:
        """Square brackets are console markup, and a file name may hold them."""
        doc = cookbook_doc()
        doc["chat_model"] = "qwen[q8]:rocket:.gguf"

        notes = _after_the_table(_cookbook_output(doc))

        assert notes[0] == " Blurbs: qwen[q8]:rocket:.gguf · 700 cached, 37 generated"

    def test_a_file_from_before_the_contextual_index_renders_its_table_and_path(self) -> None:
        doc = cookbook_doc()
        for key in _CONTEXTUAL_KEYS:
            del doc[key]
        doc["indexes"] = doc["indexes"][:1]
        doc["configs"] = _table_configs(NO_LLM_PER_QUERY, INDEXES[:1], _COOKBOOK_QUERIES)

        out = _cookbook_output(doc)

        rows = _body_rows(out, "Cookbook retrieval")
        assert [row[0] for row in rows] == [
            NONCONTEXTUAL_INDEX.label,
            *(f"  {strategy.label}" for strategy in _COOKBOOK_ROWS[NONCONTEXTUAL_INDEX.key]),
        ]
        # Nothing between the table's last line and the path.
        assert _after_the_table(out) == [f"Results written to {_COOKBOOK_PATH}"]


# ── chat-engine eval ─────────────────────────────────────────────────────

_CHAT_METHODS = ("hybrid", "reranked")


def _engine_summary(base: float) -> dict[str, Any]:
    return {
        method: {
            "all": _scores(base, (1,)),
            "follow_up": _scores(base + 0.05, (1,)),
            # Only the kinds a fixture set actually contains appear; the
            # renderer must skip the absent ones.
            "by_kind": {"pronoun": _scores(base + 0.1, (1,))},
        }
        for method in _CHAT_METHODS
    }


def _turn(
    index: int,
    *,
    kind: str | None,
    query: str,
    search_query: str,
    condensed: bool,
    ranks: dict[str, int | None],
) -> dict[str, Any]:
    return {
        "turn": index,
        "kind": kind,
        "query": query,
        "search_query": search_query,
        "condensed": condensed,
        "methods": {method: {"golden_ranks": dict(ranks)} for method in _CHAT_METHODS},
    }


def _conversations(*, engine_condenses: bool) -> list[dict[str, Any]]:
    follow_up_ranks: dict[str, int | None] = (
        {"depth": 2, "length": None} if engine_condenses else {"depth": None, "length": None}
    )
    return [
        {
            "name": "kelp-corridor",
            "turns": [
                _turn(
                    0,
                    kind=None,
                    query="How long is the kelp corridor?",
                    search_query="How long is the kelp corridor?",
                    condensed=False,
                    ranks={"length": 1},
                ),
                _turn(
                    1,
                    kind="pronoun",
                    query="How deep is it?",
                    search_query=(
                        "How deep is the kelp corridor?" if engine_condenses else "How deep is it?"
                    ),
                    condensed=engine_condenses,
                    ranks=follow_up_ranks,
                ),
            ],
        },
        {
            "name": "reactor",
            "turns": [
                _turn(
                    0,
                    kind=None,
                    query="What powers Aurora?",
                    search_query="What powers Aurora?",
                    condensed=False,
                    ranks={"power": 1},
                ),
                # Neither engine condenses this follow-up: the detail
                # table's "Searched with" column must fall back to a dash.
                _turn(
                    1,
                    kind="topic_shift",
                    query="And the backup system?",
                    search_query="And the backup system?",
                    condensed=False,
                    ranks={"backup": 3},
                ),
            ],
        },
    ]


def chat_doc() -> dict[str, Any]:
    return {
        "kind": "chat_eval",
        "n_conversations": 2,
        "n_turns": 4,
        "n_follow_up_turns": 2,
        "k_values": [1],
        "retrieval_configs": list(_CHAT_METHODS),
        "chunks_ingested": 37,
        "unresolved_facts": ["ghost-fact"],
        "engines": {
            "condense_context": {
                "summary": _engine_summary(0.7),
                "condense": {"calls": 1, "mean_latency_s": 8.612, "max_latency_s": 8.612},
                "conversations": _conversations(engine_condenses=True),
            },
            "simple": {
                "summary": _engine_summary(0.5),
                "condense": {"calls": 0, "mean_latency_s": None, "max_latency_s": None},
                "conversations": _conversations(engine_condenses=False),
            },
        },
        "rerank_max_doc_tokens": 768,
        "rerank_max_query_tokens": 256,
        "rerank_cap_counted_in": "tokens",
        "results_path": "/data/eval/results/20260721-chat.json",
    }


class TestShowChatResults:
    def test_summary_covers_both_methods_and_present_kinds_only(self) -> None:
        with console.capture() as capture:
            cli_app._show_chat_results(chat_doc())
        out = capture.get()
        assert "2 conversations" in out
        assert "4 turns" in out and "2 follow-ups" in out
        assert "all turns" in out and "follow-ups" in out
        assert "pronoun" in out
        # Slices absent from by_kind are skipped, not rendered as blanks.
        assert "elliptical" not in out
        assert "0.700" in out and "0.500" in out  # per-engine "all" recall

    def test_detail_table_ranks_rewrites_and_dashes(self) -> None:
        with console.capture() as capture:
            cli_app._show_chat_results(chat_doc())
        out = capture.get()
        # Follow-ups only, scored under the preferred 'reranked' method.
        assert "reranked" in out
        assert "kelp-corridor" in out and "reactor" in out
        assert "topic_shift" in out
        # condense_context found the golden at rank 2; simple missed (—).
        assert "2" in out and "—" in out
        # The rewrite that drove retrieval is shown.
        assert "How deep is the kelp" in out

    def test_condense_stats_unresolved_facts_and_path(self) -> None:
        with console.capture() as capture:
            cli_app._show_chat_results(chat_doc())
        out = capture.get()
        assert "1 condense call(s)" in out
        assert "8.612" in out
        assert "no condense calls" in out  # the simple engine
        assert "ghost-fact" in out
        assert "20260721-chat.json" in out


# ── the rerank cap note (matrix and chat) ───────────────────────────────

# Each summary, by the document it renders.
_CAP_NOTED_RUNS = {
    "matrix": (matrix_doc, cli_app._show_matrix_results),
    "chat": (chat_doc, cli_app._show_chat_results),
}


def _summary(run: str, change: Callable[[dict[str, Any]], None]) -> list[str]:
    """The lines of ``run``'s summary over its document, changed by ``change``."""
    make_doc, show = _CAP_NOTED_RUNS[run]
    doc = make_doc()
    change(doc)
    with console.capture() as capture:
        show(doc)
    return capture.get().rstrip().splitlines()


def _drop_the_cap(doc: dict[str, Any]) -> None:
    for key in _RERANK_CAP_KEYS:
        del doc[key]


@pytest.mark.parametrize("run", list(_CAP_NOTED_RUNS))
class TestRerankCapNote:
    @pytest.mark.parametrize(
        "change",
        [lambda doc: None, _drop_the_cap],
        ids=["tokens-throughout", "file-from-before-the-cap"],
    )
    def test_a_cap_that_counted_tokens_or_was_not_recorded_goes_unsaid(
        self, run: str, change: Callable[[dict[str, Any]], None]
    ) -> None:
        lines = _summary(run, change)

        assert not [line for line in lines if "Rerank rows" in line]
        assert lines[-1].startswith("Results written to ")

    def test_a_cap_counted_in_characters_is_named_as_one_above_the_path(self, run: str) -> None:
        lines = _summary(run, lambda doc: doc.update(rerank_cap_counted_in="chars"))

        assert lines[-2] == (
            " Rerank rows measured under the 768-character cap: "
            "the reranker's tokenizer did not load"
        )
        assert lines[-1].startswith("Results written to ")

    def test_a_cap_that_changed_unit_mid_run_is_named_as_both(self, run: str) -> None:
        lines = _summary(run, lambda doc: doc.update(rerank_cap_counted_in="mixed"))

        assert lines[-2] == (
            " Rerank rows measured under the 768-character, then 768-token, cap: "
            "the reranker's tokenizer loaded partway through"
        )


# ── graph bake-off ───────────────────────────────────────────────────────


def _graph_engine(
    *,
    fact_recall: float,
    provenance: float | None,
    reported: int,
    build: dict[str, Any] | None,
    incremental: dict[str, Any] | None,
    errors: int = 0,
) -> dict[str, Any]:
    def summary(scale: float, n: int) -> dict[str, Any]:
        return {
            "n_queries": n,
            "fact_recall": round(fact_recall * scale, 4),
            "provenance_recall": None if provenance is None else round(provenance * scale, 4),
            "n_provenance_reported": reported,
            "mean_latency_s": 12.5,
            "errors": errors,
        }

    return {
        "workdir": "data/eval/graph/smoke/lightrag",
        "build": build,
        "incremental": incremental,
        "session_wall_clock_s": 640.0,
        "summary": summary(1.0, 3),
        "by_kind": {"aggregation": summary(1.0, 2), "relation": summary(0.5, 1)},
        "queries": [],
    }


def graph_doc() -> dict[str, Any]:
    return {
        "kind": "graph_eval",
        "profile": "smoke",
        "message_target": None,
        "corpus_stem": "smoke",
        "seed": 13,
        "n_queries": 3,
        "kinds": ["aggregation", "verification", "relation"],
        "mode": None,
        "skip_build": False,
        "incremental_new_messages": 10,
        "corpus": {
            "messages": 226,
            "scripted": 226,
            "filler": 0,
            "tapbacks": 7,
            "threads": 10,
            "first_timestamp": "2014-03-04T18:22:00+00:00",
            "last_timestamp": "2024-08-09T09:00:00+00:00",
        },
        "engine_versions": {"lightrag": "1.5.4", "graphiti": None},
        "engines": {
            "lightrag": _graph_engine(
                fact_recall=0.667,
                provenance=0.85,
                reported=3,
                build={
                    "messages_seen": 226,
                    "wall_clock_s": 310.1,
                    "failures": ["transcript 4 timed out after 600s"],
                    "stats": {"entities": 9, "relations": 5, "communities": None},
                },
                incremental={
                    "messages_seen": 236,
                    "wall_clock_s": 41.2,
                    "failures": [],
                    "stats": {"entities": 11, "relations": 6, "communities": None},
                    "new_messages": 10,
                    "stats_before": {"entities": 9, "relations": 5, "communities": None},
                },
            ),
            # The honest-null engine: correct answers, no citable provenance.
            "graphiti": _graph_engine(
                fact_recall=0.5,
                provenance=None,
                reported=0,
                errors=1,
                build={
                    "messages_seen": 226,
                    "wall_clock_s": 1084.7,
                    "failures": [],
                    "stats": {"entities": 10, "relations": 7, "communities": 4},
                },
                incremental=None,
            ),
        },
        "results_path": "/data/eval/results/20260726-graph.json",
    }


class TestShowGraphResults:
    def test_headline_covers_every_engine_and_its_numbers(self) -> None:
        with console.capture() as capture:
            cli_app._show_graph_results(graph_doc())
        out = capture.get()
        assert "GraphRAG bake-off" in out
        assert "226 messages" in out and "10 threads" in out
        assert "lightrag" in out and "graphiti" in out
        assert "1.5.4" in out
        assert "310.1" in out and "1084.7" in out  # index wall clock
        assert "9/5/—" in out  # entities/relations/communities, — where absent
        assert "10/7/4" in out
        assert "41.2" in out  # the incremental delta's wall clock
        assert "0.667" in out and "0.850" in out

    def test_an_engine_without_provenance_reads_as_null_not_zero(self) -> None:
        with console.capture() as capture:
            cli_app._show_graph_results(graph_doc())
        out = capture.get()
        assert "surfaced no message provenance" in out
        assert "reported as null, not zero" in out

    def test_kind_slices_and_failure_notes(self) -> None:
        with console.capture() as capture:
            cli_app._show_graph_results(graph_doc())
        out = capture.get()
        assert "By question kind" in out
        assert "aggregation" in out and "relation" in out
        assert "1 indexing failure(s)" in out
        assert "timed out" in out
        assert "1 query(ies) raised" in out
        assert "20260726-graph.json" in out

    def test_a_capped_run_says_so(self) -> None:
        """A capped corpus's numbers only compare to the same corpus."""
        doc = graph_doc()
        doc["profile"] = "full"
        doc["message_target"] = 1000
        doc["corpus_stem"] = "full-mt1000"
        with console.capture() as capture:
            cli_app._show_graph_results(doc)
        out = capture.get()
        assert "--message-target 1000" in out
        assert "full-mt1000" in out

    def test_an_uncapped_run_says_nothing_about_a_cap(self) -> None:
        with console.capture() as capture:
            cli_app._show_graph_results(graph_doc())
        assert "--message-target" not in capture.get()

    def test_a_result_file_predating_the_cap_still_renders(self) -> None:
        doc = graph_doc()
        del doc["message_target"]
        del doc["corpus_stem"]
        with console.capture() as capture:
            cli_app._show_graph_results(doc)
        out = capture.get()
        assert "GraphRAG bake-off" in out
        assert "--message-target" not in out

    def test_a_skip_build_run_renders_without_build_numbers(self) -> None:
        doc = graph_doc()
        doc["skip_build"] = True
        for engine in doc["engines"].values():
            engine["build"] = None
            engine["incremental"] = None
        with console.capture() as capture:
            cli_app._show_graph_results(doc)
        out = capture.get()
        assert "reused each engine's existing graph" in out
        assert "310.1" not in out
        assert "0.667" in out  # scores still render


# ── OCR benchmark ────────────────────────────────────────────────────────


def ocr_doc() -> dict[str, Any]:
    return {
        "kind": "ocr_benchmark",
        "k_values": [5],
        "fixtures": ["scan-a.pdf", "scan-b.pdf"],
        "n_scanned_queries": 4,
        "engines": {
            "tesseract": {
                "intrinsic": {"overall": {"cer": 0.0421, "wer": 0.1234, "pages_per_sec": 1.52}},
                "retrieval": {
                    "unresolvable_golden_refs": [],
                    "methods": {"semantic": _scores(0.75, (5,)), "hybrid": _scores(0.85, (5,))},
                },
            },
            "easyocr": {
                "intrinsic": {"overall": {"cer": 0.1005, "wer": 0.2311, "pages_per_sec": 0.44}},
                "retrieval": {
                    "unresolvable_golden_refs": ["docbbb0000000000::4"],
                    "methods": {"semantic": _scores(0.5, (5,))},
                },
            },
        },
        "results_path": "/data/eval/results/20260721-ocr.json",
    }


class TestShowOcrResults:
    def test_intrinsic_table_lists_every_engine(self) -> None:
        with console.capture() as capture:
            cli_app._show_ocr_results(ocr_doc())
        out = capture.get()
        assert "2 fixture PDFs" in out
        assert "tesseract" in out and "easyocr" in out
        assert "0.0421" in out and "0.2311" in out
        assert "1.520" in out  # pages/sec, .3f

    def test_retrieval_impact_and_unresolvable_warning(self) -> None:
        with console.capture() as capture:
            cli_app._show_ocr_results(ocr_doc())
        out = capture.get()
        assert "scanned-doc" in out  # the title wraps to the table width
        assert "0.750" in out and "0.850" in out and "0.500" in out
        # easyocr's drifted golden ref is reported as guaranteed misses.
        assert "docbbb0000000000::4" in out
        assert "counted as misses" in out
        assert "20260721-ocr.json" in out
