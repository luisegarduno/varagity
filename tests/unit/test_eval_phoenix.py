"""Unit tests for the Phoenix importer (``varagity.eval.phoenix``).

Phoenix is never contacted. :class:`FakePhoenix` stands in for
``phoenix.client.Client``: it keeps what an import leaves behind (datasets,
experiments, each run's output and scores) and records every call, so a
refusal can be shown to come before any. It runs an experiment as the real
client does: the task is bound by its parameter's name, what Phoenix stores
is JSON, the evaluators are wrapped and scored by the client's own
``create_evaluator``, and each score comes back as the client's own
``ExperimentEvaluationRun`` — one Phoenix refused to store included, with
no error and only its placeholder id to tell it apart.

The runs under import are measured, not hand-written: each config's scores
and ranks come from :func:`~varagity.eval.evaluate.measure_retriever` over
scripted ranked lists, as the matrix and cookbook runners write them. So
"the experiment's means equal the file's numbers" checks the importer
against the eval's own scoring, not against itself.
"""

import functools
import inspect
import itertools
import json
import random
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx
from phoenix.client import Client
from phoenix.client.experiments import create_evaluator
from phoenix.client.resources.datasets import DatasetUploadError
from phoenix.client.resources.experiments.types import DRY_RUN, ExperimentEvaluationRun

from tests.unit.test_cli_eval import chat_doc, graph_doc, matrix_doc, ocr_doc
from tests.unit.test_eval_runs import (
    LOOPS,
    NO_CHART_K,
    OUT_OF_RANGE_TIMESTAMPS,
    UNHASHABLE_KINDS,
    UNSENDABLE_CHARTED_RUNS,
    with_k_values,
    write_loops,
    write_run,
)
from varagity.cli import app as cli_app
from varagity.debug.show import console
from varagity.eval.datasets import ResolvedGoldenEntry
from varagity.eval.evaluate import K_VALUES, measure_retriever, pass_at_k, recall_at_k
from varagity.eval.phoenix import (
    DEFAULT_URL,
    PhoenixImport,
    PhoenixImportError,
    _shortfall,
    import_order,
    import_run,
    question_scores,
)
from varagity.eval.strategies import INDEXES, NO_LLM_PER_QUERY, STRATEGIES, config_key

COOKBOOK_RUN = "20261203T224004Z-cookbook"
MATRIX_RUN = "20261202T195022Z-matrix"
_QUESTIONS = 12
# Every chunk a scripted retriever can return: 60, so a list of 20 holds a
# golden chunk about a third of the time and the scores vary by config and k.
_POOL = [f"doc_{doc}_chunk_{chunk}" for doc in range(10) for chunk in range(6)]


# ── measured runs ────────────────────────────────────────────────────────


class _Ranked:
    """A retriever returning a fixed ranked list per question."""

    def __init__(self, ranked: Mapping[str, list[str]]) -> None:
        self.ranked = ranked

    def retrieve(self, query: str, k: int, verbose: int | None = None) -> list[SimpleNamespace]:
        return [SimpleNamespace(chunk_id=chunk_id) for chunk_id in self.ranked[query][:k]]


def measured_run(*, cookbook: bool = True, seed: int = 7) -> dict[str, Any]:
    """A charted run measured over scripted retrievers, as its runner writes it.

    ``cookbook``: the cookbook's configs (the rows that call no LLM per
    question, on both indexes) and each question's ``golden_labels``; else
    the matrix's whole strategy table. Ranked lists are distinct chunk ids,
    as a retriever returns them.
    """
    rng = random.Random(seed)
    entries = [
        ResolvedGoldenEntry(
            query=f"question {position}?",
            relevant=[],
            chunk_ids=rng.sample(_POOL, rng.randint(1, 3)),
        )
        for position in range(_QUESTIONS)
    ]
    configs: dict[str, Any] = {}
    ranks: dict[str, list[dict[str, int | None]]] = {}
    for index in INDEXES:
        for strategy in NO_LLM_PER_QUERY if cookbook else STRATEGIES:
            if index.key not in strategy.indexes:
                continue
            key = config_key(strategy, index)
            retriever = _Ranked({entry.query: rng.sample(_POOL, 20) for entry in entries})
            summary, ranks[key] = measure_retriever(retriever, entries, k_values=K_VALUES)
            configs[key] = {
                "label": strategy.label,
                "index": index.key,
                "six": strategy.six,
                "seconds": 1.5,
                **summary,
            }
    per_query: list[dict[str, Any]] = []
    for position, entry in enumerate(entries):
        question: dict[str, Any] = {"query": entry.query, "golden": entry.chunk_ids}
        if cookbook:
            question["golden_labels"] = [chunk_id.replace("_", " ") for chunk_id in entry.chunk_ids]
        question["golden_ranks"] = {
            key: config_ranks[position] for key, config_ranks in ranks.items()
        }
        per_query.append(question)
    document: dict[str, Any] = {
        "kind": "cookbook_retrieval" if cookbook else "retrieval_matrix",
        "n_queries": len(entries),
        "k_values": list(K_VALUES),
        "indexes": [{"key": index.key, "label": index.label} for index in INDEXES],
        "configs": configs,
        "per_query": per_query,
    }
    if cookbook:
        document["dataset"] = {"repo": "anthropics/claude-cookbooks", "commit": "ed9b068"}
    else:
        document["corpus"] = "tests/fixtures/corpus"
    return document


# ── the fake client ──────────────────────────────────────────────────────


def _stored(value: Any) -> Any:
    """``value`` as Phoenix gives it back: through JSON."""
    return json.loads(json.dumps(value))


@dataclass
class FakeDataset:
    """What ``datasets.create_dataset`` returns: the fields the importer reads."""

    id: str
    name: str
    description: str | None
    examples: list[dict[str, Any]]


@dataclass
class FakeExperiment:
    """One experiment as Phoenix keeps it, with each run's output and scores."""

    id: str
    dataset_id: str
    name: str
    description: str | None
    metadata: dict[str, Any]
    outputs: list[Any] = field(default_factory=list)
    evaluations: list[ExperimentEvaluationRun] = field(default_factory=list)

    @property
    def scores(self) -> dict[str, list[float]]:
        """The stored scores by evaluator name, in the order they were stored."""
        by_name: dict[str, list[float]] = {}
        for evaluation in self.evaluations:
            assert isinstance(evaluation.result, dict)
            by_name.setdefault(evaluation.name, []).append(evaluation.result["score"])
        return by_name


# When the fake's evaluation runs started and ended: only the client's
# dataclass needs them.
_NOW = datetime(2026, 12, 3, 22, 40, 4, tzinfo=UTC)


class FakePhoenix:
    """A stand-in for ``phoenix.client.Client`` with ``datasets`` and ``experiments``.

    ``calls`` records every call, in order, by name (and the dataset or
    experiment it is about). ``fail`` maps a call's name to the error it
    raises; ``fail_on_experiment`` raises only from the N-th
    ``run_experiment`` (1-based). ``returned`` keeps what each
    ``run_experiment`` returned.

    The rest lose part of every experiment, the ways the real client can.
    With ``drop_runs`` or ``drop_scores``, that many task runs, or scores,
    are never made (a Ctrl-C, or a request the client could not finish):
    Phoenix doesn't have them, and ``run_experiment`` doesn't return them.
    ``refuse_scores`` has Phoenix refuse that many scores (an HTTP error on
    their ``POST v1/experiment_evaluations``): the client logs it and
    returns them anyway, with no error and the placeholder ``DRY_RUN_…`` id
    they were made with, but ``get_experiment`` (a read of what Phoenix
    stored) leaves them out.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.datasets_by_name: dict[str, FakeDataset] = {}
        self.experiments_by_id: dict[str, FakeExperiment] = {}
        self.fail: dict[str, BaseException] = {}
        self.fail_on_experiment: tuple[int, BaseException] | None = None
        self.drop_runs = 0
        self.drop_scores = 0
        self.refuse_scores = 0
        self.returned: list[dict[str, Any]] = []
        self._ids = itertools.count()
        self.datasets = SimpleNamespace(list=self._list_datasets, create_dataset=self._create)
        self.experiments = SimpleNamespace(
            run_experiment=self._run_experiment,
            get_experiment=self._get_experiment,
            list=self._list_experiments,
            delete=self._delete,
            get_dataset_experiments_url=self._url,
        )

    def _call(self, name: str, about: str) -> None:
        self.calls.append((name, about))
        if name in self.fail:
            raise self.fail[name]

    # datasets

    def _list_datasets(self) -> list[dict[str, Any]]:
        self._call("datasets.list", "")
        return [
            {"id": dataset.id, "name": dataset.name, "example_count": len(dataset.examples)}
            for dataset in self.datasets_by_name.values()
        ]

    def _create(
        self,
        *,
        name: str,
        inputs: list[dict[str, Any]],
        outputs: list[dict[str, Any]],
        metadata: list[dict[str, Any]],
        dataset_description: str | None = None,
        timeout: int | None = None,
    ) -> FakeDataset:
        """Upsert by name, as Phoenix's ``update`` upload does: one example per row."""
        self._call("datasets.create_dataset", name)
        examples = [
            {
                "id": f"{name}/{position}",
                "input": _stored(row),
                "output": _stored(out),
                "metadata": _stored(meta),
            }
            for position, (row, out, meta) in enumerate(zip(inputs, outputs, metadata, strict=True))
        ]
        dataset = self.datasets_by_name.get(name)
        if dataset is None:
            dataset = FakeDataset(
                f"ds-{len(self.datasets_by_name)}", name, dataset_description, examples
            )
            self.datasets_by_name[name] = dataset
        else:
            dataset.examples, dataset.description = examples, dataset_description
        return dataset

    # experiments

    def _run_experiment(
        self,
        *,
        dataset: FakeDataset,
        task: Callable[..., Any],
        evaluators: Mapping[str, Callable[..., Any]],
        experiment_name: str,
        experiment_description: str,
        experiment_metadata: Mapping[str, Any],
        print_summary: bool = True,
    ) -> dict[str, Any]:
        self._call("experiments.run_experiment", experiment_name)
        ran = sum(1 for name, _ in self.calls if name == "experiments.run_experiment")
        if self.fail_on_experiment is not None and self.fail_on_experiment[0] == ran:
            raise self.fail_on_experiment[1]
        assert print_summary is False
        experiment = FakeExperiment(
            id=f"exp-{next(self._ids)}",
            dataset_id=dataset.id,
            name=experiment_name,
            description=experiment_description,
            metadata=_stored(dict(experiment_metadata)),
        )
        self.experiments_by_id[experiment.id] = experiment
        wrapped = [create_evaluator(name=name)(evaluate) for name, evaluate in evaluators.items()]
        evaluation_runs: list[ExperimentEvaluationRun] = []
        examples = dataset.examples[: len(dataset.examples) - self.drop_runs]
        made = len(examples) * len(wrapped) - self.drop_scores
        for position, example in enumerate(examples):
            output = _stored(_bind_task(task, example))
            experiment.outputs.append(output)
            for evaluator in wrapped:
                if len(evaluation_runs) == made:
                    break
                result = evaluator.evaluate(
                    output=output,
                    expected=example["output"],
                    input=example["input"],
                    metadata=example["metadata"],
                )
                evaluation = ExperimentEvaluationRun(
                    experiment_run_id=f"{experiment.id}/run-{position}",
                    start_time=_NOW,
                    end_time=_NOW,
                    name=evaluator.name,
                    annotator_kind=evaluator.kind,
                    result=result,
                )
                if len(evaluation_runs) >= self.refuse_scores:
                    # Stored: Phoenix's id replaces the placeholder.
                    evaluation = replace(evaluation, id=f"ExperimentEvaluation:{next(self._ids)}")
                    experiment.evaluations.append(evaluation)
                evaluation_runs.append(evaluation)
        returned = {
            "experiment_id": experiment.id,
            "task_runs": [{"output": output, "error": None} for output in experiment.outputs],
            "evaluation_runs": evaluation_runs,
        }
        self.returned.append(returned)
        return returned

    def _get_experiment(self, *, experiment_id: str) -> dict[str, Any]:
        """Read an experiment back from Phoenix: only the runs and scores it stored."""
        self._call("experiments.get_experiment", experiment_id)
        experiment = self.experiments_by_id[experiment_id]
        return {
            "experiment_id": experiment.id,
            "dataset_id": experiment.dataset_id,
            "task_runs": [{"output": output, "error": None} for output in experiment.outputs],
            "evaluation_runs": list(experiment.evaluations),
        }

    def _list_experiments(self, *, dataset_id: str) -> list[dict[str, Any]]:
        self._call("experiments.list", dataset_id)
        return [
            {"id": experiment.id, "name": experiment.name}
            for experiment in reversed(self.experiments_by_id.values())  # newest first
            if experiment.dataset_id == dataset_id
        ]

    def _delete(self, *, experiment_id: str, delete_project: bool = False) -> None:
        self._call("experiments.delete", experiment_id)
        assert delete_project is True, "an experiment's traces go with it"
        del self.experiments_by_id[experiment_id]

    def _url(self, dataset_id: str) -> str:
        return f"{DEFAULT_URL}/datasets/{dataset_id}/experiments"

    # what the tests read

    def experiments_of(self, name: str) -> list[FakeExperiment]:
        """The dataset's experiments, in the order they were created."""
        dataset_id = self.datasets_by_name[name].id
        return [e for e in self.experiments_by_id.values() if e.dataset_id == dataset_id]


def _bind_task(task: Callable[..., Any], example: Mapping[str, Any]) -> Any:
    """Call a one-parameter task as the client does: bound by the parameter's name."""
    (parameter,) = inspect.signature(task).parameters
    values = {
        "input": example["input"],
        "expected": example["output"],
        "reference": example["output"],
        "metadata": example["metadata"],
        "example": example,
    }
    return task(values.get(parameter, example["input"]))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


@pytest.fixture
def phoenix() -> FakePhoenix:
    return FakePhoenix()


def _import(
    results_dir: Path, phoenix: FakePhoenix, name: str | None = COOKBOOK_RUN, **options: Any
) -> PhoenixImport:
    return import_run(name, results_dir=results_dir, client=phoenix, **options)


# ── question_scores and import_order ─────────────────────────────────────


class TestQuestionScores:
    def test_recall_then_pass_at_each_k(self) -> None:
        ranks = {"a": 1, "b": 7, "c": None}
        assert question_scores(ranks, (5, 10)) == {
            "recall@5": pytest.approx(1 / 3),
            "recall@10": pytest.approx(2 / 3),
            "pass@5": 0.0,
            "pass@10": 0.0,
        }

    def test_a_question_passes_once_every_golden_chunk_is_in(self) -> None:
        assert question_scores({"a": 3, "b": 20}, (5, 20)) == {
            "recall@5": 0.5,
            "recall@20": 1.0,
            "pass@5": 0.0,
            "pass@20": 1.0,
        }

    def test_a_rank_of_exactly_k_is_in_the_top_k(self) -> None:
        assert question_scores({"a": 5}, (5,))["recall@5"] == 1.0
        assert question_scores({"a": 6}, (5,))["recall@5"] == 0.0

    def test_scores_what_recall_at_k_and_pass_at_k_score_from_the_list(self) -> None:
        """The ranks a retrieved list leaves behind score as the list itself does."""
        rng = random.Random(11)
        for _ in range(200):
            golden = rng.sample(_POOL, rng.randint(1, 4))
            retrieved = rng.sample(_POOL, 20)
            positions = {chunk_id: rank for rank, chunk_id in enumerate(retrieved, start=1)}
            scores = question_scores({c: positions.get(c) for c in golden}, K_VALUES)
            for k in K_VALUES:
                assert scores[f"recall@{k}"] == recall_at_k(golden, retrieved, k)
                assert scores[f"pass@{k}"] == pass_at_k(golden, retrieved, k)

    def test_no_golden_chunk_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one golden"):
            question_scores({}, (5,))

    def test_a_k_that_is_not_positive_raises(self) -> None:
        with pytest.raises(ValueError, match="k must be positive"):
            question_scores({"a": 1}, (0,))


class TestImportOrder:
    def test_the_six_come_last_each_group_in_file_order(self) -> None:
        document = measured_run()
        order = import_order(document)
        assert order == [
            "bm25_contextual",
            "hybrid_rerank_content_only_contextual",
            "semantic_noncontextual",
            "hybrid_noncontextual",
            "hybrid_rerank_noncontextual",
            "semantic_contextual",
            "hybrid_contextual",
            "hybrid_rerank_contextual",
        ]

    def test_a_matrix_run_keeps_its_six_in_phoenixs_seven_newest(self) -> None:
        configs = measured_run(cookbook=False)["configs"]
        order = import_order({"configs": configs})
        assert sorted(order) == sorted(configs)
        assert [configs[key]["six"] for key in order[-6:]] == [True] * 6

    def test_a_document_without_configs_orders_nothing(self) -> None:
        assert import_order({}) == []


# ── an import ────────────────────────────────────────────────────────────


class TestImport:
    def test_one_dataset_named_after_the_run_with_one_example_per_question(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        document = measured_run()
        write_run(tmp_path, COOKBOOK_RUN, document)
        imported = _import(tmp_path, phoenix)
        (dataset,) = phoenix.datasets_by_name.values()
        assert dataset.name == COOKBOOK_RUN
        assert imported.run == COOKBOOK_RUN
        assert imported.examples == len(dataset.examples) == _QUESTIONS
        for position, (example, question) in enumerate(
            zip(dataset.examples, document["per_query"], strict=True)
        ):
            assert example["input"] == {"query": question["query"]}
            assert example["output"] == {"golden": question["golden"]}
            assert example["metadata"] == {
                "i": position,
                "golden_labels": question["golden_labels"],
            }
        assert dataset.description is not None
        assert "anthropics/claude-cookbooks@ed9b068" in dataset.description
        assert imported.url == f"{DEFAULT_URL}/datasets/{dataset.id}/experiments"

    def test_a_matrix_run_has_no_golden_labels_to_carry(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        write_run(tmp_path, MATRIX_RUN, measured_run(cookbook=False))
        _import(tmp_path, phoenix, MATRIX_RUN)
        (dataset,) = phoenix.datasets_by_name.values()
        assert [example["metadata"] for example in dataset.examples] == [
            {"i": position} for position in range(_QUESTIONS)
        ]
        assert "tests/fixtures/corpus" in (dataset.description or "")

    def test_one_experiment_per_config_the_six_last(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        document = measured_run()
        write_run(tmp_path, COOKBOOK_RUN, document)
        imported = _import(tmp_path, phoenix)
        experiments = phoenix.experiments_of(COOKBOOK_RUN)
        assert [e.name for e in experiments] == import_order(document)
        assert list(imported.experiments) == import_order(document)
        for experiment in experiments:
            config = document["configs"][experiment.name]
            assert experiment.metadata == {
                "run": COOKBOOK_RUN,
                "label": config["label"],
                "index": config["index"],
                "six": config["six"],
            }
        by_name = {e.name: e for e in experiments}
        assert by_name["hybrid_rerank_contextual"].description == (
            "hybrid + rerank on the contextual index"
        )
        assert (
            by_name["semantic_noncontextual"].description == "semantic on the non-contextual index"
        )

    def test_each_task_looks_up_the_saved_ranks_of_its_question(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        document = measured_run()
        write_run(tmp_path, COOKBOOK_RUN, document)
        _import(tmp_path, phoenix)
        for experiment in phoenix.experiments_of(COOKBOOK_RUN):
            assert experiment.outputs == [
                {"golden_ranks": question["golden_ranks"][experiment.name]}
                for question in document["per_query"]
            ]

    @pytest.mark.parametrize("cookbook", [True, False], ids=["cookbook", "matrix"])
    def test_each_experiments_means_are_its_configs_scores_in_the_file(
        self, tmp_path: Path, phoenix: FakePhoenix, cookbook: bool
    ) -> None:
        """★ The upload carries the numbers ``/evals`` charts, at every k."""
        name = COOKBOOK_RUN if cookbook else MATRIX_RUN
        document = measured_run(cookbook=cookbook)
        write_run(tmp_path, name, document)
        _import(tmp_path, phoenix, name)
        experiments = phoenix.experiments_of(name)
        assert len(experiments) == len(document["configs"])
        for experiment in experiments:
            config = document["configs"][experiment.name]
            assert set(experiment.scores) == {
                f"{metric}@{k}" for metric in ("recall", "pass") for k in K_VALUES
            }
            for k in K_VALUES:
                assert _mean(experiment.scores[f"recall@{k}"]) == pytest.approx(
                    config["recall"][str(k)]
                )
                assert _mean(experiment.scores[f"pass@{k}"]) == pytest.approx(
                    config["pass"][str(k)]
                )

    def test_scores_at_the_runs_own_k_values(self, tmp_path: Path, phoenix: FakePhoenix) -> None:
        document = measured_run()
        document["k_values"] = [20]
        write_run(tmp_path, COOKBOOK_RUN, document)
        _import(tmp_path, phoenix)
        for experiment in phoenix.experiments_of(COOKBOOK_RUN):
            assert set(experiment.scores) == {"recall@20", "pass@20"}

    def test_without_a_name_the_newest_charted_run_is_imported(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        write_run(tmp_path, MATRIX_RUN, measured_run(cookbook=False))
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        write_run(tmp_path, "20261205T101010Z-chat", chat_doc())  # newer, but not charted
        imported = _import(tmp_path, phoenix, None)
        assert imported.run == COOKBOOK_RUN
        assert list(phoenix.datasets_by_name) == [COOKBOOK_RUN]

    @pytest.mark.parametrize("kind", UNHASHABLE_KINDS)
    def test_without_a_name_a_newer_run_whose_kind_is_no_string_is_passed_over(
        self, tmp_path: Path, phoenix: FakePhoenix, kind: Any
    ) -> None:
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        odd = {**measured_run(cookbook=False), "kind": kind}
        write_run(tmp_path, "20261204T000000Z-matrix", odd)
        imported = _import(tmp_path, phoenix, None)
        assert imported.run == COOKBOOK_RUN
        assert list(phoenix.datasets_by_name) == [COOKBOOK_RUN]

    @pytest.mark.parametrize("document", UNSENDABLE_CHARTED_RUNS)
    def test_without_a_name_a_newer_charted_run_the_api_cant_send_is_passed_over(
        self, tmp_path: Path, phoenix: FakePhoenix, document: dict[str, Any]
    ) -> None:
        """It would chart, but it won't open, so it lists as unreadable rather than as charted."""
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        write_run(tmp_path, "20261204T000000Z-cookbook", document)
        imported = _import(tmp_path, phoenix, None)
        assert imported.run == COOKBOOK_RUN
        assert list(phoenix.datasets_by_name) == [COOKBOOK_RUN]

    @pytest.mark.parametrize("k_values", NO_CHART_K)
    def test_without_a_name_a_newer_run_with_no_k_to_chart_is_passed_over(
        self, tmp_path: Path, phoenix: FakePhoenix, k_values: Any
    ) -> None:
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        write_run(tmp_path, "20261204T000000Z-cookbook", with_k_values(measured_run(), k_values))
        imported = _import(tmp_path, phoenix, None)
        assert imported.run == COOKBOOK_RUN
        assert list(phoenix.datasets_by_name) == [COOKBOOK_RUN]

    def test_without_a_name_a_newer_symlink_loop_is_passed_over(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        write_loops(tmp_path)
        imported = _import(tmp_path, phoenix, None)
        assert imported.run == COOKBOOK_RUN
        assert list(phoenix.datasets_by_name) == [COOKBOOK_RUN]

    @pytest.mark.parametrize("timestamp", OUT_OF_RANGE_TIMESTAMPS)
    def test_without_a_name_a_newer_run_whose_timestamp_has_no_moment_in_utc_is_passed_over(
        self, tmp_path: Path, phoenix: FakePhoenix, timestamp: str
    ) -> None:
        """Finding the newest charted run reads every run's timestamp, a chat run's too."""
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        write_run(tmp_path, "20261205T101010Z-chat", {**chat_doc(), "timestamp": timestamp})
        imported = _import(tmp_path, phoenix, None)
        assert imported.run == COOKBOOK_RUN
        assert list(phoenix.datasets_by_name) == [COOKBOOK_RUN]

    @pytest.mark.parametrize("timestamp", OUT_OF_RANGE_TIMESTAMPS)
    def test_a_run_whose_timestamp_has_no_moment_in_utc_imports(
        self, tmp_path: Path, phoenix: FakePhoenix, timestamp: str
    ) -> None:
        """Phoenix is sent no time of the run's, so an unreadable one refuses nothing."""
        document = {**measured_run(), "timestamp": timestamp}
        write_run(tmp_path, COOKBOOK_RUN, document)
        imported = _import(tmp_path, phoenix)
        assert imported.run == COOKBOOK_RUN
        assert imported.examples == _QUESTIONS
        assert list(imported.experiments) == import_order(document)
        assert [e.name for e in phoenix.experiments_of(COOKBOOK_RUN)] == import_order(document)

    def test_connects_to_the_url_it_is_given(
        self, tmp_path: Path, phoenix: FakePhoenix, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a client, one is made for ``base_url`` (and nothing else)."""
        import phoenix.client as phoenix_client

        made: list[dict[str, Any]] = []

        def client(**kwargs: Any) -> FakePhoenix:
            made.append(kwargs)
            return phoenix

        monkeypatch.setattr(phoenix_client, "Client", client)
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        import_run(COOKBOOK_RUN, base_url="http://phoenix:6006", results_dir=tmp_path)
        assert made == [{"base_url": "http://phoenix:6006"}]
        assert list(phoenix.datasets_by_name) == [COOKBOOK_RUN]


class TestImportingAgain:
    def test_is_refused_without_replace_and_names_the_flag(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        _import(tmp_path, phoenix)
        calls = len(phoenix.calls)
        with pytest.raises(PhoenixImportError, match="--replace") as refused:
            _import(tmp_path, phoenix)
        assert COOKBOOK_RUN in str(refused.value)
        assert phoenix.calls[calls:] == [("datasets.list", "")]  # it only looked
        assert len(phoenix.experiments_of(COOKBOOK_RUN)) == 8

    def test_with_replace_deletes_the_old_experiments_first(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        document = measured_run()
        write_run(tmp_path, COOKBOOK_RUN, document)
        _import(tmp_path, phoenix)
        old = {e.id for e in phoenix.experiments_of(COOKBOOK_RUN)}
        calls = len(phoenix.calls)
        imported = _import(tmp_path, phoenix, replace=True)
        again = [name for name, _ in phoenix.calls[calls:]]
        deletes = [about for name, about in phoenix.calls[calls:] if name == "experiments.delete"]
        assert set(deletes) == old
        assert again[: 2 + len(old)] == [
            "datasets.list",
            "experiments.list",
            *["experiments.delete"] * len(old),
        ]
        assert again[2 + len(old)] == "datasets.create_dataset"
        # One dataset still, with one example per question and one experiment per config.
        (dataset,) = phoenix.datasets_by_name.values()
        assert imported.examples == len(dataset.examples) == _QUESTIONS
        assert [e.name for e in phoenix.experiments_of(COOKBOOK_RUN)] == import_order(document)

    def test_replace_on_a_run_phoenix_lacks_is_a_first_import(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        _import(tmp_path, phoenix, replace=True)
        assert "experiments.list" not in [name for name, _ in phoenix.calls]
        assert len(phoenix.experiments_of(COOKBOOK_RUN)) == 8


# ── refusals before Phoenix is contacted ─────────────────────────────────


def _changed(document: dict[str, Any], change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    change(document)
    return document


class TestRefusedBeforeAnyCall:
    @pytest.mark.parametrize(
        ("name", "document", "says"),
        [
            ("20260719T081214Z-chat", chat_doc(), "its kind is 'chat_eval'"),
            ("20260719T081214Z-ocr", ocr_doc(), "its kind is 'ocr_benchmark'"),
            ("20260719T081214Z-graph", graph_doc(), "its kind is 'graph_eval'"),
        ],
        ids=["chat", "ocr", "graph"],
    )
    def test_a_run_of_another_kind(
        self, tmp_path: Path, phoenix: FakePhoenix, name: str, document: Any, says: str
    ) -> None:
        write_run(tmp_path, name, document)
        with pytest.raises(PhoenixImportError, match=says):
            _import(tmp_path, phoenix, name)
        assert phoenix.calls == []

    @pytest.mark.parametrize("kind", UNHASHABLE_KINDS)
    def test_a_run_whose_kind_is_no_string(
        self, tmp_path: Path, phoenix: FakePhoenix, kind: Any
    ) -> None:
        """Refused like any other kind, naming the value it holds."""
        write_run(tmp_path, MATRIX_RUN, {**measured_run(cookbook=False), "kind": kind})
        with pytest.raises(PhoenixImportError) as refused:
            _import(tmp_path, phoenix, MATRIX_RUN)
        assert f"{MATRIX_RUN} can't be imported: its kind is {kind!r}, " in str(refused.value)
        assert phoenix.calls == []

    def test_a_run_from_before_the_strategy_table(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        document = measured_run(cookbook=False)
        del document["indexes"]
        write_run(tmp_path, MATRIX_RUN, document)
        with pytest.raises(PhoenixImportError, match="before the strategy table"):
            _import(tmp_path, phoenix, MATRIX_RUN)
        assert phoenix.calls == []

    @pytest.mark.parametrize("k_values", NO_CHART_K)
    def test_a_run_with_no_k_to_chart(
        self, tmp_path: Path, phoenix: FakePhoenix, k_values: Any
    ) -> None:
        """Named for its k values: its configs carry the strategy table's labels and groups."""
        write_run(tmp_path, COOKBOOK_RUN, with_k_values(measured_run(), k_values))
        with pytest.raises(PhoenixImportError) as refused:
            _import(tmp_path, phoenix)
        assert str(refused.value) == (
            f"{COOKBOOK_RUN} can't be imported: its k_values hold no k that /evals can chart at"
        )
        assert phoenix.calls == []

    def test_a_charted_run_without_per_question_ranks(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        write_run(tmp_path, MATRIX_RUN, matrix_doc())  # charted, but no per_query
        with pytest.raises(PhoenixImportError, match=r"saved no per-question ranks \(per_query\)"):
            _import(tmp_path, phoenix, MATRIX_RUN)
        assert phoenix.calls == []

    @pytest.mark.parametrize(
        ("change", "says"),
        [
            (lambda d: d["per_query"][3].pop("query"), "question 3 has no query"),
            (lambda d: d["per_query"][0].update(golden=[]), "question 0 has no list of distinct"),
            (
                lambda d: d["per_query"][1].update(golden=["a", "a"]),
                "question 1 has no list of distinct",
            ),
            (lambda d: d["per_query"][2].pop("golden_ranks"), "question 2 has no golden_ranks"),
            (
                lambda d: d["per_query"][4]["golden_ranks"].pop("hybrid_contextual"),
                "question 4 has no ranks for exactly its golden chunks under hybrid_contextual",
            ),
            (
                lambda d: d["per_query"][5]["golden_ranks"]["bm25_contextual"].update(extra=1),
                "question 5 has no ranks for exactly its golden chunks under bm25_contextual",
            ),
            (
                lambda d: d["per_query"][6]["golden_ranks"]["bm25_contextual"].update(
                    dict.fromkeys(d["per_query"][6]["golden"], 0)
                ),
                "question 6 has no ranks for exactly its golden chunks under bm25_contextual",
            ),
            (lambda d: d["per_query"].__setitem__(7, "q"), "question 7 is not an object"),
            (lambda d: d.update(per_query=[]), r"saved no per-question ranks"),
            (lambda d: d.update(k_values=[]), "k_values hold no k that /evals can chart at"),
            (lambda d: d.update(k_values=[5, True]), "k_values are not a list of positive"),
            (lambda d: d.update(k_values=[20, 0]), "k_values are not a list of positive"),
        ],
    )
    def test_a_question_the_run_did_not_save_whole(
        self,
        tmp_path: Path,
        phoenix: FakePhoenix,
        change: Callable[[dict[str, Any]], None],
        says: str,
    ) -> None:
        write_run(tmp_path, COOKBOOK_RUN, _changed(measured_run(), change))
        with pytest.raises(PhoenixImportError, match=says):
            _import(tmp_path, phoenix)
        assert phoenix.calls == []

    def test_a_run_that_was_never_saved(self, tmp_path: Path, phoenix: FakePhoenix) -> None:
        with pytest.raises(PhoenixImportError, match="no eval run named"):
            _import(tmp_path, phoenix, "20260101T000000Z-cookbook")
        assert phoenix.calls == []

    def test_a_name_that_is_not_a_run(self, tmp_path: Path, phoenix: FakePhoenix) -> None:
        with pytest.raises(PhoenixImportError, match="no eval run named"):
            _import(tmp_path, phoenix, "../secrets")
        assert phoenix.calls == []

    @pytest.mark.parametrize("name", sorted(LOOPS))
    def test_a_symlink_loop(self, tmp_path: Path, phoenix: FakePhoenix, name: str) -> None:
        """Refused in one line, not a traceback: a link that never reaches a file is no run."""
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        write_loops(tmp_path)
        with pytest.raises(PhoenixImportError, match=f"no eval run named '{name}'"):
            _import(tmp_path, phoenix, name)
        assert phoenix.calls == []

    def test_a_run_that_cannot_be_read(self, tmp_path: Path, phoenix: FakePhoenix) -> None:
        (tmp_path / f"{COOKBOOK_RUN}.json").write_text('{"kind": "cookbook_retr', encoding="utf-8")
        with pytest.raises(PhoenixImportError, match="can't be read"):
            _import(tmp_path, phoenix)
        assert phoenix.calls == []

    def test_no_charted_run_to_default_to(self, tmp_path: Path, phoenix: FakePhoenix) -> None:
        write_run(tmp_path, "20260719T081214Z-chat", chat_doc())
        with pytest.raises(PhoenixImportError, match="no charted run is saved"):
            _import(tmp_path, phoenix, None)
        assert phoenix.calls == []


# ── Phoenix failing ──────────────────────────────────────────────────────

_REQUEST = httpx.Request("GET", f"{DEFAULT_URL}/v1/datasets")
# One of Phoenix's pages, and the listing under it: Phoenix answers it with
# the app's HTML.
_PAGE = f"{DEFAULT_URL}/datasets"
_HTML = "<!DOCTYPE html><html><head><title>Phoenix</title></head><body></body></html>"


def _not_json() -> json.JSONDecodeError:
    """What the client raises reading an answer that isn't JSON, such as ``_HTML``."""
    return json.JSONDecodeError("Expecting value", _HTML, 0)


def _stopped_partway(error: object) -> str:
    """The message of an import of the cookbook run that stopped partway over ``error``."""
    return (
        f"the import of {COOKBOOK_RUN} into Phoenix at {DEFAULT_URL} stopped partway "
        f"({error}): run it again with --replace"
    )


# Addresses that can't be Phoenix's, each with the reason its refusal gives:
# httpx's own for one it can't parse, else what the address lacks.
_MALFORMED_URLS = {
    "bad-port": ("http://localhost:abc", "Invalid port: 'abc'"),
    "unclosed-bracket": ("http://[fd00::1", "Invalid port: ':1'"),
    "no-scheme": ("localhost:6006", "it doesn't start with http:// or https://"),
    "other-scheme": ("ftp://localhost:6006", "it doesn't start with http:// or https://"),
    "no-host": ("http://", "it names no host"),
}


def _not_an_address(url: str, reason: str) -> str:
    """The message refusing ``url`` as Phoenix's address, for ``reason``."""
    return (
        f"{url} is not a valid address ({reason}): name Phoenix's root address with --url "
        f"(e.g. {DEFAULT_URL})"
    )


# One address for every status: which advice a refused listing gets follows
# its status alone.
_ADDRESS = "http://phoenix:6006"
_KEY_ADVICE = (
    "the compose profile runs it with auth off; a Phoenix with auth on needs PHOENIX_API_KEY"
)
_ROOT_ADVICE = f"name Phoenix's root address with --url (e.g. {DEFAULT_URL})"


class TestPhoenixFailing:
    def test_a_phoenix_that_is_not_answering_says_how_to_start_it(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        """Phoenix alone, not the GPU stack beside it, and back once it answers."""
        phoenix.fail["datasets.list"] = httpx.ConnectError("[Errno 111] Connection refused")
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        with pytest.raises(PhoenixImportError) as refused:
            _import(tmp_path, phoenix)
        message = str(refused.value)
        assert f"isn't answering at {DEFAULT_URL}" in message
        assert "`docker compose --profile phoenix up -d --wait phoenix`" in message
        assert "--url" in message

    @pytest.mark.parametrize(
        ("status", "message"),
        [
            (401, f"Phoenix at {_ADDRESS} refused the request (401 Unauthorized): {_KEY_ADVICE}"),
            (403, f"Phoenix at {_ADDRESS} refused the request (403 Forbidden): {_KEY_ADVICE}"),
            (404, f"{_ADDRESS} doesn't answer as Phoenix's API (404 Not Found): {_ROOT_ADVICE}"),
            (302, f"{_ADDRESS} doesn't answer as Phoenix's API (302 Found): {_ROOT_ADVICE}"),
            (500, f"Phoenix at {_ADDRESS} couldn't list its datasets (500 Internal Server Error)"),
        ],
        ids=["401", "403", "404", "302", "500"],
    )
    @respx.mock
    def test_a_refused_listing_gets_the_advice_its_status_calls_for(
        self, tmp_path: Path, status: int, message: str
    ) -> None:
        """★ Only a 401 or a 403 is about a login.

        The listing is an import's first request, so it is where a wrong
        address shows: a 404 (Varagity's own API answers it so) or a
        redirect, which the client doesn't follow, is not Phoenix's API. Any
        other status, a Phoenix failing, gets no advice that could mislead.
        Through the real client, which raises the same error for all five.
        """
        headers = {"location": "/login"} if 300 <= status < 400 else None
        respx.get(f"{_ADDRESS}/v1/datasets").respond(status, headers=headers)
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        with pytest.raises(PhoenixImportError) as refused:
            import_run(COOKBOOK_RUN, base_url=_ADDRESS, results_dir=tmp_path)
        assert str(refused.value) == message
        assert respx.calls.call_count == 1  # the listing alone: nothing to --replace

    def test_an_address_that_is_not_phoenixs_api_names_the_root_to_use(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        """A page of Phoenix answers the listing with itself: HTML, not JSON."""
        phoenix.fail["datasets.list"] = _not_json()
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        with pytest.raises(PhoenixImportError) as refused:
            _import(tmp_path, phoenix, base_url=_PAGE)
        assert str(refused.value) == (
            f"{_PAGE} doesn't answer as Phoenix's API (it didn't return JSON): "
            f"name Phoenix's root address with --url (e.g. {DEFAULT_URL})"
        )
        assert phoenix.calls == [("datasets.list", "")]  # nothing to --replace

    @pytest.mark.parametrize(
        ("url", "reason"), list(_MALFORMED_URLS.values()), ids=list(_MALFORMED_URLS)
    )
    @respx.mock
    def test_an_address_that_is_not_one_is_refused_before_any_request(
        self, tmp_path: Path, url: str, reason: str
    ) -> None:
        """★ Not a traceback, and not "start Phoenix": the address is what's wrong.

        Through the real client, with no route to answer a request. httpx
        refuses an address it can't parse as it builds the client, with an
        ``InvalidURL`` that is no ``HTTPError``. It builds one for the rest,
        whose first request then fails as a transport error, like a Phoenix
        that is down: there is no protocol to send it with (``localhost:6006``
        reads as the scheme ``localhost``), or no host to look up.
        """
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        with pytest.raises(PhoenixImportError) as refused:
            import_run(COOKBOOK_RUN, base_url=url, results_dir=tmp_path)
        assert str(refused.value) == _not_an_address(url, reason)
        assert not respx.calls

    @pytest.mark.parametrize(
        "error",
        [
            httpx.ReadTimeout("timed out", request=_REQUEST),
            DatasetUploadError("Dataset upload failed: database is locked"),
        ],
        ids=["http", "upload"],
    )
    def test_a_failed_upload_stops_the_import_and_says_to_replace(
        self, tmp_path: Path, phoenix: FakePhoenix, error: Exception
    ) -> None:
        phoenix.fail["datasets.create_dataset"] = error
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        with pytest.raises(
            PhoenixImportError, match="stopped partway.*run it again with --replace"
        ):
            _import(tmp_path, phoenix)
        assert "experiments.run_experiment" not in [name for name, _ in phoenix.calls]

    @pytest.mark.parametrize(
        "error",
        [
            httpx.RemoteProtocolError("server disconnected"),
            # The client's own, for a 500 on its evaluation's fetch of the dataset.
            ValueError("Failed to fetch dataset for experiment: RXhwZXJpbWVudDoz"),
        ],
        ids=["http", "dataset-fetch"],
    )
    def test_a_failure_mid_way_stops_at_that_experiment(
        self, tmp_path: Path, phoenix: FakePhoenix, error: Exception
    ) -> None:
        phoenix.fail_on_experiment = (3, error)
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        with pytest.raises(PhoenixImportError) as stopped:
            _import(tmp_path, phoenix)
        assert str(stopped.value) == _stopped_partway(error)
        assert len(phoenix.experiments_of(COOKBOOK_RUN)) == 2

    @pytest.mark.parametrize(
        ("call", "error"),
        [
            ("experiments.list", _not_json()),
            ("experiments.delete", ValueError("Experiment not found: RXhwZXJpbWVudDox")),
            ("datasets.create_dataset", _not_json()),
            ("experiments.get_experiment", ValueError("Experiment not found: RXhwZXJpbWVudDo5")),
        ],
        ids=["list-old-experiments", "delete-old-experiment", "upload", "read-back"],
    )
    def test_a_value_error_from_the_client_stops_the_import_and_says_to_replace(
        self, tmp_path: Path, phoenix: FakePhoenix, call: str, error: ValueError
    ) -> None:
        """The client's ValueErrors: a 404 it names, or an answer that isn't JSON.

        Imported again with ``replace``, so the old experiments are listed
        and deleted first: a failure there leaves the dataset short of some.
        """
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        _import(tmp_path, phoenix)
        phoenix.fail[call] = error
        with pytest.raises(PhoenixImportError) as stopped:
            _import(tmp_path, phoenix, replace=True)
        assert str(stopped.value) == _stopped_partway(error)

    def test_an_experiment_missing_runs_is_not_a_success(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        """The client returns what it got after a Ctrl-C or a run it couldn't store."""
        phoenix.drop_runs = 1
        document = measured_run()
        write_run(tmp_path, COOKBOOK_RUN, document)
        first = import_order(document)[0]
        with pytest.raises(
            PhoenixImportError,
            match=f"{first} has runs for {_QUESTIONS - 1} of its {_QUESTIONS} questions",
        ):
            _import(tmp_path, phoenix)
        assert len(phoenix.experiments_of(COOKBOOK_RUN)) == 1

    def test_an_experiment_missing_scores_is_not_a_success(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        """Every run is in, but the scoring stopped short (a Ctrl-C while it scored)."""
        phoenix.drop_scores = 5
        document = measured_run()
        write_run(tmp_path, COOKBOOK_RUN, document)
        first = import_order(document)[0]
        scores = _QUESTIONS * 2 * len(K_VALUES)  # recall@k and pass@k per question
        with pytest.raises(
            PhoenixImportError, match=f"{first} has {scores - 5} of its {scores} scores"
        ):
            _import(tmp_path, phoenix)
        assert len(phoenix.experiments_of(COOKBOOK_RUN)) == 1

    def test_a_score_phoenix_refused_is_not_a_success(
        self, tmp_path: Path, phoenix: FakePhoenix
    ) -> None:
        """★ Only Phoenix's own copy shows a score it refused to store.

        The client logs the refusal and returns that score like the rest: no
        error, only a placeholder id. Phoenix's mean for the config would be
        over one question fewer than the file's.
        """
        phoenix.refuse_scores = 1
        document = measured_run()
        write_run(tmp_path, COOKBOOK_RUN, document)
        first = import_order(document)[0]
        scores = _QUESTIONS * 2 * len(K_VALUES)  # recall@k and pass@k per question
        with pytest.raises(
            PhoenixImportError, match=f"{first} has {scores - 1} of its {scores} scores"
        ):
            _import(tmp_path, phoenix)
        (returned,) = phoenix.returned
        evaluations = returned["evaluation_runs"]
        assert len(evaluations) == scores
        assert all(evaluation.error is None for evaluation in evaluations)
        assert sum(evaluation.id.startswith(DRY_RUN) for evaluation in evaluations) == 1
        assert len(phoenix.experiments_of(COOKBOOK_RUN)) == 1

    def test_a_refused_score_ends_the_cli_with_one_line_and_exit_1(
        self, tmp_path: Path, phoenix: FakePhoenix, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Not ``Imported … 8 experiments`` and exit 0, over a copy one score short."""
        phoenix.refuse_scores = 1
        document = measured_run()
        write_run(tmp_path, COOKBOOK_RUN, document)
        importer = functools.partial(import_run, results_dir=tmp_path, client=phoenix)
        monkeypatch.setattr(cli_app, "import_run", importer)
        with console.capture() as capture:
            assert cli_app.run(["eval", "phoenix", COOKBOOK_RUN]) == 1
        (line,) = capture.get().splitlines()
        assert line.startswith(f"Not importing: the import of {COOKBOOK_RUN} into Phoenix")
        scores = _QUESTIONS * 2 * len(K_VALUES)
        assert f"({import_order(document)[0]} has {scores - 1} of its {scores} scores)" in line
        assert line.endswith("run it again with --replace")

    @respx.mock
    def test_a_page_as_the_address_ends_the_cli_with_one_line_and_exit_1(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """★ ``--url`` at a page of Phoenix, through the real client: not a traceback.

        As Phoenix 22.1 does, the page answers the dataset listing with 200
        and itself, and the client fails to read that as JSON.
        """
        respx.get(f"{_PAGE}/v1/datasets").respond(200, html=_HTML)
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        monkeypatch.setattr(
            cli_app, "import_run", functools.partial(import_run, results_dir=tmp_path)
        )
        with console.capture() as capture:
            assert cli_app.run(["eval", "phoenix", COOKBOOK_RUN, "--url", _PAGE]) == 1
        (line,) = capture.get().splitlines()
        assert line == (
            f"Not importing: {_PAGE} doesn't answer as Phoenix's API (it didn't return JSON): "
            f"name Phoenix's root address with --url (e.g. {DEFAULT_URL})"
        )

    @pytest.mark.parametrize(
        ("url", "reason"),
        [_MALFORMED_URLS["bad-port"], _MALFORMED_URLS["unclosed-bracket"]],
        ids=["bad-port", "unclosed-bracket"],
    )
    @respx.mock
    def test_a_malformed_url_ends_the_cli_with_one_line_and_exit_1(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str, reason: str
    ) -> None:
        """★ ``--url`` httpx can't parse, through the real client: not a traceback.

        httpx refuses such an address as it builds the client, with an
        ``InvalidURL`` that is no ``HTTPError``.
        """
        write_run(tmp_path, COOKBOOK_RUN, measured_run())
        monkeypatch.setattr(
            cli_app, "import_run", functools.partial(import_run, results_dir=tmp_path)
        )
        with console.capture() as capture:
            assert cli_app.run(["eval", "phoenix", COOKBOOK_RUN, "--url", url]) == 1
        (line,) = capture.get().splitlines()
        assert line == f"Not importing: {_not_an_address(url, reason)}"


# ── the read-back, through the real client ───────────────────────────────

_EXPERIMENT_ID = "RXhwZXJpbWVudDox"
_EXPERIMENT_URL = f"{DEFAULT_URL}/v1/experiments/{_EXPERIMENT_ID}"
_AT = _NOW.isoformat()
# Two questions' scores, each (question, evaluator, score): a zero is a score too.
_SCORES = [(0, "recall@20", 1.0), (0, "pass@20", 1.0), (1, "recall@20", 0.5), (1, "pass@20", 0.0)]


def _serve_experiment(stored: list[tuple[int, str, float]], *, questions: int = 2) -> None:
    """Answer ``get_experiment``'s three reads with the fields it reads, as Phoenix 22.1 does.

    One stored run per question, and on it the scores in ``stored``.
    """
    respx.get(_EXPERIMENT_URL).respond(
        json={
            "data": {
                "id": _EXPERIMENT_ID,
                "dataset_id": "RGF0YXNldDox",
                "dataset_version_id": "RGF0YXNldFZlcnNpb246MQ==",
                "metadata": {},
                "project_name": None,
            }
        }
    )
    runs = [
        {
            "id": f"run-{question}",
            "experiment_id": _EXPERIMENT_ID,
            "dataset_example_id": f"example-{question}",
            "repetition_number": 1,
            "output": {"golden_ranks": {}},
            "start_time": _AT,
            "end_time": _AT,
            "error": None,
        }
        for question in range(questions)
    ]
    respx.get(f"{_EXPERIMENT_URL}/runs").respond(json={"data": runs, "next_cursor": None})
    annotation = {"annotator_kind": "CODE", "label": None, "explanation": None, "error": None}
    records = [
        {
            "example_id": f"example-{question}",
            "repetition_number": 1,
            "annotations": [
                {**annotation, "name": name, "score": score, "start_time": _AT, "end_time": _AT}
                for scored, name, score in stored
                if scored == question
            ],
        }
        for question in range(questions)
    ]
    respx.get(f"{_EXPERIMENT_URL}/json").respond(json=records)


class TestTheReadBack:
    """``_shortfall`` over the real client's ``get_experiment``.

    Everywhere else the fake's ``get_experiment`` stands in for this read.
    Here Phoenix's answers are canned and the client itself turns them into
    what ``_shortfall`` counts, so the fake can't drift from it unseen.
    """

    @respx.mock
    def test_every_score_phoenix_stored_counts_a_zero_too(self) -> None:
        _serve_experiment(_SCORES)
        assert _shortfall(Client(base_url=DEFAULT_URL), _EXPERIMENT_ID, 2, 2) is None

    @respx.mock
    def test_a_score_phoenix_did_not_store_is_missing(self) -> None:
        _serve_experiment(_SCORES[1:])
        shortfall = _shortfall(Client(base_url=DEFAULT_URL), _EXPERIMENT_ID, 2, 2)
        assert shortfall == "has 3 of its 4 scores"

    @respx.mock
    def test_a_run_phoenix_did_not_store_is_missing(self) -> None:
        _serve_experiment(_SCORES[:2], questions=1)
        shortfall = _shortfall(Client(base_url=DEFAULT_URL), _EXPERIMENT_ID, 2, 2)
        assert shortfall == "has runs for 1 of its 2 questions"


def test_importing_the_importer_imports_no_phoenix() -> None:
    """★ ``arize-phoenix-client`` loads inside ``import_run``, never on import.

    The CLI imports this module on every start, and the API image has no
    eval group. Checked in a fresh interpreter: this one already holds
    ``phoenix``, because the client registers a pytest plugin.
    """
    probe = "import sys, varagity.eval.phoenix; print('phoenix' in sys.modules)"
    repo = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-c", probe], cwd=repo, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
