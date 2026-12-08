"""Arize Phoenix as an optional viewer of saved eval runs (``eval phoenix``).

The ``/evals`` page compares configs, and two runs, in aggregate. Phoenix
adds the view the page leaves out: the per-question drill-down — where each
config ranked each question's golden chunks, and which questions two
configs disagree on. :func:`import_run` turns one saved matrix or cookbook
run into a Phoenix **dataset** named after the run, with one example per
question, plus one **experiment** per config, named by its config key.

**Nothing is re-run.** A matrix or cookbook run saves the rank of each
golden chunk in each config's retrieved list (``per_query[].golden_ranks``).
An experiment's task is a lookup into those ranks, and its evaluators score
each question from them (:func:`question_scores`) by the rules
:func:`~varagity.eval.evaluate.recall_at_k` and
:func:`~varagity.eval.evaluate.pass_at_k` scored the run with. So an
experiment's mean ``recall@20`` is its config's recall@20 in the file — the
number ``/evals`` charts as 1 − failed retrievals. The import builds no
retriever and calls no model: the run file stays the source of truth, and
Phoenix is only a view of it.

**Order** (:func:`import_order`). Phoenix's dataset page charts only the
seven newest experiments, so the configs outside Anthropic's six are created
first and the six last, and that chart always holds the six. The experiments
table and the compare view list every config either way.

**Importing a run again** is refused while Phoenix still has its dataset,
unless ``replace`` is set. Then the dataset's experiments are deleted first,
each with the project that holds its traces. The upload is an upsert by name
that pairs each example with the stored one of the same content, so the
dataset still holds one example per question.

``arize-phoenix-client`` is an ``eval`` dependency-group package, imported
inside :func:`import_run`: importing this module — which the CLI does on
every start — never requires it, and the API image (``--no-dev``) never
carries it.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from varagity.eval.evaluate import RESULTS_DIR
from varagity.eval.runs import (
    CHART_KINDS,
    RunUnreadableError,
    chart_k_values,
    is_chartable,
    load_run,
    newest_chartable,
    run_path,
    summarize_run,
)

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://localhost:6006"
"""Where the compose profile serves Phoenix (``PHOENIX_PORT`` moves it).

``docker compose --profile phoenix up -d --wait phoenix`` starts it and
nothing else, and returns once it answers.
"""

# One question's saved ranks under one config: each golden chunk id → its
# 1-based rank in the retrieved list, or None when it was not retrieved.
Ranks = Mapping[str, int | None]

# The upload waits for Phoenix to store every example before it answers: about
# a second for a cookbook run's 248, so the client's 5 s default leaves little
# room for a slow disk or a busy host.
_UPLOAD_TIMEOUT_S = 60


@dataclass(frozen=True)
class PhoenixImport:
    """What one import created in Phoenix.

    Attributes:
        run: The run's name, which is also the dataset's
            (``20261203T224004Z-cookbook``).
        examples: How many examples the dataset holds: one per question.
        experiments: The config keys, one experiment each, in the order they
            were created (:func:`import_order`).
        url: The dataset's experiments page in Phoenix.
    """

    run: str
    examples: int
    experiments: tuple[str, ...]
    url: str


class PhoenixImportError(RuntimeError):
    """An import refused or cut short; the message says why, in one line.

    Refusals about the run itself come before Phoenix is contacted, so they
    leave nothing behind in it.
    """


@dataclass(frozen=True)
class _Experiment:
    """One config, as its experiment is created.

    Attributes:
        key: The config key — the experiment's name.
        description: ``"{label} on the {index label}"``.
        metadata: ``{run, label, index, six}``.
        ranks: Each question's saved ranks under this config, in
            ``per_query`` order.
    """

    key: str
    description: str
    metadata: dict[str, Any]
    ranks: tuple[Ranks, ...]


@dataclass(frozen=True)
class _Upload:
    """A run checked and laid out for Phoenix, before anything is sent.

    Attributes:
        name: The run's name, and the dataset's.
        description: The dataset's description.
        inputs: Each example's input: ``{query}``.
        outputs: Each example's reference output: ``{golden}``.
        metadata: Each example's metadata: ``{i}`` (its position in
            ``per_query``, which the tasks look ranks up by), plus a
            cookbook run's ``golden_labels``.
        k_values: The run's own k values, scored at by every experiment.
        experiments: The configs, in the order they are created.
    """

    name: str
    description: str
    inputs: list[dict[str, Any]]
    outputs: list[dict[str, Any]]
    metadata: list[dict[str, Any]]
    k_values: tuple[int, ...]
    experiments: tuple[_Experiment, ...]


def import_order(document: Mapping[str, Any]) -> list[str]:
    """Order a run's configs for creation: the six last.

    Phoenix's dataset page charts only its seven newest experiments. A
    cookbook run has eight configs and a matrix run ten, so in file order
    that chart would drop Anthropic's first bar — or the whole non-contextual
    group of a matrix run. Created after the rest, the six always make it.

    Args:
        document: A charted run (:func:`~varagity.eval.runs.is_chartable`).

    Returns:
        The config keys outside Anthropic's six (``six`` is not ``True``),
        then those in it, each in file order; empty when the document has
        no configs.
    """
    configs = document.get("configs")
    if not isinstance(configs, Mapping):
        return []
    six = [key for key, config in configs.items() if _in_the_six(config)]
    return [key for key in configs if key not in six] + six


def question_scores(ranks: Ranks, k_values: Sequence[int]) -> dict[str, float]:
    """Score one question at each k from the ranks its golden chunks got.

    The rules :func:`~varagity.eval.evaluate.recall_at_k` and
    :func:`~varagity.eval.evaluate.pass_at_k` apply to the retrieved list,
    read off the ranks it left behind: a golden chunk is in the top k when
    its rank is at most k, and a ``None`` rank was never retrieved. Exact
    for every k up to the depth the run retrieved at (20), which is why a
    config's mean over the questions is its score in the file.

    Args:
        ranks: One question's saved ranks under one config: each golden
            chunk id → its 1-based rank, or ``None``.
        k_values: The depths to score at.

    Returns:
        ``recall@k`` for each k — the share of golden chunks in the top k —
        then ``pass@k`` for each k: ``1.0`` when all of them are, else
        ``0.0``.

    Raises:
        ValueError: If ``ranks`` is empty or a k is not positive.
    """
    if not ranks:
        raise ValueError("question_scores needs the rank of at least one golden chunk")
    recall: dict[int, float] = {}
    for k in k_values:
        if k <= 0:
            raise ValueError(f"k must be positive; got {k}")
        found = sum(1 for rank in ranks.values() if rank is not None and rank <= k)
        recall[k] = found / len(ranks)
    return {
        **{f"recall@{k}": score for k, score in recall.items()},
        **{f"pass@{k}": 1.0 if score == 1.0 else 0.0 for k, score in recall.items()},
    }


def import_run(
    name: str | None = None,
    *,
    base_url: str = DEFAULT_URL,
    replace: bool = False,
    results_dir: Path = RESULTS_DIR,
    client: Any | None = None,
) -> PhoenixImport:
    """Upload a saved run to Phoenix: one dataset, one experiment per config.

    The run is read and checked whole before Phoenix is contacted. Then, in
    order: an existing dataset of the run's name is refused (or, with
    ``replace``, its experiments are deleted); the questions are uploaded
    as the dataset; and each config's experiment is created and scored
    (:func:`import_order`), its task a lookup into the run's saved ranks,
    then read back to check that Phoenix stored every run and score.

    Args:
        name: The run to import (``20261203T224004Z-cookbook``); ``None``
            imports the newest run ``/evals`` charts.
        base_url: Phoenix's address: ``http://`` or ``https://``, with a
            host.
        replace: Import a run whose dataset Phoenix already has, deleting
            that dataset's experiments first.
        results_dir: The folder the evals save their runs in.
        client: A Phoenix client to use instead of connecting to
            ``base_url`` — the test seam: anything with the client's
            ``datasets`` and ``experiments`` resources.

    Returns:
        What the import created.

    Raises:
        PhoenixImportError: If no such run is saved, or it can't be read, or
            it is not a charted matrix or cookbook run with every question's
            ranks, or ``base_url`` is not a valid address (all before
            Phoenix is contacted); if Phoenix already has its dataset and
            ``replace`` is not set; or if Phoenix can't be reached,
            ``base_url`` doesn't answer as its API, or Phoenix refuses or
            fails the request or stops partway through.
        ModuleNotFoundError: If ``arize-phoenix-client`` (the ``eval``
            dependency group) is not installed.
    """
    upload = _prepare(*_pick(name, results_dir))
    # The upload wraps an HTTP failure in its own error, not httpx's.
    from phoenix.client.resources.datasets import DatasetUploadError

    if client is None:
        from phoenix.client import Client

        problem = _address_problem(base_url)
        if problem is not None:
            raise PhoenixImportError(
                f"{base_url} is not a valid address ({problem}): name Phoenix's root address "
                f"with --url (e.g. {DEFAULT_URL})"
            )
        client = Client(base_url=base_url)

    existing = _existing_datasets(client, upload.name, base_url)
    if existing and not replace:
        raise PhoenixImportError(
            f"Phoenix already has a dataset named {upload.name}: pass --replace to delete "
            "its experiments and import the run again"
        )

    def partway(reason: object) -> PhoenixImportError:
        return PhoenixImportError(
            f"the import of {upload.name} into Phoenix at {base_url} stopped partway "
            f"({reason}): run it again with --replace"
        )

    try:
        for dataset_id in existing:
            _delete_experiments(client, dataset_id)
        logger.info("uploading %d questions as dataset %s", len(upload.inputs), upload.name)
        dataset = client.datasets.create_dataset(
            name=upload.name,
            inputs=upload.inputs,
            outputs=upload.outputs,
            metadata=upload.metadata,
            dataset_description=upload.description,
            timeout=_UPLOAD_TIMEOUT_S,
        )
        evaluators = _evaluators(upload.k_values)
        for position, experiment in enumerate(upload.experiments, start=1):
            logger.info(
                "experiment %d of %d: %s (%s)",
                position,
                len(upload.experiments),
                experiment.key,
                experiment.description,
            )
            ran = client.experiments.run_experiment(
                dataset=dataset,
                task=_lookup(experiment.ranks),
                evaluators=evaluators,
                experiment_name=experiment.key,
                experiment_description=experiment.description,
                experiment_metadata=experiment.metadata,
                print_summary=False,
            )
            shortfall = _shortfall(
                client, ran["experiment_id"], len(dataset.examples), len(evaluators)
            )
            if shortfall is not None:
                raise partway(f"{experiment.key} {shortfall}")
        url = client.experiments.get_dataset_experiments_url(dataset.id)
    except (httpx.HTTPError, DatasetUploadError, ValueError) as error:
        # ValueError is how the client reports an answer it can't use: a 404
        # it names ("Experiment not found"), a dataset its evaluation couldn't
        # fetch, a body that isn't JSON. None of this block's own code raises
        # one; the task and evaluators run in run_experiment's executor, which
        # records their errors as failed runs and scores for _shortfall to find.
        raise partway(error) from error
    return PhoenixImport(
        run=upload.name,
        examples=len(dataset.examples),
        experiments=tuple(experiment.key for experiment in upload.experiments),
        url=str(url),
    )


def _pick(name: str | None, results_dir: Path) -> tuple[str, dict[str, Any], int]:
    """Find and read the run to import.

    Args:
        name: The requested run, or ``None`` for the newest charted one.
        results_dir: The folder the evals save their runs in.

    Returns:
        The run's name, its document, and its file's size.

    Raises:
        PhoenixImportError: If no such run is saved (no charted run at all,
            for ``None``), or its file can't be read as a JSON object.
    """
    if name is None:
        newest = newest_chartable(results_dir)
        if newest is None:
            raise PhoenixImportError(
                f"no charted run is saved in {results_dir}: "
                "`uv run --group eval main.py eval cookbook` saves one"
            )
        name = newest.name
    path = run_path(results_dir, name)
    if path is None:
        raise PhoenixImportError(f"no eval run named {name!r} is saved in {results_dir}")
    try:
        return name, load_run(path), path.stat().st_size
    except (RunUnreadableError, OSError) as error:
        raise PhoenixImportError(f"{name} can't be read: {error}") from error


def _prepare(name: str, document: Mapping[str, Any], size_bytes: int) -> _Upload:
    """Check a run whole and lay it out as a dataset and its experiments.

    Args:
        name: The run's name.
        document: The run's document.
        size_bytes: The run file's size (for its summary).

    Returns:
        Everything the import sends.

    Raises:
        PhoenixImportError: If the run is not a charted matrix or cookbook
            run (the reason names its kind, its k values holding no k to
            chart at, or its configs lacking labels and index groups), if a
            k is not a positive integer, or if any question lacks its query,
            its golden chunks, or the ranks of exactly those chunks under
            every config.
    """

    def refuse(reason: str) -> PhoenixImportError:
        return PhoenixImportError(f"{name} can't be imported: {reason}")

    kind = document.get("kind")
    # A string first: a list or object kind can't be hashed to look it up.
    if not isinstance(kind, str) or kind not in CHART_KINDS:
        raise refuse(
            f"its kind is {kind!r}, and only matrix and cookbook runs save each "
            "config's per-question ranks"
        )
    if not chart_k_values(document):
        raise refuse("its k_values hold no k that /evals can chart at")
    # Given a k to chart at, all is_chartable can still find missing is the
    # strategy table's labels and index groups.
    if not is_chartable(document):
        raise refuse(
            "it was saved before the strategy table, so its configs carry no label "
            "or index group to name experiments by"
        )
    k_values = document.get("k_values")
    if not isinstance(k_values, list) or not k_values or not all(map(_is_rank, k_values)):
        raise refuse("its k_values are not a list of positive integers")
    per_query = document.get("per_query")
    if not isinstance(per_query, list) or not per_query:
        raise refuse("it saved no per-question ranks (per_query)")
    configs: Mapping[str, Mapping[str, Any]] = document["configs"]
    for position, entry in enumerate(per_query):
        problem = _question_problem(entry, configs)
        if problem is not None:
            raise refuse(f"question {position} {problem}")

    index_labels = {index["key"]: index["label"] for index in document["indexes"]}
    experiments = []
    for key in import_order(document):
        config = configs[key]
        index = config["index"]
        experiments.append(
            _Experiment(
                key=key,
                description=f"{config['label']} on the {index_labels.get(index, index)}",
                metadata={
                    "run": name,
                    "label": config["label"],
                    "index": index,
                    "six": _in_the_six(config),
                },
                ranks=tuple(entry["golden_ranks"][key] for entry in per_query),
            )
        )
    summary = summarize_run(name, document, size_bytes=size_bytes)
    over = f" over {summary.corpus}" if summary.corpus is not None else ""
    return _Upload(
        name=name,
        description=(
            f"{summary.kind} run {name}: {len(per_query)} questions{over}. Each experiment "
            "is one config's saved ranks, looked up — nothing was re-run."
        ),
        inputs=[{"query": entry["query"]} for entry in per_query],
        outputs=[{"golden": list(entry["golden"])} for entry in per_query],
        metadata=[_example_metadata(position, entry) for position, entry in enumerate(per_query)],
        k_values=tuple(k_values),
        experiments=tuple(experiments),
    )


def _question_problem(entry: Any, configs: Mapping[str, Any]) -> str | None:
    """Say what keeps one ``per_query`` entry from importing, if anything.

    Args:
        entry: One entry of the run's ``per_query``.
        configs: The run's configs.

    Returns:
        The problem, worded to follow ``"question {i} "``; ``None`` when the
        entry has a query, distinct golden chunk ids, and under every config
        a rank (or ``None``) for exactly those chunks.
    """
    if not isinstance(entry, Mapping):
        return "is not an object"
    if not isinstance(entry.get("query"), str):
        return "has no query"
    golden = entry.get("golden")
    if (
        not isinstance(golden, list)
        or not golden
        or not all(isinstance(chunk, str) for chunk in golden)
        or len(set(golden)) != len(golden)
    ):
        return "has no list of distinct golden chunk ids"
    ranks = entry.get("golden_ranks")
    if not isinstance(ranks, Mapping):
        return "has no golden_ranks"
    for key in configs:
        config_ranks = ranks.get(key)
        if (
            not isinstance(config_ranks, Mapping)
            or set(config_ranks) != set(golden)
            or not all(rank is None or _is_rank(rank) for rank in config_ranks.values())
        ):
            return f"has no ranks for exactly its golden chunks under {key}"
    return None


def _example_metadata(position: int, entry: Mapping[str, Any]) -> dict[str, Any]:
    """One example's metadata: where its question sits, and a cookbook's labels.

    Args:
        position: The question's position in ``per_query``.
        entry: The question's ``per_query`` entry.

    Returns:
        ``{"i": position}``, plus ``golden_labels`` (the dataset's own names
        for the golden chunks) when the run saved them.
    """
    metadata: dict[str, Any] = {"i": position}
    labels = entry.get("golden_labels")
    if isinstance(labels, list):
        metadata["golden_labels"] = list(labels)
    return metadata


def _address_problem(base_url: str) -> str | None:
    """Say why ``base_url`` can't be Phoenix's address, if it can't.

    Checked before the client is built. An address httpx can't parse fails
    as the client is built, with an ``InvalidURL`` that is no ``HTTPError``.
    httpx builds a client for any other, but one with another scheme or
    none (``localhost:6006`` reads as the scheme ``localhost``), or with no
    host, then fails its first request as a transport error, which would
    read as a Phoenix that is down.

    Args:
        base_url: The address to check.

    Returns:
        The problem, worded to sit in parentheses after the address: httpx's
        own reason for one it can't parse, else what the address lacks.
        ``None`` for an ``http://`` or ``https://`` address with a host.
    """
    try:
        url = httpx.URL(base_url)
    except httpx.InvalidURL as error:
        return str(error)
    if url.scheme not in ("http", "https"):
        return "it doesn't start with http:// or https://"
    if not url.host:
        return "it names no host"
    return None


def _existing_datasets(client: Any, name: str, base_url: str) -> list[str]:
    """Ask Phoenix for the ids of its datasets named ``name``.

    The first call an import makes, so it is also where an unreachable
    Phoenix, one that wants a login (a 401 or a 403), or an address that is
    not its API is told apart from a later failure. Such an address answers
    the listing with a 404 or a redirect (which the client doesn't follow),
    or, at one of Phoenix's pages, with its app's HTML.

    Args:
        client: The Phoenix client.
        name: The run's name.
        base_url: Phoenix's address, for the messages.

    Returns:
        The matching datasets' ids (Phoenix keeps names unique: at most one).

    Raises:
        PhoenixImportError: If Phoenix can't be reached, or refuses or fails
            the request, or ``base_url`` doesn't answer as its API.
    """
    try:
        datasets = client.datasets.list()
    except httpx.TransportError as error:
        raise PhoenixImportError(
            f"Phoenix isn't answering at {base_url} ({error}): start it with "
            "`docker compose --profile phoenix up -d --wait phoenix`, or name its address "
            "with --url"
        ) from error
    except httpx.HTTPStatusError as error:
        code = error.response.status_code
        status = f"{code} {error.response.reason_phrase}"
        if code in (401, 403):
            message = (
                f"Phoenix at {base_url} refused the request ({status}): the compose profile "
                "runs it with auth off; a Phoenix with auth on needs PHOENIX_API_KEY"
            )
        elif code == 404 or 300 <= code < 400:
            message = (
                f"{base_url} doesn't answer as Phoenix's API ({status}): name Phoenix's root "
                f"address with --url (e.g. {DEFAULT_URL})"
            )
        else:
            # A Phoenix failing (a 5xx, say): no advice that could mislead.
            message = f"Phoenix at {base_url} couldn't list its datasets ({status})"
        raise PhoenixImportError(message) from error
    except ValueError as error:
        # The listing's only ValueError: an answer that doesn't decode as JSON.
        raise PhoenixImportError(
            f"{base_url} doesn't answer as Phoenix's API (it didn't return JSON): "
            f"name Phoenix's root address with --url (e.g. {DEFAULT_URL})"
        ) from error
    return [str(dataset["id"]) for dataset in datasets if dataset.get("name") == name]


def _delete_experiments(client: Any, dataset_id: str) -> None:
    """Delete a dataset's experiments, each with the project holding its traces.

    Args:
        client: The Phoenix client.
        dataset_id: The dataset's id.
    """
    experiments = client.experiments.list(dataset_id=dataset_id)
    for experiment in experiments:
        client.experiments.delete(experiment_id=experiment["id"], delete_project=True)
    logger.info("deleted %d experiment(s) from the existing dataset", len(experiments))


def _shortfall(client: Any, experiment_id: str, examples: int, scores: int) -> str | None:
    """Say what one experiment is missing in Phoenix, if anything.

    ``run_experiment`` carries on past a run or a score it could not store,
    and past a Ctrl-C (its executor catches the signal and returns what it
    has), so the experiment is checked: a short experiment's means would
    not be the file's numbers. It is checked as Phoenix holds it, read back
    with ``get_experiment`` (whose scores are rebuilt from what Phoenix
    stored), because what ``run_experiment`` returns can't show every lost
    score: one Phoenix refused (an HTTP error on its
    ``POST v1/experiment_evaluations``) is logged and returned like a
    stored one, with no error and a placeholder ``DRY_RUN_…`` id.

    Args:
        client: The Phoenix client.
        experiment_id: The experiment's id, as ``run_experiment`` returned it.
        examples: How many examples the dataset holds.
        scores: How many evaluators scored each run.

    Returns:
        What is missing, worded to follow the config key; ``None`` when
        Phoenix holds every question's run and every score.
    """
    stored = client.experiments.get_experiment(experiment_id=experiment_id)
    runs = sum(1 for run in stored["task_runs"] if not run.get("error"))
    if runs < examples:
        return f"has runs for {runs} of its {examples} questions"
    scored = sum(1 for evaluation in stored["evaluation_runs"] if evaluation.error is None)
    if scored < examples * scores:
        return f"has {scored} of its {examples * scores} scores"
    return None


def _lookup(ranks: Sequence[Ranks]) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """Build an experiment's task: a lookup into one config's saved ranks.

    Args:
        ranks: Each question's saved ranks under the config, in ``per_query``
            order.

    Returns:
        The task. Phoenix binds its ``metadata`` parameter to the example's
        metadata, whose ``i`` names the question.
    """

    def lookup_ranks(metadata: Mapping[str, Any]) -> dict[str, Any]:
        """Return the question's saved ranks, as the run file holds them."""
        return {"golden_ranks": dict(ranks[metadata["i"]])}

    return lookup_ranks


def _evaluators(k_values: Sequence[int]) -> dict[str, Callable[[Mapping[str, Any]], float]]:
    """Build an experiment's evaluators: recall@k, then pass@k, at each k.

    Args:
        k_values: The run's own k values.

    Returns:
        One evaluator per score, keyed by the name Phoenix shows it under
        (``recall@20``).
    """
    names = [f"{metric}@{k}" for metric in ("recall", "pass") for k in k_values]
    return {name: _evaluator(name, k_values) for name in names}


def _evaluator(name: str, k_values: Sequence[int]) -> Callable[[Mapping[str, Any]], float]:
    """Build the evaluator for one score.

    Args:
        name: The score (``recall@20``), a key of :func:`question_scores`.
        k_values: The run's own k values.

    Returns:
        The evaluator. Phoenix binds its ``output`` parameter to the task's
        output.
    """

    def evaluate(output: Mapping[str, Any]) -> float:
        """Score the question from the ranks the task looked up."""
        return question_scores(output["golden_ranks"], k_values)[name]

    return evaluate


def _in_the_six(config: Any) -> bool:
    """Whether a config is one of Anthropic's six Contextual Retrieval strategies.

    Args:
        config: One of a run's configs.

    Returns:
        ``True`` when its ``six`` flag is ``True``.
    """
    return isinstance(config, Mapping) and config.get("six") is True


def _is_rank(value: Any) -> bool:
    """Whether a value is a positive integer (a rank, or a k), booleans excluded.

    Args:
        value: A field read from a run document.

    Returns:
        ``True`` for a positive ``int`` that is not a ``bool``.
    """
    return isinstance(value, int) and not isinstance(value, bool) and value > 0
