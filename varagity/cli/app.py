"""CLI argument parsing, subcommand dispatch, and the terminal Q&A loop.

Subcommands: ``ingest``, ``chat`` (the default when no subcommand is
given), and ``eval`` / ``eval cookbook`` / ``eval ocr`` / ``eval chat`` /
``eval graph`` / ``eval phoenix``.
``chat`` follows the spec §13
startup sequence: ingest the
corpus first, then loop — prompt → retrieve → show matches → grounded
answer — until ``:quit`` (or end-of-input, e.g. in a non-interactive
container).

Every subcommand but ``eval phoenix`` runs through the Prefect flows
(``varagity.pipeline``), invoked directly in-process — no worker or
deployment (spec §21 #8) — so every ingest stage and every question is a
tracked run at the Prefect UI (``:4200``). ``eval phoenix`` measures
nothing: it uploads a saved run to the optional Phoenix viewer
(:mod:`varagity.eval.phoenix`), so it is no flow.

An ingest refused by the corpus lock — a backup restore holds the corpus
(ADR-019) — is not a crash: ``ingest`` and ``chat`` say so in one line and
exit 1. They ask the lock *before* the tracked flow starts, so no failed
flow run's traceback lands above that line. Every ``eval`` target that
saves a run (all but ``eval phoenix``) does the same with its results
folder: it proves the folder can be written before its flow starts, since
the run is saved only once everything has been measured.
"""

import argparse
import logging
from typing import Any

import psycopg
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from varagity.chat.base import Turn
from varagity.config import get_settings
from varagity.debug.show import console, trace_badges
from varagity.eval.datasets import CONVERSATION_KINDS
from varagity.eval.evaluate import RESULTS_DIR, ResultsUnwritable, ensure_results_writable
from varagity.eval.phoenix import DEFAULT_URL, PhoenixImportError, import_run
from varagity.ingest.loader import IngestSummary
from varagity.logging_setup import setup_logging
from varagity.models.registry import get_model
from varagity.pipeline import (
    chat_eval_flow,
    cookbook_eval_flow,
    eval_flow,
    graph_eval_flow,
    ingest_flow,
    ocr_benchmark_flow,
    query_flow,
)
from varagity.retrieval import get_retriever
from varagity.stores.records import RetrievedChunk
from varagity.stores.vector_store import ContextualVectorDB, CorpusLocked

logger = logging.getLogger(__name__)

# Typing this at the chat prompt exits the loop (spec §13).
QUIT_COMMAND = ":quit"

# Matches-table snippets are truncated to this many characters.
_SNIPPET_CHARS = 80


def _add_verbose_option(parser: argparse.ArgumentParser, default: object) -> None:
    """Attach the shared ``--verbose/-v`` option to a parser.

    Args:
        parser: The parser (top-level or subcommand) to extend.
        default: ``None`` on the top-level parser; ``argparse.SUPPRESS`` on
            subparsers so ``varagity -v 2 ingest`` isn't overwritten by the
            subparser's default when the flag follows the subcommand instead.
    """
    parser.add_argument(
        "-v",
        "--verbose",
        type=int,
        choices=(0, 1, 2),
        default=default,
        help="console verbosity: 0=off, 1=low, 2=high (default: DEFAULT_VERBOSE from settings)",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser.

    Returns:
        A parser accepting ``--verbose/-v`` (before or after the subcommand)
        and the registered subcommands; with no subcommand the app runs
        ``chat``.
    """
    parser = argparse.ArgumentParser(
        prog="varagity",
        description="Varagity — terminal RAG with Contextual Retrieval. "
        "Runs `chat` when no command is given.",
    )
    _add_verbose_option(parser, default=None)
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    ingest = subparsers.add_parser(
        "ingest",
        help="scan DOCS_PATH and ingest the corpus into both stores (pgvector + BM25)",
        description="Parse, chunk, contextualize, embed, and store every supported document "
        "under DOCS_PATH.",
    )
    _add_verbose_option(ingest, default=argparse.SUPPRESS)
    ingest.add_argument(
        "--reingest",
        action="store_true",
        help="delete and re-process every discovered document. Needed after pipeline-setting "
        "changes (CONTEXTUALIZE, chunk params): those don't change content hashes, so "
        "unchanged files are otherwise skipped",
    )
    chat = subparsers.add_parser(
        "chat",
        help="ingest the corpus, then answer questions from the terminal (the default)",
        description="Ingest DOCS_PATH, then loop: retrieve the top-k chunks per question "
        f"and generate a grounded, cited answer. Type {QUIT_COMMAND} to exit.",
    )
    _add_verbose_option(chat, default=argparse.SUPPRESS)
    evaluate = subparsers.add_parser(
        "eval",
        help="measure retrieval quality (recall@k/pass@k, retrieval matrix) on ephemeral stores",
        description="Run the spec §16 evaluation harness against ephemeral testcontainers "
        "stores (Docker required) and the live GPU services. Without a target, runs the "
        "retrieval matrix and the chunker sweep; `eval cookbook` measures retrieval on "
        "Anthropic's Contextual Retrieval cookbook dataset; `eval ocr` benchmarks the OCR "
        "engines; `eval chat` compares the chat engines on multi-turn conversations; "
        "`eval graph` runs the GraphRAG bake-off (no stores — engines self-store); "
        "`eval phoenix` measures nothing: it uploads a saved matrix or cookbook run to the "
        "optional Phoenix viewer.",
    )
    _add_verbose_option(evaluate, default=argparse.SUPPRESS)
    eval_targets = evaluate.add_subparsers(dest="eval_command", metavar="TARGET")
    eval_cookbook = eval_targets.add_parser(
        "cookbook",
        help="measure retrieval on Anthropic's Contextual Retrieval cookbook dataset",
        description="Ingest the vendored cookbook dataset (data/eval/cookbook), which arrives "
        "already chunked, into ephemeral stores and score retrieval against its answer key: "
        "recall@k / pass@k for the strategy table's rows that call no LLM per question, on "
        "the non-contextual index (the chunks as they are) and the contextual one (each "
        "chunk with its LLM-written blurb). The blurbs are generated once and kept in "
        "data/eval/cookbook/blurbs, one file per LLM and prompt: the first run with a model "
        "generates them all (hours), an interrupted run resumes, and a later run calls no "
        "LLM. Needs Docker, the embeddings service and the reranker, and the LLM while "
        "blurbs are missing.",
    )
    _add_verbose_option(eval_cookbook, default=argparse.SUPPRESS)
    eval_ocr = eval_targets.add_parser(
        "ocr",
        help="benchmark the OCR engines (CER/WER, pages/sec, retrieval recall)",
        description="Parse the scanned fixture PDFs with every OCR engine, score them "
        "against ground truth, and measure the retrieval impact per engine.",
    )
    _add_verbose_option(eval_ocr, default=argparse.SUPPRESS)
    eval_chat = eval_targets.add_parser(
        "chat",
        help="compare the chat engines on multi-turn conversations (per-turn retrieval)",
        description="Play every conversation fixture under each registered chat engine and "
        "score per-turn retrieval against fact-anchored golden refs — the harness that "
        "decides the shipped CHAT_ENGINE default (spec_v3 §4.9).",
    )
    _add_verbose_option(eval_chat, default=argparse.SUPPRESS)
    eval_graph = eval_targets.add_parser(
        "graph",
        help="score the GraphRAG engine over the synthetic message corpus (ADR-017)",
        description="Build the synthetic iMessage fixture corpus, index it with every "
        "registered graph engine, and score their answers by fact and provenance recall "
        "(spec_graphrag §12). Needs the live GPU services — but no Docker stores: graph "
        "engines self-store.",
    )
    _add_verbose_option(eval_graph, default=argparse.SUPPRESS)
    eval_graph.add_argument(
        "--profile",
        choices=("smoke", "full"),
        default="smoke",
        help="corpus size: smoke (~226 scripted messages, minutes per engine) or "
        "full (>10,000 messages across a decade — hours per engine)",
    )
    eval_graph.add_argument(
        "--engine",
        action="append",
        metavar="NAME",
        help="run only this engine (repeatable); defaults to every registered engine. "
        "One engine per session is how the full profile is scheduled",
    )
    eval_graph.add_argument(
        "--mode",
        metavar="NAME",
        help="engine query mode for every question, overriding each adapter's primary "
        "mode (e.g. lightrag's `global` on aggregation questions)",
    )
    eval_graph.add_argument(
        "--skip-build",
        action="store_true",
        help="reuse the existing corpus and each engine's already-built working directory "
        "(and skip the incremental check): re-scores in seconds without re-paying an index",
    )
    eval_graph.add_argument(
        "--message-target",
        type=int,
        metavar="N",
        help="cap the corpus at N messages instead of the profile's size — how an engine "
        "too slow for the uncapped corpus still gets a full-profile seat. The scripted "
        "messages are always present (filler tops up to N), and a capped run uses its own "
        "corpus and working directories (`full-mt1000`), never the uncapped run's",
    )
    eval_phoenix = eval_targets.add_parser(
        "phoenix",
        help="upload a saved matrix or cookbook run to the optional Phoenix viewer",
        description="Turn a run saved in data/eval/results into a Phoenix dataset named "
        "after it (one example per question) and one experiment per config, for the "
        "per-question drill-down /evals leaves out. Nothing is re-run: each experiment "
        "looks up the ranks the run saved, so no stores, GPUs or Docker containers are "
        "needed — only Phoenix (`docker compose --profile phoenix up -d --wait phoenix`).",
    )
    _add_verbose_option(eval_phoenix, default=argparse.SUPPRESS)
    eval_phoenix.add_argument(
        "run",
        nargs="?",
        metavar="RUN",
        help="the run to import: its file name without .json (default: the newest run "
        "/evals charts)",
    )
    eval_phoenix.add_argument(
        "--url",
        default=DEFAULT_URL,
        help="Phoenix's address (default: %(default)s)",
    )
    eval_phoenix.add_argument(
        "--replace",
        action="store_true",
        help="import a run Phoenix already has: delete its dataset's experiments, then "
        "import it again",
    )
    return parser


def run(argv: list[str] | None = None) -> int:
    """Run the varagity command-line interface.

    Args:
        argv: Argument vector; defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code (``ingest`` returns 1 if any file failed).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.LOG_LEVEL)
    verbose = settings.DEFAULT_VERBOSE if args.verbose is None else args.verbose

    if args.command == "ingest":
        return _run_ingest(verbose, reingest=args.reingest)
    if args.command == "eval":
        if getattr(args, "eval_command", None) == "cookbook":
            return _run_eval_cookbook(verbose)
        if getattr(args, "eval_command", None) == "ocr":
            return _run_eval_ocr(verbose)
        if getattr(args, "eval_command", None) == "chat":
            return _run_eval_chat(verbose)
        if getattr(args, "eval_command", None) == "graph":
            return _run_eval_graph(
                verbose,
                profile=args.profile,
                engines=args.engine,
                mode=args.mode,
                skip_build=args.skip_build,
                message_target=args.message_target,
            )
        if getattr(args, "eval_command", None) == "phoenix":
            return _run_eval_phoenix(args.run, url=args.url, replace=args.replace)
        return _run_eval(verbose)
    # chat is the default subcommand (spec §13).
    return _run_chat(verbose)


def _run_ingest(verbose: int, *, reingest: bool = False) -> int:
    """Execute the ``ingest`` subcommand.

    Args:
        verbose: Effective console verbosity.
        reingest: Delete and re-process every discovered document (the
            ``--reingest`` flag).

    Returns:
        ``0`` on success, ``1`` if any file failed to ingest — or if a
        backup restore holds the corpus, so nothing was ingested.
    """
    refusal = _restore_refusal()
    if refusal is not None:
        _show_corpus_locked(refusal)
        return 1
    try:
        summary = ingest_flow(reingest=reingest, verbose=verbose)
    except CorpusLocked as error:  # a restore that began since the probe
        _show_corpus_locked(error)
        return 1
    _show_ingest_summary(summary)
    return 1 if summary.failed else 0


def _restore_refusal() -> CorpusLocked | None:
    """Ask the corpus lock, before the ingest flow starts, whether a restore holds it.

    The flow takes the lock for real and would be refused all the same —
    but inside a tracked run, so Prefect would log a failed flow run, with
    its traceback, above the one-line answer. Asking first (shared, given
    straight back) keeps a refused ingest to that one line; a restore that
    starts in the moment between is still refused by the flow.

    Returns:
        The refusal when a restore holds the corpus; ``None`` when it is
        free — or when Postgres can't be reached, which the flow then
        reports as it always has.
    """
    try:
        with ContextualVectorDB() as store, store.corpus_lock(exclusive=False):
            return None
    except CorpusLocked as error:
        return error
    except psycopg.Error:
        return None


def _show_corpus_locked(error: CorpusLocked) -> None:
    """Say, in one line, that the corpus lock refused the ingest.

    Args:
        error: The refusal (its message names the restore holding the
            corpus).
    """
    # soft_wrap: one logical line, never hard-wrapped by rich at the
    # console width (the terminal wraps it, if it must).
    console.print(f"[bold red]Not ingesting:[/] {error}", highlight=False, soft_wrap=True)


def _run_chat(verbose: int) -> int:
    """Execute the ``chat`` subcommand: ingest on start, then the Q&A loop.

    A failed file during startup ingestion is logged and counted but does not
    block the loop — questions run against whatever the stores hold.

    Turns accumulate into an in-memory history the chat engine reads when
    preparing each search query (spec_v3 §4.8) — session-scoped by design:
    it lives in this function, dies with ``:quit``, and is never persisted
    (conversation persistence stays an API concern).

    Args:
        verbose: Effective console verbosity.

    Returns:
        ``0`` on clean exit (``:quit`` or end-of-input); ``1`` when a backup
        restore holds the corpus, so the startup ingest was refused.
    """
    settings = get_settings()

    refusal = _restore_refusal()
    if refusal is not None:
        _show_corpus_locked(refusal)
        return 1
    try:
        summary = ingest_flow(verbose=verbose)
    except CorpusLocked as error:  # a restore that began since the probe
        _show_corpus_locked(error)
        return 1
    _show_ingest_summary(summary)
    if summary.failed:
        logger.warning(
            "%d file(s) failed to ingest — answering from what was stored", summary.failed
        )

    # Resolve once so a misconfigured RETRIEVAL_METHOD fails before the loop.
    retriever = get_retriever(settings.RETRIEVAL_METHOD)
    llm = get_model("default")

    console.print(
        f"\nAsk a question ([bold]{QUIT_COMMAND}[/] to exit) — "
        f"retrieval: [bold]{settings.RETRIEVAL_METHOD}[/], top-{settings.TOP_K}\n"
    )
    history: list[Turn] = []
    while True:
        try:
            query = Prompt.ask("[bold cyan]varagity[/]", console=console)
        except (EOFError, KeyboardInterrupt):
            # Non-interactive stdin (e.g. the app container) or Ctrl-C/Ctrl-D.
            console.print()
            return 0
        query = query.strip()
        if not query:
            continue
        if query == QUIT_COMMAND:
            return 0
        state = query_flow(
            query,
            history=history,
            retriever=retriever,
            llm=llm,
            k=settings.TOP_K,
            verbose=verbose,
            on_retrieved=_show_matches,
        )
        console.print(Panel(Markdown(state["answer"]), title="answer", border_style="green"))
        history.append(Turn(role="user", content=query))
        history.append(Turn(role="assistant", content=state["answer"]))


def _results_writable() -> bool:
    """Prove, before an eval's flow starts, that its run can be saved.

    The run is saved only once everything has been measured, so a results
    folder that can't take it would lose the whole measurement. Asked before
    the tracked flow starts, like the corpus lock, so a refusal is one line
    rather than a failed flow run's traceback.

    Returns:
        ``True`` when the run can be saved; ``False`` once the reason (the
        folder, the error, and the likely fix) has been said in one line.
    """
    try:
        ensure_results_writable(RESULTS_DIR)
    except ResultsUnwritable as error:
        # escape: the message carries a path and an OS error, neither of which
        # rich may read as markup; soft_wrap keeps it one logical line.
        console.print(
            f"[bold red]Not evaluating:[/] {escape(str(error))}", highlight=False, soft_wrap=True
        )
        return False
    return True


def _run_eval(verbose: int) -> int:
    """Execute the ``eval`` subcommand: the retrieval matrix and chunker sweep.

    Args:
        verbose: Effective console verbosity.

    Returns:
        ``0`` on success (a failed run raises); ``1`` when the results
        folder can't be written, so nothing was measured.
    """
    if not _results_writable():
        return 1
    results = eval_flow(verbose=verbose)
    _show_matrix_results(results)
    return 0


def _run_eval_cookbook(verbose: int) -> int:
    """Execute the ``eval cookbook`` subcommand: the cookbook retrieval eval.

    Args:
        verbose: Effective console verbosity.

    Returns:
        ``0`` on success (a failed run raises); ``1`` when the results
        folder can't be written, so nothing was measured.
    """
    if not _results_writable():
        return 1
    results = cookbook_eval_flow(verbose=verbose)
    _show_cookbook_results(results)
    return 0


def _run_eval_ocr(verbose: int) -> int:
    """Execute the ``eval ocr`` subcommand: the OCR engine benchmark.

    Args:
        verbose: Effective console verbosity.

    Returns:
        ``0`` on success (a failed run raises); ``1`` when the results
        folder can't be written, so nothing was measured.
    """
    if not _results_writable():
        return 1
    results = ocr_benchmark_flow(verbose=verbose)
    _show_ocr_results(results)
    return 0


def _run_eval_chat(verbose: int) -> int:
    """Execute the ``eval chat`` subcommand: the chat-engine comparison.

    Args:
        verbose: Effective console verbosity.

    Returns:
        ``0`` on success (a failed run raises); ``1`` when the results
        folder can't be written, so nothing was measured.
    """
    if not _results_writable():
        return 1
    results = chat_eval_flow(verbose=verbose)
    _show_chat_results(results)
    return 0


def _run_eval_graph(
    verbose: int,
    *,
    profile: str,
    engines: list[str] | None,
    mode: str | None,
    skip_build: bool,
    message_target: int | None,
) -> int:
    """Execute the ``eval graph`` subcommand: the GraphRAG bake-off.

    Args:
        verbose: Effective console verbosity.
        profile: Fixture corpus profile (``smoke`` or ``full``).
        engines: Engine names from repeated ``--engine`` flags (``None``
            runs every registered engine).
        mode: Engine query mode override, or ``None`` for each adapter's
            primary mode.
        skip_build: Reuse the corpus and working directories instead of
            re-indexing.
        message_target: ``--message-target`` corpus cap, or ``None`` for the
            profile's own size.

    Returns:
        ``0`` on success (a failed run raises); ``1`` when the results
        folder can't be written, so nothing was measured.
    """
    if not _results_writable():
        return 1
    results = graph_eval_flow(
        profile=profile,
        engines=engines,
        mode=mode,
        skip_build=skip_build,
        message_target=message_target,
        verbose=verbose,
    )
    _show_graph_results(results)
    return 0


def _run_eval_phoenix(run: str | None, *, url: str, replace: bool) -> int:
    """Execute the ``eval phoenix`` subcommand: upload a saved run to Phoenix.

    The one ``eval`` target that is no Prefect flow: it measures nothing,
    only reads a run file and uploads it (:func:`~varagity.eval.phoenix.import_run`).

    Args:
        run: The run's name, or ``None`` for the newest run ``/evals`` charts.
        url: Phoenix's address (``--url``).
        replace: Import a run Phoenix already has (``--replace``).

    Returns:
        ``0`` once the run is in Phoenix; ``1`` when the import was refused
        or stopped partway, which is said in one line.
    """
    try:
        imported = import_run(run, base_url=url, replace=replace)
    except PhoenixImportError as error:
        # escape: the message echoes the run name as typed and quotes errors
        # from Phoenix, none of which rich may read as markup; soft_wrap keeps
        # it one logical line.
        console.print(
            f"[bold red]Not importing:[/] {escape(str(error))}", highlight=False, soft_wrap=True
        )
        return 1
    # escape: the URL is built from --url, whose brackets rich would read as
    # markup (an IPv6 host such as [fd00::1] would vanish from the line). Run
    # names hold none, but go through the same escape.
    console.print(
        f"Imported [bold]{escape(imported.run)}[/] into Phoenix: {imported.examples} "
        f"questions, {len(imported.experiments)} experiments. Open {escape(imported.url)}",
        highlight=False,
        soft_wrap=True,
    )
    return 0


def _show_configs(results: dict[str, Any], title: str) -> None:
    """Render a results document's configs as one table, grouped by index.

    Rows, groups and labels all come from the document — the strategy table
    (:mod:`varagity.eval.strategies`) wrote them there — so every eval over
    the table renders through this function, and a new strategy needs no
    edit here. Each index is a heading with its configs beneath it, in
    document order. Rows outside the six Contextual Retrieval strategies
    print dim, and the dim ``s/question`` column is each config's
    ``seconds`` over the document's question count.

    Files from before the strategy table still render: a config without a
    ``label`` prints its raw key, one without ``seconds`` shows a dash, and
    configs that name no listed index follow the groups, unindented.

    Args:
        results: A results document with ``k_values``, ``n_queries`` and
            ``configs`` (and ``indexes``, since the strategy table).
        title: The table's title.
    """
    k_values: list[int] = results["k_values"]
    configs: dict[str, dict[str, Any]] = results["configs"]
    table = Table(title=title)
    table.add_column("Configuration")
    for k in k_values:
        table.add_column(f"recall@{k}", justify="right")
    for k in k_values:
        table.add_column(f"pass@{k}", justify="right", style="dim")
    table.add_column("s/question", justify="right", style="dim")

    def add_config(key: str, *, indent: str) -> None:
        config = configs[key]
        seconds = config.get("seconds")
        table.add_row(
            f"{indent}{config.get('label', key)}",
            *(f"{config['recall'][str(k)]:.3f}" for k in k_values),
            *(f"{config['pass'][str(k)]:.3f}" for k in k_values),
            _fixed(None if seconds is None else seconds / results["n_queries"], 2),
            style="dim" if config.get("six") is False else None,
        )

    grouped: set[str] = set()
    for index in results.get("indexes") or []:
        table.add_row(index["label"], style="bold")
        for key, config in configs.items():
            if config.get("index") == index["key"]:
                add_config(key, indent="  ")
                grouped.add(key)
    for key in configs:
        if key not in grouped:
            add_config(key, indent="")
    console.print(table)


def _show_matrix_results(results: dict[str, Any]) -> None:
    """Render the retrieval matrix and the chunker sweep as tables.

    A run whose rerank cap did not count tokens throughout says so in one
    line under the tables (:func:`_show_rerank_cap_note`).

    Args:
        results: The :func:`varagity.eval.evaluate.run_matrix` document.
    """
    _show_configs(
        results,
        f"Retrieval matrix — {results['n_queries']} golden queries, "
        f"{results['chunks_ingested']} chunks",
    )
    _show_chunker_sweep(results)
    _show_rerank_cap_note(results)
    console.print(f"Results written to [bold]{results['results_path']}[/]")


def _rerank_cap(results: dict[str, Any]) -> str:
    """Name the rerank document cap a run measured under, in the unit it counted.

    Args:
        results: A results document with ``rerank_max_doc_tokens`` and
            ``rerank_cap_counted_in``.

    Returns:
        ``"768-token cap"``; ``"768-character cap"`` when the reranker's
        tokenizer could not be loaded; or ``"768-character, then 768-token,
        cap"`` when it loaded partway through the run (``"mixed"``).
    """
    cap = results["rerank_max_doc_tokens"]
    counted_in = results["rerank_cap_counted_in"]
    if counted_in == "tokens":
        return f"{cap}-token cap"
    if counted_in == "mixed":
        return f"{cap}-character, then {cap}-token, cap"
    return f"{cap}-character cap"


def _show_rerank_cap_note(results: dict[str, Any]) -> None:
    """Say in one line when a run's rerank cap did not count tokens throughout.

    Its rerank rows then judged documents cut by characters for all of the
    run, or for part of it, so their scores don't compare with a
    token-capped run's. A token-capped run prints nothing, and so does a
    file from before the cap was recorded.

    Args:
        results: The :func:`varagity.eval.evaluate.run_matrix` or
            :func:`varagity.eval.evaluate.run_chat_eval` document.
    """
    counted_in = results.get("rerank_cap_counted_in")
    if counted_in is None or counted_in == "tokens":
        return
    why = "loaded partway through" if counted_in == "mixed" else "did not load"
    console.print(
        f" Rerank rows measured under the {_rerank_cap(results)}: the reranker's tokenizer {why}"
    )


def _show_cookbook_results(results: dict[str, Any]) -> None:
    """Render the cookbook retrieval eval: the configs table and three notes.

    Under the table, in this order:

    1. which LLM wrote the blurbs, and how many this run reused and
       generated;
    2. the two rerank inputs of the contextual index compared question by
       question: on how many questions each one has the higher recall;
    3. how many rerank documents are over the length cap, with and without
       their blurbs, in the unit the cap counted in: tokens, characters,
       or characters then tokens for a run whose reranker tokenizer loaded
       partway through (:func:`_rerank_cap`).

    Every number is the document's own. A note whose fields the document
    lacks is left out, so a file from before the contextual index renders
    as its table alone. The results path comes last.

    Args:
        results: The :func:`varagity.eval.cookbook.run_cookbook_eval`
            document.
    """
    _show_configs(
        results,
        f"Cookbook retrieval — {results['n_queries']} queries, {results['chunks_ingested']} chunks",
    )
    blurbs = results.get("blurbs")
    if blurbs is not None:
        # Printed as it is spelled: a model's file name may hold square
        # brackets, which are console markup, or a `:name:` emoji code.
        console.print(
            f" Blurbs: {results['chat_model']} · {blurbs['reused']} cached, "
            f"{blurbs['generated']} generated",
            markup=False,
            emoji=False,
        )
    rerank_input = results.get("rerank_input")
    if rerank_input is not None:
        console.print(
            f" Rerank input, contextual hybrid + rerank, recall@{rerank_input['k']} per question:"
        )
        console.print(
            f"   content + blurb better on {rerank_input['content_and_blurb_better']} · "
            f"content only better on {rerank_input['content_only_better']} · the rest tied"
        )
    over_cap = results.get("rerank_docs_over_cap")
    if over_cap is not None:
        chunks = results["dataset"]["chunks"]
        console.print(
            f" Rerank documents over the {_rerank_cap(results)}: "
            f"content + blurb {over_cap['content_and_blurb']} of {chunks} · "
            f"content only {over_cap['content_only']} of {chunks}"
        )
    console.print(f"Results written to [bold]{results['results_path']}[/]")


def _show_chunker_sweep(results: dict[str, Any]) -> None:
    """Render the chunker sweep as a strategy × method table (spec_v2 §7.4).

    Args:
        results: The :func:`varagity.eval.evaluate.run_matrix` document
            (older result files without a sweep render nothing, and a
            sweep entry without a ``label`` prints its raw key).
    """
    sweep: dict[str, Any] = results.get("chunker_sweep") or {}
    if not sweep:
        return
    k_values: list[int] = results["k_values"]
    table = Table(title="Chunker sweep — contextual ingest per strategy, fact-anchored golden refs")
    table.add_column("Strategy", style="bold")
    table.add_column("Chunks", justify="right")
    table.add_column("Ingest s", justify="right")
    table.add_column("Method")
    for k in k_values:
        table.add_column(f"recall@{k}", justify="right")
    for k in k_values:
        table.add_column(f"pass@{k}", justify="right", style="dim")
    for strategy, data in sweep.items():
        for row, (method, scores) in enumerate(data["configs"].items()):
            table.add_row(
                strategy if row == 0 else "",
                str(data["chunks"]) if row == 0 else "",
                f"{data['ingest_seconds']:.1f}" if row == 0 else "",
                scores.get("label", method),
                *(f"{scores['recall'][str(k)]:.3f}" for k in k_values),
                *(f"{scores['pass'][str(k)]:.3f}" for k in k_values),
            )
    console.print(table)
    for strategy, data in sweep.items():
        if data["unresolved_facts"]:
            console.print(
                f"[yellow]{strategy}: {len(data['unresolved_facts'])} golden fact(s) not "
                f"found in any chunk (guaranteed misses): {data['unresolved_facts']}[/]"
            )


def _show_chat_results(results: dict[str, Any]) -> None:
    """Render the chat-engine eval: slice summaries and follow-up detail.

    A run whose rerank cap did not count tokens throughout says so in one
    line above the results path (:func:`_show_rerank_cap_note`).

    Args:
        results: The :func:`varagity.eval.evaluate.run_chat_eval` document.
    """
    k_values: list[int] = results["k_values"]
    engines: dict[str, Any] = results["engines"]
    engine_names = list(engines)

    summary = Table(
        title=f"Chat-engine eval — {results['n_conversations']} conversations, "
        f"{results['n_turns']} turns ({results['n_follow_up_turns']} follow-ups), "
        f"{results['chunks_ingested']} chunks"
    )
    summary.add_column("Method", style="bold")
    summary.add_column("Turns")
    summary.add_column("Engine", style="bold")
    for k in k_values:
        summary.add_column(f"recall@{k}", justify="right")
    for k in k_values:
        summary.add_column(f"pass@{k}", justify="right", style="dim")
    slice_labels = [("all", "all turns"), ("follow_up", "follow-ups")] + [
        (kind, kind) for kind in CONVERSATION_KINDS
    ]
    for method_row, method in enumerate(results["retrieval_configs"]):
        for slice_row, (slice_key, label) in enumerate(slice_labels):
            for engine_row, engine in enumerate(engine_names):
                method_summary = engines[engine]["summary"][method]
                scores = (
                    method_summary["by_kind"].get(slice_key)
                    if slice_key in CONVERSATION_KINDS
                    else method_summary[slice_key]
                )
                if scores is None:
                    continue
                summary.add_row(
                    method if slice_row == 0 and engine_row == 0 else "",
                    label if engine_row == 0 else "",
                    engine,
                    *(f"{scores['recall'][str(k)]:.3f}" for k in k_values),
                    *(f"{scores['pass'][str(k)]:.3f}" for k in k_values),
                )
        if method_row < len(results["retrieval_configs"]) - 1:
            summary.add_section()
    console.print(summary)

    # Per-follow-up detail: every engine ran the identical fixtures, so
    # conversation/turn positions line up across engines by construction.
    method = (
        "reranked"
        if "reranked" in results["retrieval_configs"]
        else (results["retrieval_configs"][0])
    )
    detail = Table(title=f"Follow-up turns — best golden rank under '{method}'")
    detail.add_column("Conversation", style="bold")
    detail.add_column("Kind", style="dim")
    detail.add_column("Follow-up")
    for engine in engine_names:
        detail.add_column(engine, justify="right")
    detail.add_column("Searched with")
    reference = engines[engine_names[0]]["conversations"]
    for conversation_index, conversation in enumerate(reference):
        for turn_index, turn in enumerate(conversation["turns"]):
            if turn["turn"] == 0:
                continue
            records = {
                engine: engines[engine]["conversations"][conversation_index]["turns"][turn_index]
                for engine in engine_names
            }
            ranks = []
            for engine in engine_names:
                found = [
                    rank
                    for rank in records[engine]["methods"][method]["golden_ranks"].values()
                    if rank is not None
                ]
                ranks.append(str(min(found)) if found else "—")
            rewrites = [
                (engine, record["search_query"])
                for engine, record in records.items()
                if record["condensed"]
            ]
            searched = "\n".join(
                _snippet(rewrite) if len(rewrites) == 1 else f"{engine}: {_snippet(rewrite)}"
                for engine, rewrite in rewrites
            )
            detail.add_row(
                conversation["name"],
                str(turn["kind"]),
                _snippet(turn["query"], limit=48),
                *ranks,
                searched or "—",
            )
    console.print(detail)

    for engine in engine_names:
        condense = engines[engine]["condense"]
        if condense["calls"]:
            console.print(
                f"{engine}: {condense['calls']} condense call(s), "
                f"mean {condense['mean_latency_s']:.3f} s, max {condense['max_latency_s']:.3f} s"
            )
        else:
            console.print(f"{engine}: no condense calls")
    if results["unresolved_facts"]:
        console.print(
            f"[yellow]{len(results['unresolved_facts'])} golden fact(s) not found in any "
            f"chunk (guaranteed misses): {results['unresolved_facts']}[/]"
        )
    _show_rerank_cap_note(results)
    console.print(f"Results written to [bold]{results['results_path']}[/]")


def _fixed(value: float | None, digits: int = 3) -> str:
    """Format an optional score for a table cell.

    Args:
        value: The score, or ``None`` where the measurement doesn't exist
            (an engine that surfaces no provenance, a skipped build).
        digits: Decimal places.

    Returns:
        The formatted number, or an em dash for ``None`` — which reads as
        "not reported", never as zero (criterion §8.2#4).
    """
    return "—" if value is None else f"{value:.{digits}f}"


def _show_graph_results(results: dict[str, Any]) -> None:
    """Render the graph bake-off: per-engine headline numbers and kind slices.

    Args:
        results: The :func:`varagity.eval.graph_eval.run_graph_eval` document.
    """
    engines: dict[str, Any] = results["engines"]
    corpus = results["corpus"]
    headline = Table(
        title=f"GraphRAG bake-off — {results['profile']} corpus, {corpus['messages']} messages "
        f"in {corpus['threads']} threads, {results['n_queries']} golden queries"
    )
    headline.add_column("Engine", style="bold")
    headline.add_column("Version", style="dim")
    headline.add_column("Index s", justify="right")
    headline.add_column("E/R/C", justify="right", style="dim")
    headline.add_column("Δ index s", justify="right")
    headline.add_column("Fact recall", justify="right")
    headline.add_column("Provenance", justify="right")
    headline.add_column("Query s", justify="right")
    headline.add_column("Fail", justify="right", style="dim")
    for engine, data in engines.items():
        build = data["build"]
        summary = data["summary"]
        stats = (build or {}).get("stats") or {}
        counts = "/".join(
            "—" if stats.get(key) is None else str(stats[key])
            for key in ("entities", "relations", "communities")
        )
        failures = len((build or {}).get("failures") or []) + summary["errors"]
        headline.add_row(
            engine,
            str(results["engine_versions"].get(engine) or "—"),
            _fixed(None if build is None else build["wall_clock_s"], 1),
            counts,
            _fixed(None if data["incremental"] is None else data["incremental"]["wall_clock_s"], 1),
            _fixed(summary["fact_recall"]),
            _fixed(summary["provenance_recall"]),
            _fixed(summary["mean_latency_s"], 1),
            str(failures) if failures else "0",
        )
    console.print(headline)

    slices = Table(title="By question kind — the shapes the bake-off discriminates on")
    slices.add_column("Engine", style="bold")
    slices.add_column("Kind")
    slices.add_column("Queries", justify="right", style="dim")
    slices.add_column("Fact recall", justify="right")
    slices.add_column("Provenance", justify="right")
    slices.add_column("Query s", justify="right", style="dim")
    for engine, data in engines.items():
        for row, (kind, scores) in enumerate(data["by_kind"].items()):
            slices.add_row(
                engine if row == 0 else "",
                kind,
                str(scores["n_queries"]),
                _fixed(scores["fact_recall"]),
                _fixed(scores["provenance_recall"]),
                _fixed(scores["mean_latency_s"], 1),
            )
    console.print(slices)

    for engine, data in engines.items():
        summary = data["summary"]
        if not summary["n_provenance_reported"]:
            console.print(
                f"[yellow]{engine}: surfaced no message provenance on any question — "
                f"reported as null, not zero[/]"
            )
        build_failures = (data["build"] or {}).get("failures") or []
        if build_failures:
            console.print(
                f"[yellow]{engine}: {len(build_failures)} indexing failure(s), first: "
                f"{_snippet(str(build_failures[0]))}[/]"
            )
        if summary["errors"]:
            console.print(f"[yellow]{engine}: {summary['errors']} query(ies) raised[/]")
    # Older result documents predate the cap; `.get` keeps them renderable.
    target = results.get("message_target")
    if target is not None:
        console.print(
            f"[yellow]--message-target {target}: a capped slice of the {results['profile']} "
            f"corpus ('{results.get('corpus_stem')}'), comparable only to runs over the "
            f"same corpus[/]"
        )
    if results["skip_build"]:
        console.print("[dim]--skip-build: reused each engine's existing graph[/]")
    console.print(f"Results written to [bold]{results['results_path']}[/]")


def _show_ocr_results(results: dict[str, Any]) -> None:
    """Render the OCR benchmark: intrinsic quality and retrieval impact.

    Args:
        results: The :func:`varagity.eval.ocr_benchmark.run_ocr_benchmark`
            document.
    """
    k_values: list[int] = results["k_values"]
    intrinsic = Table(
        title=f"OCR intrinsic quality — {len(results['fixtures'])} fixture PDFs "
        "(normalized CER/WER vs ground truth)"
    )
    intrinsic.add_column("Engine", style="bold")
    intrinsic.add_column("CER", justify="right")
    intrinsic.add_column("WER", justify="right")
    intrinsic.add_column("Pages/s", justify="right")
    for engine, data in results["engines"].items():
        overall = data["intrinsic"]["overall"]
        intrinsic.add_row(
            engine,
            f"{overall['cer']:.4f}",
            f"{overall['wer']:.4f}",
            f"{overall['pages_per_sec']:.3f}",
        )
    console.print(intrinsic)

    retrieval = Table(
        title=f"OCR retrieval impact — {results['n_scanned_queries']} scanned-doc queries "
        "(non-contextual ingest per engine)"
    )
    retrieval.add_column("Engine", style="bold")
    retrieval.add_column("Method")
    for k in k_values:
        retrieval.add_column(f"recall@{k}", justify="right")
    for engine, data in results["engines"].items():
        unresolvable = data["retrieval"]["unresolvable_golden_refs"]
        for method, scores in data["retrieval"]["methods"].items():
            retrieval.add_row(
                engine,
                method,
                *(f"{scores['recall'][str(k)]:.3f}" for k in k_values),
            )
        if unresolvable:
            console.print(
                f"[yellow]{engine}: {len(unresolvable)} golden ref(s) unresolvable under this "
                f"engine's chunk boundaries (counted as misses): {unresolvable}[/]"
            )
    console.print(retrieval)
    console.print(f"Results written to [bold]{results['results_path']}[/]")


def _show_matches(chunks: list[RetrievedChunk]) -> None:
    """Render the retrieved matches as a table (spec §10.1 step 4).

    Args:
        chunks: The retrieved chunks, best first (the ``Trace`` column shows
            each chunk's compact rank provenance when the retriever attached
            one — spec_v2 §9.2).
    """
    table = Table(title=f"Top {len(chunks)} matches")
    table.add_column("#", justify="right", style="dim")
    table.add_column("Score", justify="right")
    table.add_column("Source", style="bold")
    table.add_column("Trace", style="dim")
    table.add_column("Snippet")
    for rank, chunk in enumerate(chunks, start=1):
        source = str(chunk.metadata.get("file_name") or chunk.metadata.get("source", "<unknown>"))
        page = chunk.metadata.get("page")
        if page is not None:
            source = f"{source} p.{page}"
        trace = trace_badges(chunk.trace) if chunk.trace is not None else "—"
        table.add_row(str(rank), f"{chunk.score:.4f}", source, trace, _snippet(chunk.content))
    console.print(table)


def _snippet(text: str, limit: int = _SNIPPET_CHARS) -> str:
    """Collapse whitespace and truncate text for one table cell.

    Args:
        text: The chunk content.
        limit: Maximum characters to keep.

    Returns:
        A single-line snippet, ellipsized when truncated.
    """
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "…"


def _show_ingest_summary(summary: IngestSummary) -> None:
    """Render the ingest run's counters as a table.

    Args:
        summary: The finished run's counters.
    """
    table = Table(title="Ingest summary")
    table.add_column("Metric", style="bold")
    table.add_column("Count", justify="right")
    table.add_row("files discovered", str(summary.discovered))
    table.add_row("files ingested", str(summary.ingested))
    table.add_row("chunks stored", str(summary.chunks))
    table.add_row("skipped (unchanged)", str(summary.skipped))
    table.add_row("no extractable text", str(summary.no_text))
    table.add_row("unsupported (no parser yet)", str(summary.unsupported))
    table.add_row("failed", str(summary.failed), style="red" if summary.failed else None)
    console.print(table)
