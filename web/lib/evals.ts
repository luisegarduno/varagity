/**
 * The `/evals` page's pure half: what its URL says, which saved run it
 * shows, and how that run's header reads.
 *
 * The page keeps no state of its own. The URL is the state (`?run=` names
 * the picked run), and everything on screen is derived from it and the run
 * list (`evalRunsQuery` in {@link file://./queries.ts}), so a copied link
 * opens the same view. React-free on purpose: Vitest covers `lib/`, not the
 * components that draw what this computes.
 */
import type { EvalRun } from "@/lib/api";

/** The page's route. */
export const EVALS_PATH = "/evals";

/**
 * The kind a run lists under when its file is not a JSON object (a run
 * caught half-written): the API's `varagity.eval.runs.UNREADABLE_KIND`.
 */
export const UNREADABLE_KIND = "unreadable";

/** What the `/evals` URL can say. */
export interface EvalsParams {
  /** The picked run's name (`?run=`), or `null` for the default run. */
  run: string | null;
}

/**
 * Read the page's state from its query string. An absent or empty `?run=`
 * is no pick; any other value is kept as it is, since whether it names a
 * listed run is {@link pickRun}'s call.
 */
export function readEvalsParams(search: URLSearchParams): EvalsParams {
  return { run: search.get("run") || null };
}

/**
 * The URL of one state of the page: `/evals?run=…`, or bare `/evals` when
 * nothing is picked. The inverse of {@link readEvalsParams}.
 */
export function evalsHref(params: EvalsParams): string {
  const search = new URLSearchParams();
  if (params.run) search.set("run", params.run);
  const query = search.toString();
  return query === "" ? EVALS_PATH : `${EVALS_PATH}?${query}`;
}

/**
 * The run the page shows: the requested one when the list has it; else the
 * newest run the page can chart; else the newest run; else `null`, when
 * nothing is saved yet. `runs` is newest first, as the API lists them.
 */
export function pickRun(
  runs: EvalRun[],
  requested: string | null,
): EvalRun | null {
  const named =
    requested === null
      ? undefined
      : runs.find((run) => run.name === requested);
  return named ?? runs.find((run) => run.chartable) ?? runs[0] ?? null;
}

/**
 * The run's short kind: the tag the evals put after the stamp in the file
 * name (`cookbook`, `matrix`, `chat`, `ocr`, `graph`).
 */
export function runTag(run: EvalRun): string {
  const dash = run.name.indexOf("-");
  return dash === -1 ? run.name : run.name.slice(dash + 1);
}

/**
 * A run's save time as the page prints it, in UTC to the minute
 * (`2026-12-03 22:40`). A timestamp that won't parse is shown as it came.
 */
export function formatRunTime(timestamp: string): string {
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) return timestamp;
  return date.toISOString().slice(0, 16).replace("T", " ");
}

/**
 * The run's header badges, in order: its kind, what it measured, how many
 * questions it asked, when it was saved (UTC), and whether the page charts
 * it (`chart`) or shows it as tables (`table only`). A fact the file
 * doesn't record has no badge, and an unreadable run's kind already says
 * all there is to say, so it gets no chart badge.
 */
export function runBadges(run: EvalRun): string[] {
  const badges = [run.kind];
  if (run.corpus !== null) badges.push(run.corpus);
  if (run.n_queries !== null) {
    badges.push(`${run.n_queries} question${run.n_queries === 1 ? "" : "s"}`);
  }
  badges.push(`${formatRunTime(run.timestamp)} UTC`);
  if (run.kind !== UNREADABLE_KIND) {
    badges.push(run.chartable ? "chart" : "table only");
  }
  return badges;
}

/**
 * One line of the run picker: `2026-12-03 22:40 · cookbook · 248 q`, then
 * `· table` for a run the page shows as tables, or `· unreadable`.
 */
export function runOptionLabel(run: EvalRun): string {
  const parts = [formatRunTime(run.timestamp), runTag(run)];
  if (run.n_queries !== null) parts.push(`${run.n_queries} q`);
  if (run.kind === UNREADABLE_KIND) parts.push("unreadable");
  else if (!run.chartable) parts.push("table");
  return parts.join(" · ");
}
