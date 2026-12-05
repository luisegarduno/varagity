/**
 * The `/evals` page's pure half: what its URL says, which saved run it
 * shows, how that run's header reads, and the tables the run opens as.
 *
 * The page keeps no state of its own. The URL is the state (`?run=` names
 * the picked run), and everything on screen is derived from it, the run
 * list and the picked run's file (`evalRunsQuery`, `evalRunQuery` in
 * {@link file://./queries.ts}), so a copied link opens the same view.
 * React-free on purpose: Vitest covers `lib/`, not the components that draw
 * what this computes.
 *
 * The tables are the browser counterpart of the CLI's `_show_*` renderers
 * (`varagity/cli/app.py`), kept format-compatible so `/evals` prints what
 * the terminal printed: groups from the run's `indexes`, labels from each
 * config, and, for files from before the strategy table, raw config keys
 * and a dash for the time.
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

// ── A run's file, read the way the CLI reads it ───────────────────────────

/**
 * A saved run's document: its file as written (`EvalRunResponse.document`).
 *
 * Typed no deeper than its top level on purpose. Each eval kind has its own
 * shape, and older files lack fields newer ones carry, so every read below
 * is guarded: a field that is absent, or isn't what it should be, reads as
 * missing (a dash in a cell, a fact left out), never as an error.
 */
export type RunDocument = Record<string, unknown>;

/** One column of a run table. */
export interface RunColumn {
  /** The header, as the CLI prints it (`recall@5`, `s/question`). */
  label: string;
  /** Holds numbers: right-aligned, in tabular figures. */
  numeric?: boolean;
  /** A column the CLI prints dim (`pass@k`, `s/question`). */
  dim?: boolean;
}

/** One row of a run table. */
export interface RunRow {
  /** One cell per column; a heading row has its label alone. */
  cells: string[];
  /** A group's heading (an index group), over the indented rows below it. */
  heading?: boolean;
  /** A row under a heading. */
  indent?: boolean;
  /** A row the CLI prints dim: a config outside Anthropic's six. */
  dim?: boolean;
}

/** One table of a run, as the CLI prints it. */
export interface RunTable {
  /** The table's title (the CLI's title for it). */
  title: string;
  columns: RunColumn[];
  rows: RunRow[];
  /** The lines printed under the table, in order. */
  notes: string[];
}

/** What a cell holds when the file has no number for it: "not reported", never zero. */
export const DASH = "—";

/**
 * A number as the CLI's `_fixed` prints it: `digits` decimals, rounded the
 * way Python's `f"{value:.3f}"` rounds, or {@link DASH} when there is none.
 *
 * `toFixed` rounds the same exact binary value Python does, and parts from
 * it only on an exact tie, which it rounds up where Python rounds to even
 * (`0.0625` prints `0.063`, Python `0.062`). A tie at `digits` decimals is
 * an odd multiple of 2^-(digits+1), which scaling by a power of two (exact
 * in floating point) tests cheaply; there the even neighbour is kept, so
 * the page and the terminal agree digit for digit.
 */
export function fixed(value: number | null, digits = 3): string {
  if (value === null) return DASH;
  const rounded = value.toFixed(digits);
  const scaled = Math.abs(value) * 2 ** (digits + 1);
  if (!Number.isInteger(scaled) || scaled % 2 !== 1) return rounded;
  // toFixed took the tie away from zero; Python keeps the even digit.
  const last = Number(rounded[rounded.length - 1]);
  return last % 2 === 0 ? rounded : `${rounded.slice(0, -1)}${last - 1}`;
}

/** A JSON object's fields, or `null` for anything else (arrays included). */
function record(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

/** A finite number, or `null` for anything else. */
function finite(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** A non-empty string, or `null` for anything else. */
function text(value: unknown): string | null {
  return typeof value === "string" && value !== "" ? value : null;
}

/** The run's k values, in the file's order (the CLI's column order). */
function kValues(doc: RunDocument): number[] {
  const values = Array.isArray(doc.k_values) ? doc.k_values : [];
  return values.flatMap((value) => {
    const k = finite(value);
    return k === null ? [] : [k];
  });
}

/** One score of a `{"5": …, "10": …}` block, to three decimals. */
function score(block: Record<string, unknown> | null, k: number): string {
  return fixed(finite(block?.[String(k)]), 3);
}

/** The index groups a run names (`indexes`), in its order; an entry without a key groups nothing. */
function indexGroups(doc: RunDocument): { key: string; label: string }[] {
  const entries = Array.isArray(doc.indexes) ? doc.indexes : [];
  return entries.flatMap((entry) => {
    const index = record(entry);
    const key = text(index?.key);
    return key === null ? [] : [{ key, label: text(index?.label) ?? key }];
  });
}

/** The configs table's name and question unit per kind: the CLI's titles. */
const CONFIGS_TITLES = new Map([
  [
    "retrieval_matrix",
    { name: "Retrieval matrix", questions: "golden queries" },
  ],
  ["cookbook_retrieval", { name: "Cookbook retrieval", questions: "queries" }],
]);

/**
 * The configs table's title: `Retrieval matrix — 20 golden queries, 16
 * chunks`, `Cookbook retrieval — 248 queries, 737 chunks`. A count the file
 * doesn't hold is left out.
 */
function configsTitle(doc: RunDocument): string {
  const { name, questions } = CONFIGS_TITLES.get(text(doc.kind) ?? "") ?? {
    name: "Retrieval configs",
    questions: "queries",
  };
  const counts: string[] = [];
  const queries = finite(doc.n_queries);
  if (queries !== null) counts.push(`${queries} ${questions}`);
  const chunks = finite(doc.chunks_ingested);
  if (chunks !== null) counts.push(`${chunks} chunks`);
  return counts.length === 0 ? name : `${name} — ${counts.join(", ")}`;
}

/**
 * A run's configs as one table: the CLI's `_show_configs`, rule for rule.
 *
 * Columns are the configuration, recall@k for each of the run's
 * `k_values`, pass@k (dim) and `s/question` (dim), in the file's k order:
 * JavaScript sorts integer-like keys, so a score block's own key order is
 * never the column order. Each index group the run names (`indexes`) is a
 * heading with its configs beneath it, indented, in file order; configs
 * that name no listed index follow the groups, unindented. A config without
 * a label shows its raw key, one without `seconds` a dash, and a config
 * outside the six (`six: false`) is dim, so a file from before the strategy
 * table, which has no `indexes`, opens as one ungrouped table of raw keys.
 *
 * @returns The table, or `null` for a run with no configs to show (no
 *   `configs` object, or no `k_values`): those kinds print other tables.
 */
export function configsTable(doc: RunDocument): RunTable | null {
  const ks = kValues(doc);
  const configs = Object.entries(record(doc.configs) ?? {}).flatMap(
    ([key, value]) => {
      const config = record(value);
      return config === null ? [] : [{ key, config }];
    },
  );
  if (ks.length === 0 || configs.length === 0) return null;
  const queries = finite(doc.n_queries);

  const configRow = (
    { key, config }: (typeof configs)[number],
    indent: boolean,
  ): RunRow => {
    const recall = record(config.recall);
    const pass = record(config.pass);
    const seconds = finite(config.seconds);
    const perQuestion =
      seconds === null || queries === null || queries <= 0
        ? null
        : seconds / queries;
    return {
      cells: [
        text(config.label) ?? key,
        ...ks.map((k) => score(recall, k)),
        ...ks.map((k) => score(pass, k)),
        fixed(perQuestion, 2),
      ],
      indent,
      dim: config.six === false,
    };
  };

  const rows: RunRow[] = [];
  const grouped = new Set<string>();
  for (const index of indexGroups(doc)) {
    rows.push({ cells: [index.label], heading: true });
    for (const entry of configs) {
      if (entry.config.index !== index.key) continue;
      rows.push(configRow(entry, true));
      grouped.add(entry.key);
    }
  }
  for (const entry of configs) {
    if (!grouped.has(entry.key)) rows.push(configRow(entry, false));
  }

  return {
    title: configsTitle(doc),
    columns: [
      { label: "Configuration" },
      ...ks.map((k) => ({ label: `recall@${k}`, numeric: true })),
      ...ks.map((k) => ({ label: `pass@${k}`, numeric: true, dim: true })),
      { label: "s/question", numeric: true, dim: true },
    ],
    rows,
    notes: [],
  };
}

/** A top-level scalar as the file spells it; `null` is a dash. */
function scalarText(value: unknown): string {
  return value === null ? DASH : String(value);
}

/**
 * A run's top-level scalars as a two-column table, in file order: what
 * every run shows when the page has no other table for its kind. The
 * nested blocks it leaves out are named in a note, so a run never looks
 * emptier than its file.
 */
function fieldsTable(doc: RunDocument): RunTable {
  const rows: RunRow[] = [];
  const nested: string[] = [];
  for (const [key, value] of Object.entries(doc)) {
    if (typeof value === "object" && value !== null) nested.push(key);
    else rows.push({ cells: [key, scalarText(value)] });
  }
  return {
    title: "Top-level fields",
    columns: [{ label: "Field" }, { label: "Value" }],
    rows,
    notes:
      nested.length === 0
        ? []
        : [`Nested fields not shown: ${nested.join(", ")}.`],
  };
}

/**
 * The tables a run opens as, in order: its configs table, as the CLI prints
 * a matrix or cookbook run; otherwise a table of the file's top-level
 * fields.
 */
export function runTables(doc: RunDocument): RunTable[] {
  return [configsTable(doc) ?? fieldsTable(doc)];
}

/**
 * A table's rows in sections, one `<tbody>` each, so a heading names exactly
 * the rows it heads: a heading with the indented rows beneath it, and each
 * run of rows outside any heading on its own.
 */
export function tableSections(rows: RunRow[]): RunRow[][] {
  const sections: RunRow[][] = [];
  let open: RunRow[] | null = null;
  let headed = false;
  for (const row of rows) {
    if (open === null || row.heading || (headed && !row.indent)) {
      open = [];
      sections.push(open);
      headed = row.heading === true;
    }
    open.push(row);
  }
  return sections;
}

/** A model's name without its owner: `BAAI/bge-reranker-v2-m3` → `bge-reranker-v2-m3`. */
function modelName(model: string): string {
  const name = model.slice(model.lastIndexOf("/") + 1);
  return name === "" ? model : name;
}

/**
 * The header badges only the run's file knows, after {@link runBadges}':
 * how many chunks it ingested, and the embedding and rerank models it
 * measured with. A fact the file doesn't record has no badge.
 */
export function docBadges(doc: RunDocument): string[] {
  const badges: string[] = [];
  const chunks = finite(doc.chunks_ingested);
  if (chunks !== null) badges.push(`${chunks} chunk${chunks === 1 ? "" : "s"}`);
  for (const field of ["embedding_model", "rerank_model"]) {
    const model = text(doc[field]);
    if (model !== null) badges.push(modelName(model));
  }
  return badges;
}
