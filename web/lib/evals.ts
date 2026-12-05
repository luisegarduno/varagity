/**
 * The `/evals` page's pure half: what its URL says, which saved run it
 * shows, how that run's header reads, the tables the run opens as, and the
 * failed-retrievals chart a labelled run draws.
 *
 * The page keeps no state of its own. The URL is the state (`?run=` names
 * the picked run, `?k=` the chart's k), and everything on screen is derived
 * from it, the run list and the picked run's file (`evalRunsQuery`,
 * `evalRunQuery` in {@link file://./queries.ts}), so a copied link opens
 * the same view. React-free on purpose: Vitest covers `lib/`, not the
 * components that draw what this computes.
 *
 * The tables are the browser counterpart of the CLI's `_show_*` renderers
 * (`varagity/cli/app.py`), kept format-compatible so `/evals` prints what
 * the terminal printed: groups from the run's `indexes`, labels from each
 * config, and, for files from before the strategy table, raw config keys
 * and a dash for the time. The chart reads the same fields, so a strategy
 * added to the table charts under its own label and group with no change
 * here.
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
  /** The chart's k (`?k=`), or `null` for the run's default ({@link pickK}). */
  k: number | null;
}

/**
 * Read the page's state from its query string. An absent or empty `?run=`
 * is no pick; any other value is kept as it is, since whether it names a
 * listed run is {@link pickRun}'s call. `?k=` counts only as a whole number
 * above zero written in digits (`20`, not `20.0` or `2e1`); anything else
 * is no k, and whether the run has the k is {@link pickK}'s call.
 */
export function readEvalsParams(search: URLSearchParams): EvalsParams {
  return { run: search.get("run") || null, k: readK(search.get("k")) };
}

/** `?k=` as a whole number above zero, or `null` for anything else. */
function readK(value: string | null): number | null {
  if (value === null || !/^[0-9]+$/.test(value)) return null;
  const k = Number(value);
  return Number.isSafeInteger(k) && k > 0 ? k : null;
}

/**
 * The URL of one state of the page: `/evals?run=…&k=…`, each part only
 * when it is set, so nothing picked is bare `/evals`. The inverse of
 * {@link readEvalsParams}.
 */
export function evalsHref(params: EvalsParams): string {
  const search = new URLSearchParams();
  if (params.run) search.set("run", params.run);
  if (params.k !== null) search.set("k", String(params.k));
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

/** One score of a `{"5": …, "10": …}` block, or `null` when the block has none for `k`. */
function scoreAt(block: unknown, k: number): number | null {
  return finite(record(block)?.[String(k)]);
}

/** One score of a `{"5": …, "10": …}` block, to three decimals. */
function score(block: unknown, k: number): string {
  return fixed(scoreAt(block, k), 3);
}

/** One config of a run: its key in `configs`, and its fields. */
interface ConfigEntry {
  key: string;
  config: Record<string, unknown>;
}

/** The run's configs, in file order; an entry that isn't an object is skipped. */
function configEntries(doc: RunDocument): ConfigEntry[] {
  return Object.entries(record(doc.configs) ?? {}).flatMap(([key, value]) => {
    const config = record(value);
    return config === null ? [] : [{ key, config }];
  });
}

/**
 * A config's time per question (the CLI's `s/question`): its `seconds`
 * over the run's question count, or `null` without both, or without a
 * question to divide by.
 */
function perQuestion(
  config: Record<string, unknown>,
  queries: number | null,
): number | null {
  const seconds = finite(config.seconds);
  return seconds === null || queries === null || queries <= 0
    ? null
    : seconds / queries;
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
  const configs = configEntries(doc);
  if (ks.length === 0 || configs.length === 0) return null;
  const queries = finite(doc.n_queries);

  const configRow = (
    { key, config }: ConfigEntry,
    indent: boolean,
  ): RunRow => ({
    cells: [
      text(config.label) ?? key,
      ...ks.map((k) => score(config.recall, k)),
      ...ks.map((k) => score(config.pass, k)),
      fixed(perQuestion(config, queries), 2),
    ],
    indent,
    dim: config.six === false,
  });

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
 * The tables the CLI prints for a run, rebuilt from its file: a matrix or
 * cookbook run's configs table. `null` when the page rebuilds none for the
 * file, which then opens as its top-level fields. {@link chartNotice} reads
 * this too, so the notice names whichever of the two the page shows.
 */
function cliTables(doc: RunDocument): RunTable[] | null {
  const configs = configsTable(doc);
  return configs === null ? null : [configs];
}

/**
 * The tables a run opens as, in order: the ones the CLI prints for it
 * ({@link cliTables}), else a table of the file's top-level fields.
 */
export function runTables(doc: RunDocument): RunTable[] {
  return cliTables(doc) ?? [fieldsTable(doc)];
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

// ── The failed-retrievals chart ───────────────────────────────────────────

/** An aside the page shows in place of something: a bold lead, then the rest. */
export interface Notice {
  lead: string;
  body: string;
}

/** One bar of the chart: one config, at the chart's k. */
export interface ChartBar {
  /** The config's key in the file (`hybrid_rerank_contextual`): the bar's identity. */
  key: string;
  /** The config's own label (`hybrid + rerank`), else its key. */
  label: string;
  /** In Anthropic's six: every config the file doesn't mark `six: false`, as in the table. */
  six: boolean;
  /**
   * Failed retrievals @k, in percent: (1 − recall@k) × 100, the share of
   * golden chunks missing from the config's top k. `null` when the file has
   * no recall@k for it, which draws no bar: not reported, never zero.
   */
  failed: number | null;
  /** recall@k as the file has it (0–1), for the tooltip. */
  recall: number | null;
  /** pass@k as the file has it (0–1), for the tooltip. */
  pass: number | null;
  /** Seconds per question, the table's `s/question`, for the tooltip. */
  perQuestion: number | null;
  /**
   * The facet's lowest bar, and any bar that prints the same value: the
   * only bars with a value label.
   */
  best: boolean;
  /** The bar's color: the six's (`--color-six`) or the others' (`--color-other`). */
  fill: string;
}

/** One facet of the chart: an index group the run names, its configs as bars in file order. */
export interface ChartFacet {
  /** The group's key (`contextual`). */
  key: string;
  /** The group's label (`contextual index`), the facet's caption. */
  label: string;
  bars: ChartBar[];
}

/** A run's failed-retrievals chart at one k. */
export interface ChartModel {
  /** The k the chart is drawn at. */
  k: number;
  /** The run's own k values, in file order, each once: the k control's choices. */
  kValues: number[];
  /** One per index group the run names (`indexes`), in file order; a group with no configs has none. */
  facets: ChartFacet[];
  /** The value axis' ceiling, in percent: one for every facet, so bars compare across them. */
  max: number;
  /** The value axis' ticks, from 0 up to {@link ChartModel.max}. */
  ticks: number[];
  /** Every bar failed 0.0% at this k, so the run can't tell its configs apart. */
  allZero: boolean;
  /** Some config is outside the six: the chart has two colors, and so a legend. */
  others: boolean;
  /** How many questions the run asked (`n_queries`), when its file says. */
  questions: number | null;
  /** How many chunks it ingested (`chunks_ingested`), when its file says. */
  chunks: number | null;
}

/** A bar's color in the six: the chart container's `six` series. */
const SIX_FILL = "var(--color-six)";

/** A bar's color outside the six: the chart container's `other` series. */
const OTHER_FILL = "var(--color-other)";

/** The steps a value axis may count in, finest first. */
const AXIS_STEPS = [1, 2, 2.5, 5, 10, 20, 25, 50];

/**
 * The k the chart is drawn at: the requested one when the run has it, else
 * the run's largest (recall@20, the cookbook's headline), else `null` for a
 * run with no k values, which has nothing to chart.
 */
export function pickK(
  doc: RunDocument,
  requested: number | null,
): number | null {
  const ks = kValues(doc);
  if (requested !== null && ks.includes(requested)) return requested;
  return ks.length === 0 ? null : Math.max(...ks);
}

/**
 * A run's failed-retrievals chart at `k`, from its file alone.
 *
 * One facet per index group the run names (`indexes`), in file order, each
 * with its configs as bars in file order. Labels, groups and membership in
 * the six all come from the file, so the page holds no strategy names. A
 * config that names no listed group is in the table, not the chart. Every
 * facet shares one value axis, so a bar compares across facets as well as
 * within its own.
 *
 * Whether a run is charted at all is the API's `chartable`, never this
 * function's call: it draws whatever the file holds.
 */
export function chartModel(doc: RunDocument, k: number): ChartModel {
  const queries = finite(doc.n_queries);
  const configs = configEntries(doc);
  const seen = new Set<string>();
  const facets: ChartFacet[] = [];
  for (const index of indexGroups(doc)) {
    if (seen.has(index.key)) continue;
    seen.add(index.key);
    const bars = configs
      .filter(({ config }) => config.index === index.key)
      .map((entry) => chartBar(entry, k, queries));
    if (bars.length > 0) {
      facets.push({ key: index.key, label: index.label, bars: markBest(bars) });
    }
  }

  const bars = facets.flatMap((facet) => facet.bars);
  const highest = Math.max(0, ...bars.map((bar) => bar.failed ?? 0));
  const { top, step } = valueAxis(highest);
  return {
    k,
    kValues: [...new Set(kValues(doc))],
    facets,
    max: top,
    ticks: Array.from(
      { length: Math.round(top / step) + 1 },
      (_, tick) => tick * step,
    ),
    allZero: bars.length > 0 && bars.every((bar) => bar.failed === 0),
    others: bars.some((bar) => !bar.six),
    questions: queries,
    chunks: finite(doc.chunks_ingested),
  };
}

/** One config as a bar at `k`; {@link markBest} decides `best`. */
function chartBar(
  { key, config }: ConfigEntry,
  k: number,
  queries: number | null,
): ChartBar {
  const recall = scoreAt(config.recall, k);
  const six = config.six !== false;
  return {
    key,
    label: text(config.label) ?? key,
    six,
    failed: failedPercent(recall),
    recall,
    pass: scoreAt(config.pass, k),
    perQuestion: perQuestion(config, queries),
    best: false,
    fill: six ? SIX_FILL : OTHER_FILL,
  };
}

/**
 * (1 − recall) × 100, kept within 0–100, with floating-point dust snapped
 * to zero: a recall of 1 that averaged to 0.9999999999999999 still reads as
 * nothing failed.
 */
function failedPercent(recall: number | null): number | null {
  if (recall === null) return null;
  const failed = Math.min(100, Math.max(0, (1 - recall) * 100));
  return failed < 1e-9 ? 0 : failed;
}

/**
 * A facet's bars with the lowest marked best, and with it every bar that
 * prints the same value: two bars that both read 4.4% are tied, whatever
 * their next digit says.
 */
function markBest(bars: ChartBar[]): ChartBar[] {
  const drawn = bars.flatMap((bar) =>
    bar.failed === null ? [] : [bar.failed],
  );
  if (drawn.length === 0) return bars;
  const lowest = percent(Math.min(...drawn));
  return bars.map((bar) => ({
    ...bar,
    best: bar.failed !== null && percent(bar.failed) === lowest,
  }));
}

/**
 * A value axis for bars up to `highest` percent: the finest step that
 * reaches it in at most six ticks above zero, plus a step of headroom when
 * the tallest bar would all but touch the top (never past 100%).
 */
function valueAxis(highest: number): { top: number; step: number } {
  for (const step of AXIS_STEPS) {
    const top = Math.max(step, Math.ceil(highest / step) * step);
    if (top / step <= 6) {
      const crowded = highest / top > 0.92 && top + step <= 100;
      return { top: crowded ? top + step : top, step };
    }
  }
  // Not reached: a failed share is at most 100%, five steps of 20.
  return { top: 100, step: 20 };
}

/** A failed share as the chart prints it, to one decimal (`15.7%`), or {@link DASH}. */
export function percent(value: number | null): string {
  return value === null ? DASH : `${fixed(value, 1)}%`;
}

/** A value-axis tick: a whole percent bare (`20%`), a half step with its decimal (`7.5%`). */
export function axisTick(value: number): string {
  return Number.isInteger(value) ? `${value}%` : `${value.toFixed(1)}%`;
}

/** `1 question`, `248 questions`. */
function counted(count: number, noun: string): string {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

/** The chart's subtitle: what a bar measures, over how many questions, and which way is better. */
export function chartSubtitle(model: ChartModel): string {
  const { k, questions } = model;
  const over =
    questions === null
      ? ""
      : `, averaged over ${counted(questions, "question")}`;
  return `Share of golden chunks missing from each configuration's top ${k}${over} (1 − recall@${k}). Lower is better.`;
}

/**
 * What the chart says instead of drawing bars when every config failed
 * 0.0% ({@link ChartModel.allZero}): a run whose corpus is too small to
 * tell the strategies apart, as the fixture corpus's matrix runs are.
 */
export function allZeroNotice(model: ChartModel): Notice {
  const configs = model.facets.reduce(
    (sum, facet) => sum + facet.bars.length,
    0,
  );
  const { questions, chunks } = model;
  const size =
    questions === null || chunks === null
      ? ""
      : ` It asked ${counted(questions, "question")} over ${counted(chunks, "chunk")}.`;
  return {
    lead: `Every configuration found every golden chunk in its top ${model.k}.`,
    body: `Failed retrievals are 0.0% for all ${counted(configs, "config")}, so this run can't tell the strategies apart.${size}`,
  };
}

/**
 * Why the page draws no chart for a run, as the notice above its tables
 * says it; `null` for a run it charts: one the API calls `chartable`, with
 * k values to draw at.
 *
 * For a kind the page doesn't chart, the notice also says what the tables
 * below are, from the same {@link cliTables} that {@link runTables} draws
 * them by: the CLI's tables once the page rebuilds them for that kind, and
 * the file's top-level fields until then. The sentence therefore changes
 * with the tables, and needs no edit of its own.
 */
export function chartNotice(run: EvalRun, doc: RunDocument): Notice | null {
  if (run.chartable) {
    return kValues(doc).length > 0
      ? null
      : {
          lead: "No chart for this run.",
          body: "Its file records no k values, so there is no recall@k to draw.",
        };
  }
  if (configsTable(doc) !== null) {
    return {
      lead: "No chart for this run.",
      body: "It was saved before the strategy table, so its configs carry no label or index group. Showing the table, keyed by raw config key.",
    };
  }
  return {
    lead: `${runTag(run)} runs have no chart.`,
    body:
      cliTables(doc) === null
        ? "Showing this run's top-level fields."
        : "Showing the tables the CLI prints for this kind.",
  };
}
