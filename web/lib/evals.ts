/**
 * The `/evals` page's pure half: what its URL says, which saved run it
 * shows, how that run's header reads, the tables the run opens as, the
 * failed-retrievals chart a labelled run draws, and how two such runs
 * compare.
 *
 * The page keeps no state of its own. The URL is the state (`?run=` names
 * the picked run, `?compare=` the run it is compared with, `?k=` the
 * chart's k), and everything on screen is derived from it, the run list
 * and the runs' files (`evalRunsQuery`, `evalRunQuery` in
 * {@link file://./queries.ts}), so a copied link opens the same view.
 * React-free on purpose: Vitest covers `lib/`, not the components that draw
 * what this computes.
 *
 * The tables are the browser counterpart of the CLI's `_show_*` renderers
 * (`varagity/cli/app.py`), kept format-compatible so `/evals` prints what
 * the terminal printed: groups from the run's `indexes`, labels from each
 * config, and, for files from before the strategy table, raw config keys
 * and a dash for the time. The chart reads the same fields, so a strategy
 * added to the table charts under its own label and group with no change
 * here. A comparison pairs two runs' configs by key, so it needs no names
 * either.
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
  /**
   * The run it is compared with (`?compare=`), or `null` for none; whether
   * the page can compare the two is {@link pickCompare}'s call.
   */
  compare: string | null;
  /** The chart's k (`?k=`), or `null` for the run's default ({@link pickK}). */
  k: number | null;
}

/**
 * Read the page's state from its query string. An absent or empty `?run=`
 * or `?compare=` is no pick; any other value is kept as it is, since
 * whether it names a listed run is {@link pickRun}'s call (and
 * {@link pickCompare}'s). `?k=` counts only as a whole number above zero
 * written in digits (`20`, not `20.0` or `2e1`); anything else is no k, and
 * whether the run has the k is {@link pickK}'s call.
 */
export function readEvalsParams(search: URLSearchParams): EvalsParams {
  return {
    run: search.get("run") || null,
    compare: search.get("compare") || null,
    k: readK(search.get("k")),
  };
}

/** `?k=` as a whole number above zero, or `null` for anything else. */
function readK(value: string | null): number | null {
  if (value === null || !/^[0-9]+$/.test(value)) return null;
  const k = Number(value);
  return Number.isSafeInteger(k) && k > 0 ? k : null;
}

/**
 * The URL of one state of the page: `/evals?run=…&compare=…&k=…`, each
 * part only when it is set, so nothing picked is bare `/evals`. The inverse
 * of {@link readEvalsParams}.
 */
export function evalsHref(params: EvalsParams): string {
  const search = new URLSearchParams();
  if (params.run) search.set("run", params.run);
  if (params.compare) search.set("compare", params.compare);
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
  /**
   * One cell per column; a heading row has its label alone. A cell is its
   * text, or a {@link RunCell} when it carries a tone too (a comparison's Δ).
   */
  cells: (string | RunCell)[];
  /** A group's heading (an index group), over the indented rows below it. */
  heading?: boolean;
  /** A row under a heading. */
  indent?: boolean;
  /** A row the CLI prints dim: a config outside Anthropic's six. */
  dim?: boolean;
}

/** Which way a toned cell reads: a score that rose (`better`) or fell (`worse`). */
export type CellTone = "better" | "worse";

/** A cell that carries a tone as well as its text: a comparison's Δ. */
export interface RunCell {
  text: string;
  tone?: CellTone;
}

/** A cell's text, whether or not it carries a tone. */
export function cellText(cell: string | RunCell): string {
  return typeof cell === "string" ? cell : cell.text;
}

/** A cell's tone, or `undefined` for a plain one. */
export function cellTone(cell: string | RunCell): CellTone | undefined {
  return typeof cell === "string" ? undefined : cell.tone;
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

/**
 * Which of two compared runs measured a config: both, only the selected run
 * (`new`), or only the baseline (`dropped`).
 */
export type PairStatus = "both" | "new" | "dropped";

/**
 * One bar of the chart: one config, at the chart's k. In a comparison, one
 * slot of two bars: the config in the baseline run, then in the selected one.
 */
export interface ChartBar {
  /**
   * The config's key in the file (`hybrid_rerank_contextual`): the bar's
   * identity, and what pairs two runs' bars.
   */
  key: string;
  /** The config's own label (`hybrid + rerank`), else its key. */
  label: string;
  /** In Anthropic's six: every config the file doesn't mark `six: false`, as in the table. */
  six: boolean;
  /**
   * Failed retrievals @k, in percent: (1 − recall@k) × 100, the share of
   * golden chunks missing from the config's top k. `null` when the file has
   * no recall@k for it, which draws no bar: not reported, never zero. In a
   * comparison, the selected run's.
   */
  failed: number | null;
  /** recall@k as the file has it (0–1), for the tooltip; in a comparison, the selected run's. */
  recall: number | null;
  /** pass@k as the file has it (0–1), for the tooltip; in a comparison, the selected run's. */
  pass: number | null;
  /** Seconds per question, the table's `s/question`, for the tooltip; in a comparison, the selected run's. */
  perQuestion: number | null;
  /**
   * The facet's lowest bar, and any bar that prints the same value: the
   * only bars with a value label. In a comparison, of the selected run's.
   */
  best: boolean;
  /**
   * The bar's color when one run is drawn alone: the six's (`--color-six`)
   * or the others' (`--color-other`). A comparison's bars have no `fill`
   * at all, not even an undefined one: Recharts spreads each data row over
   * the props of every bar drawn from it, so a row's `fill` would paint both
   * runs alike. There each run's `<Bar>` brings its own color.
   */
  fill?: string;
  /** In a comparison, the baseline run's failed share @k; `null` (no bar) when it has none. */
  baseline?: number | null;
  /** In a comparison, which of the two runs measured the config. */
  status?: PairStatus;
}

/** One facet of the chart: an index group the run names, its configs as bars in file order. */
export interface ChartFacet {
  /** The group's key (`contextual`). */
  key: string;
  /** The group's label (`contextual index`), the facet's caption. */
  label: string;
  bars: ChartBar[];
}

/** What a comparison's chart says about its two runs. */
export interface ChartComparison {
  /** The baseline run, as the legend and the tooltips name it: `2026-12-02 21:54 (baseline)`. */
  baseline: string;
  /** The selected run, likewise: `2026-12-03 22:40 (selected)`. */
  selected: string;
  /**
   * The baseline's file has no scores at the chart's k (its `k_values`
   * lack it), so the baseline draws no bars.
   */
  baselineLacksK: boolean;
}

/** A run's failed-retrievals chart at one k, alone or compared with a baseline run. */
export interface ChartModel {
  /** The k the chart is drawn at: the selected run's, in a comparison. */
  k: number;
  /** The run's own k values, in file order, each once: the k control's choices. */
  kValues: number[];
  /**
   * One per index group the run names (`indexes`), in file order; a group
   * with no configs has none. In a comparison, then one per group only the
   * baseline names.
   */
  facets: ChartFacet[];
  /** The value axis' ceiling, in percent: one for every facet (and both runs), so bars compare across them. */
  max: number;
  /** The value axis' ticks, from 0 up to {@link ChartModel.max}. */
  ticks: number[];
  /**
   * Every bar failed 0.0% at this k (in a comparison, in each run that
   * measured its config), so the run can't tell its configs apart.
   */
  allZero: boolean;
  /**
   * Some config is outside the six: one run's chart has two colors, and so
   * a legend. (A comparison's colors are its two runs.)
   */
  others: boolean;
  /**
   * How many questions the run asked (`n_queries`), when its file says; in
   * a comparison, only when both runs asked the same number.
   */
  questions: number | null;
  /**
   * How many chunks it ingested (`chunks_ingested`), when its file says;
   * in a comparison, only when both runs ingested the same number.
   */
  chunks: number | null;
  /** The two runs of a comparison, or `null` for one run alone. */
  comparison: ChartComparison | null;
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

/** One config of a chart or a comparison, by key: its fields in each run that has it. */
interface ConfigPair {
  key: string;
  /** The config in the selected run (the only run, without a comparison), or `null`. */
  selected: Record<string, unknown> | null;
  /** The config in the baseline run, or `null` (always, without a comparison). */
  baseline: Record<string, unknown> | null;
}

/** One index group of a chart or a comparison, and its configs in order. */
interface ConfigGroup {
  key: string;
  label: string;
  pairs: ConfigPair[];
}

/**
 * A run's configs under the index groups the chart facets them by, each
 * paired by key with the `baseline` run's config when there is a baseline.
 *
 * The selected run (`doc`) sets the order: its groups in file order, then
 * any group only the baseline names; in each, its configs in file order,
 * then those only the baseline has. A config both runs have sits where the
 * selected run puts it. A group named twice counts once, by its first
 * entry, and may come out empty. A config that names no listed group is
 * `loose`: a table lists it after the groups, and the chart leaves it out.
 */
function pairConfigs(
  doc: RunDocument,
  baseline?: RunDocument,
): { groups: ConfigGroup[]; loose: ConfigPair[] } {
  const selected = configEntries(doc);
  const base = baseline === undefined ? [] : configEntries(baseline);
  const inBaseline = new Map(base.map(({ key, config }) => [key, config]));
  const inSelected = new Set(selected.map(({ key }) => key));
  // Each config with the group it names: the selected run's say where a
  // config both runs have goes.
  const placed = [
    ...selected.map(({ key, config }) => ({
      index: config.index,
      pair: { key, selected: config, baseline: inBaseline.get(key) ?? null },
    })),
    ...base
      .filter(({ key }) => !inSelected.has(key))
      .map(({ key, config }) => ({
        index: config.index,
        pair: { key, selected: null, baseline: config },
      })),
  ];

  const listed = new Set<string>();
  const groups: ConfigGroup[] = [];
  const indexes = [
    ...indexGroups(doc),
    ...(baseline === undefined ? [] : indexGroups(baseline)),
  ];
  for (const index of indexes) {
    if (listed.has(index.key)) continue;
    listed.add(index.key);
    groups.push({
      key: index.key,
      label: index.label,
      pairs: placed
        .filter((entry) => entry.index === index.key)
        .map((entry) => entry.pair),
    });
  }
  const loose = placed
    .filter(
      (entry) => typeof entry.index !== "string" || !listed.has(entry.index),
    )
    .map((entry) => entry.pair);
  return { groups, loose };
}

/** Which runs measured a pair's config. */
function pairStatus({ selected, baseline }: ConfigPair): PairStatus {
  if (selected === null) return "dropped";
  return baseline === null ? "new" : "both";
}

/**
 * A run's failed-retrievals chart at `k`, from its file alone, or, given a
 * `baseline` run's file, the two runs side by side.
 *
 * One facet per index group the run names (`indexes`), in file order, each
 * with its configs as bars in file order. Labels, groups and membership in
 * the six all come from the file, so the page holds no strategy names. A
 * config that names no listed group is in the table, not the chart. Every
 * facet shares one value axis, so a bar compares across facets as well as
 * within its own.
 *
 * A comparison pairs the two runs' bars by config key, and the selected run
 * (`doc`) sets the order: its groups and configs first, then those only the
 * baseline has. A config in one run only is a single bar, marked `new`
 * (only in the selected run) or `dropped` (only in the baseline). The value
 * axis spans both runs. k stays the selected run's: a baseline without
 * scores at that k draws no bars, and the chart says so
 * ({@link ChartComparison.baselineLacksK}).
 *
 * Whether a run is charted at all is the API's `chartable`, never this
 * function's call: it draws whatever the files hold.
 */
export function chartModel(
  doc: RunDocument,
  k: number,
  baseline?: RunDocument,
): ChartModel {
  const queries = finite(doc.n_queries);
  const chunks = finite(doc.chunks_ingested);
  const comparing = baseline !== undefined;
  const facets: ChartFacet[] = [];
  for (const group of pairConfigs(doc, baseline).groups) {
    const bars = group.pairs.map((pair) =>
      chartBar(pair, k, queries, comparing),
    );
    if (bars.length > 0) {
      facets.push({ key: group.key, label: group.label, bars: markBest(bars) });
    }
  }

  const values = facets.flatMap((facet) => facet.bars.flatMap(measured));
  const highest = Math.max(0, ...values.map((value) => value ?? 0));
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
    allZero: values.length > 0 && values.every((value) => value === 0),
    others: facets.some((facet) => facet.bars.some((bar) => !bar.six)),
    questions:
      baseline === undefined
        ? queries
        : same(queries, finite(baseline.n_queries)),
    chunks:
      baseline === undefined
        ? chunks
        : same(chunks, finite(baseline.chunks_ingested)),
    comparison:
      baseline === undefined
        ? null
        : {
            baseline: runLabel(baseline, "baseline"),
            selected: runLabel(doc, "selected"),
            baselineLacksK: !kValues(baseline).includes(k),
          },
  };
}

/**
 * One config, or a compared pair, as a bar at `k`; {@link markBest} decides
 * `best`. Alone, the bar is colored by membership in the six; compared, it
 * carries no color of its own ({@link ChartBar.fill}) and gains the
 * baseline's failed share and the pair's status.
 */
function chartBar(
  pair: ConfigPair,
  k: number,
  queries: number | null,
  comparing: boolean,
): ChartBar {
  const { key, selected, baseline } = pair;
  const recall = scoreAt(selected?.recall, k);
  const six = (selected ?? baseline)?.six !== false;
  const bar: ChartBar = {
    key,
    label: text(selected?.label) ?? text(baseline?.label) ?? key,
    six,
    failed: failedPercent(recall),
    recall,
    pass: scoreAt(selected?.pass, k),
    perQuestion: selected === null ? null : perQuestion(selected, queries),
    best: false,
  };
  if (!comparing) return { ...bar, fill: six ? SIX_FILL : OTHER_FILL };
  return {
    ...bar,
    baseline: failedPercent(scoreAt(baseline?.recall, k)),
    status: pairStatus(pair),
  };
}

/**
 * The failed shares a bar stands for: its own, or in a comparison each
 * share of a run that measured the config (`null` where that run's file
 * has no number for it).
 */
function measured(bar: ChartBar): (number | null)[] {
  const baseline = bar.baseline ?? null;
  if (bar.status === "dropped") return [baseline];
  if (bar.status === "both") return [baseline, bar.failed];
  return [bar.failed];
}

/** A count both runs share, or `null` when they differ or either lacks it. */
function same(count: number | null, other: number | null): number | null {
  return count !== null && count === other ? count : null;
}

/** A run's save time as its file records it, as the page prints it; `null` when the file has none. */
function savedAt(doc: RunDocument): string | null {
  const timestamp = text(doc.timestamp);
  return timestamp === null ? null : formatRunTime(timestamp);
}

/**
 * A compared run as the chart's legend and tooltips name it: its save time,
 * then its part in the comparison (`2026-12-02 21:54 (baseline)`), or its
 * part alone when the file has no time.
 */
function runLabel(doc: RunDocument, part: "baseline" | "selected"): string {
  const at = savedAt(doc);
  if (at !== null) return `${at} (${part})`;
  return part === "baseline" ? "Baseline" : "Selected";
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

/**
 * The chart's subtitle: what a bar measures, over how many questions, and
 * which way is better. A comparison whose baseline has no scores at the
 * chart's k says why the baseline draws nothing.
 */
export function chartSubtitle(model: ChartModel): string {
  const { k, questions, comparison } = model;
  const over =
    questions === null
      ? ""
      : `, averaged over ${counted(questions, "question")}`;
  const lacking = comparison?.baselineLacksK
    ? ` The baseline run records no recall@${k}, so only the selected run's bars are drawn.`
    : "";
  return `Share of golden chunks missing from each configuration's top ${k}${over} (1 − recall@${k}). Lower is better.${lacking}`;
}

/**
 * What the chart says instead of drawing bars when every config failed
 * 0.0% ({@link ChartModel.allZero}): a run whose corpus is too small to
 * tell the strategies apart, as the fixture corpus's matrix runs are, or
 * two such runs compared.
 */
export function allZeroNotice(model: ChartModel): Notice {
  const configs = model.facets.reduce(
    (sum, facet) => sum + facet.bars.length,
    0,
  );
  const { questions, chunks } = model;
  const sized = questions !== null && chunks !== null;
  if (model.comparison !== null) {
    const size = sized
      ? ` Each asked ${counted(questions, "question")} over ${counted(chunks, "chunk")}.`
      : "";
    return {
      lead: `Every configuration found every golden chunk in its top ${model.k}, in both runs.`,
      body: `Failed retrievals are 0.0% for all ${counted(configs, "config")} across the two runs, so neither can tell the strategies apart.${size}`,
    };
  }
  const size = sized
    ? ` It asked ${counted(questions, "question")} over ${counted(chunks, "chunk")}.`
    : "";
  return {
    lead: `Every configuration found every golden chunk in its top ${model.k}.`,
    body: `Failed retrievals are 0.0% for all ${counted(configs, "config")}, so this run can't tell the strategies apart.${size}`,
  };
}

/**
 * One bar as the chart's description reads it: `semantic 15.7%`, or in a
 * comparison both runs' shares (`semantic: baseline 15.7%, selected
 * 15.7%`), with `new` or `dropped` for a config one run lacks.
 */
export function barSummary(bar: ChartBar): string {
  const baseline = `baseline ${percent(bar.baseline ?? null)}`;
  const selected = `selected ${percent(bar.failed)}`;
  switch (bar.status) {
    case undefined:
      return `${bar.label} ${percent(bar.failed)}`;
    case "new":
      return `${bar.label}: new, ${selected}`;
    case "dropped":
      return `${bar.label}: dropped, ${baseline}`;
    case "both":
      return `${bar.label}: ${baseline}, ${selected}`;
  }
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

// ── Two runs, compared ────────────────────────────────────────────────────

/**
 * The runs `run` can be compared with: the other charted runs of its kind
 * (cookbook with cookbook, matrix with matrix), newest first, as the list
 * has them. None for a run the page doesn't chart.
 */
export function compareCandidates(runs: EvalRun[], run: EvalRun): EvalRun[] {
  if (!run.chartable) return [];
  return runs.filter(
    (entry) =>
      entry.chartable && entry.kind === run.kind && entry.name !== run.name,
  );
}

/**
 * The run the page compares `run` with: the one `?compare=` names, when it
 * is among {@link compareCandidates}; else none. A name that is unknown, of
 * another kind, without a chart, or `run`'s own is ignored.
 */
export function pickCompare(
  runs: EvalRun[],
  run: EvalRun,
  requested: string | null,
): EvalRun | null {
  if (requested === null) return null;
  return (
    compareCandidates(runs, run).find((entry) => entry.name === requested) ??
    null
  );
}

/**
 * What the comparison becomes when the run named `next` is picked: it stays
 * while it is among that run's candidates, and is cleared when it isn't, so
 * a switch never leaves a `?compare=` the page would ignore.
 */
export function keptCompare(
  runs: EvalRun[],
  next: string,
  compare: string | null,
): string | null {
  const run = runs.find((entry) => entry.name === next);
  if (run === undefined) return null;
  return pickCompare(runs, run, compare)?.name ?? null;
}

/** One choice of the "Compare with" select: a run's name, or `null` for no comparison. */
export interface CompareOption {
  value: string | null;
  label: string;
}

/**
 * The "Compare with" select's choices for `run`: "None", then each of its
 * `candidates` as the run picker prints it. With no candidate, the one
 * choice says why there is nothing to pick (`No other charted cookbook
 * runs`).
 */
export function compareOptions(
  run: EvalRun,
  candidates: EvalRun[],
): CompareOption[] {
  if (candidates.length === 0) {
    return [{ value: null, label: `No other charted ${runTag(run)} runs` }];
  }
  return [
    { value: null, label: "None" },
    ...candidates.map((entry) => ({
      value: entry.name,
      label: runOptionLabel(entry),
    })),
  ];
}

/** Two runs' values of one fact, when both record it and they differ; else `null`. */
function differ<T>(baseline: T | null, selected: T | null): [T, T] | null {
  return baseline !== null && selected !== null && baseline !== selected
    ? [baseline, selected]
    : null;
}

/**
 * The line above a comparison whose runs aren't like for like: they
 * measured different corpora, or asked different numbers of questions.
 * Only a fact both runs record counts. `null` when nothing differs.
 */
export function compareNote(run: EvalRun, baseline: EvalRun): string | null {
  const corpora = differ(baseline.corpus, run.corpus);
  const counts = differ(baseline.n_queries, run.n_queries);
  if (corpora !== null && counts !== null) {
    return `The two runs measured different corpora and asked different numbers of questions: ${counted(counts[0], "question")} of ${corpora[0]} in the baseline, ${counts[1]} of ${corpora[1]} in the selected run.`;
  }
  if (corpora !== null) {
    return `The two runs measured different corpora: ${corpora[0]} in the baseline, ${corpora[1]} in the selected run.`;
  }
  if (counts !== null) {
    return `The two runs asked different numbers of questions: ${counts[0]} in the baseline, ${counts[1]} in the selected run.`;
  }
  return null;
}

/** The scores a comparison's table sets side by side, in its column order. */
const SCORES = ["recall", "pass"] as const;

/**
 * Two runs' scores at `k`, side by side: recall@k and pass@k for each
 * config in the baseline, in the selected run (`doc`), and the Δ between
 * them. A comparison's table, the chart's twin, in place of the run's own.
 *
 * Rows pair by config key in the comparison chart's order, each index group
 * a heading over its configs, and configs that name no listed group follow
 * the groups, unindented, as in the run's own table. Δ is selected −
 * baseline, signed, to three decimals. Up is better, so a rise is toned
 * `better` and a fall `worse`, and a Δ that prints as zero reads `+0.000`,
 * untoned. A config in one run only has a dash on the side it is missing
 * from, and `new` or `dropped` in place of each Δ. Configs outside the six
 * are dim, as in the run's own table.
 *
 * The title stays short (`Recall and pass@20, side by side`), so it fits a
 * phone's width; the line under the table names the two runs by their save
 * times, as the chart's legend does.
 */
export function compareTable(
  doc: RunDocument,
  baseline: RunDocument,
  k: number,
): RunTable {
  const { groups, loose } = pairConfigs(doc, baseline);
  const rows: RunRow[] = [];
  for (const group of groups) {
    if (group.pairs.length === 0) continue;
    rows.push({ cells: [group.label], heading: true });
    for (const pair of group.pairs) rows.push(compareRow(pair, k, true));
  }
  for (const pair of loose) rows.push(compareRow(pair, k, false));

  const notes = [
    `${comparedRuns(doc, baseline)}Rows pair the two runs by config key. Δ is selected − baseline, so up is better.`,
  ];
  if (!kValues(baseline).includes(k)) {
    notes.push(
      `The baseline run records no scores at k = ${k}, so its columns are dashes.`,
    );
  }
  return {
    title: `Recall and pass@${k}, side by side`,
    columns: [
      { label: "Configuration" },
      ...SCORES.flatMap((score) => [
        { label: `${score}@${k} baseline`, numeric: true, dim: true },
        { label: `${score}@${k} selected`, numeric: true },
        { label: `Δ ${score}@${k}`, numeric: true },
      ]),
    ],
    rows,
    notes,
  };
}

/** One config's row of {@link compareTable}. */
function compareRow(pair: ConfigPair, k: number, indent: boolean): RunRow {
  const { key, selected, baseline } = pair;
  const status = pairStatus(pair);
  return {
    cells: [
      text(selected?.label) ?? text(baseline?.label) ?? key,
      ...SCORES.flatMap((score) => {
        const before = scoreAt(baseline?.[score], k);
        const after = scoreAt(selected?.[score], k);
        return [fixed(before), fixed(after), deltaCell(after, before, status)];
      }),
    ],
    indent,
    dim: (selected ?? baseline)?.six === false,
  };
}

/**
 * A Δ cell: `after − before`, signed (a minus sign, not a hyphen), to three
 * decimals, and toned by which way the score moved; one that prints as zero
 * is `+0.000`, untoned. A config one run lacks reads `new` or `dropped`,
 * and a score either run has no number for, a dash.
 */
function deltaCell(
  after: number | null,
  before: number | null,
  status: PairStatus,
): string | RunCell {
  if (status !== "both") return status;
  if (after === null || before === null) return DASH;
  const delta = after - before;
  const size = fixed(Math.abs(delta), 3);
  if (Number(size) === 0) return `+${size}`;
  return delta > 0
    ? { text: `+${size}`, tone: "better" }
    : { text: `−${size}`, tone: "worse" };
}

/**
 * Which two runs a comparison's table sets side by side, as the line under
 * it opens: `Baseline 2026-12-02 21:54 → selected 2026-12-03 22:40. `, or
 * nothing when either file has no save time to name it by.
 */
function comparedRuns(doc: RunDocument, baseline: RunDocument): string {
  const before = savedAt(baseline);
  const after = savedAt(doc);
  return before === null || after === null
    ? ""
    : `Baseline ${before} → selected ${after}. `;
}
