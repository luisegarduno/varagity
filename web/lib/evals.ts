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
 * the terminal printed: one builder per eval kind, with the renderer's
 * titles, columns, fallbacks and number formatting, and the lines it
 * prints under each table. A matrix or cookbook run's configs table takes
 * its groups from the run's `indexes` and its labels from each config,
 * and, for files from before the strategy table, raw config keys and a
 * dash for the time. Engines, methods and slices are whatever keys a file
 * holds. The chart reads the same fields, so a strategy added to the table
 * charts under its own label and group with no change here. A comparison
 * pairs two runs' configs by key, so it needs no names either.
 */
import type { EvalRun } from "@/lib/api";

/** The page's route. */
export const EVALS_PATH = "/evals";

/**
 * The kind a run lists under when its file is not a JSON object the API can
 * send (a run caught half-written, or one holding text that isn't UTF-8), so
 * it won't open and is never chartable: the API's
 * `varagity.eval.runs.UNREADABLE_KIND`.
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
 * Whether picking the run named `name` moves the page: whether it is not
 * the run the URL asks for, which is the one `?run=` names, or with none,
 * the default run the page shows (`shown`, from {@link pickRun}). Weighed
 * against the URL, not against `shown`: a `?run=` that names no saved run
 * shows the default in its place, under a notice, and picking that run
 * writes its name over the stale one, which clears the notice.
 */
export function changesRun(
  requested: EvalsParams,
  shown: EvalRun,
  name: string,
): boolean {
  return name !== (requested.run ?? shown.name);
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
 *
 * Give it a listed run's time (`EvalRun.timestamp`), never a file's own
 * `timestamp`. The API lists the time it read in UTC, offset and all, and
 * falls back to the stamp in the run's name when the file's won't do;
 * a file's stamp written without an offset would read here as the
 * browser's local time.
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
  /** A column the CLI prints bold: what each row is about (an engine, a strategy). */
  bold?: boolean;
}

/** One row of a run table. */
export interface RunRow {
  /**
   * One cell per column; a heading row has its label alone. A cell is its
   * text, or a {@link RunCell} when it carries more (a comparison's Δ and
   * its tone, a value the row above already shows).
   */
  cells: (string | RunCell)[];
  /** A group's heading (an index group), over the indented rows below it. */
  heading?: boolean;
  /** A row under a heading. */
  indent?: boolean;
  /** A row the CLI prints dim: a config outside Anthropic's six. */
  dim?: boolean;
  /**
   * The first row of a new section, under a rule: the CLI's
   * `add_section()`, as between a chat run's methods.
   */
  section?: boolean;
}

/** Which way a toned cell reads: a score that rose (`better`) or fell (`worse`). */
export type CellTone = "better" | "worse";

/**
 * A cell that carries more than its text: a comparison's Δ, toned by which
 * way the score moved, or a value the CLI leaves blank.
 */
export interface RunCell {
  text: string;
  tone?: CellTone;
  /**
   * The row above shows the same value, so the CLI leaves this cell blank
   * (a sweep's strategy on its second method, say). The page draws it for
   * screen readers only, so a row read on its own still says what it
   * belongs to.
   */
  repeat?: boolean;
}

/** A cell's text, whether or not it carries a tone. */
export function cellText(cell: string | RunCell): string {
  return typeof cell === "string" ? cell : cell.text;
}

/** A cell's tone, or `undefined` for a plain one. */
export function cellTone(cell: string | RunCell): CellTone | undefined {
  return typeof cell === "string" ? undefined : cell.tone;
}

/** Whether a cell repeats the row above's value, which the CLI leaves blank. */
export function cellRepeat(cell: string | RunCell): boolean {
  return typeof cell !== "string" && cell.repeat === true;
}

/** One table of a run, as the CLI prints it. */
export interface RunTable {
  /** The table's title (the CLI's title for it). */
  title: string;
  columns: RunColumn[];
  rows: RunRow[];
  /** The lines printed under the table, in order. */
  notes: string[];
  /**
   * Drawn closed under its title, to open on demand: the chunker sweep, as
   * in the mockup's state 5.
   */
  collapsed?: boolean;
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

/** A JSON array, or no items for anything else. */
function list(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

/** A JSON array's non-empty strings, in order; anything else is skipped. */
function strings(value: unknown): string[] {
  return list(value).flatMap((item) => {
    const entry = text(item);
    return entry === null ? [] : [entry];
  });
}

/** One entry of a JSON object whose value is an object too: an engine, a method, a slice. */
type Block = [key: string, fields: Record<string, unknown>];

/**
 * A JSON object's entries whose values are objects, in file order (none for
 * anything else): the engines, methods and slices a file holds, whatever
 * their names. An entry that isn't an object is skipped.
 */
function blocks(value: unknown): Block[] {
  return Object.entries(record(value) ?? {}).flatMap(
    ([key, entry]): Block[] => {
      const fields = record(entry);
      return fields === null ? [] : [[key, fields]];
    },
  );
}

/** A count as the CLI's `str()` prints it, or {@link DASH} when there is none. */
function numberText(value: unknown): string {
  const number = finite(value);
  return number === null ? DASH : String(number);
}

/**
 * A cell the CLI prints only on the first row of its group (a method, a
 * strategy, an engine): itself on that row, and a
 * {@link RunCell.repeat | repeat} of itself on each row after it.
 */
function lead(value: string, first: boolean): string | RunCell {
  return first ? value : { text: value, repeat: true };
}

/** How many characters a cut cell keeps: the CLI's `_SNIPPET_CHARS`. */
const SNIPPET_CHARS = 80;

/**
 * A run of Python's whitespace: the characters `str.isspace()` accepts,
 * which `str.split()` splits on. Not JavaScript's `\s`, which leaves out
 * U+001C–U+001F and U+0085 and takes in U+FEFF.
 */
const PYTHON_SPACE =
  /[\t-\r\x1c-\x20\x85\xa0\u{1680}\u{2000}-\u{200a}\u{2028}\u{2029}\u{202f}\u{205f}\u{3000}]+/u;

/**
 * Text as the CLI fits it into one table cell (`_snippet`): its whitespace,
 * by Python's measure ({@link PYTHON_SPACE}), collapsed to single spaces
 * and trimmed, and when it is longer than `limit`, its first `limit` − 1
 * characters and an ellipsis. Counted in code points, as Python counts a
 * string's length.
 */
function snippet(value: string, limit = SNIPPET_CHARS): string {
  const collapsed = value
    .split(PYTHON_SPACE)
    .filter((word) => word !== "")
    .join(" ");
  const characters = Array.from(collapsed);
  return characters.length <= limit
    ? collapsed
    : `${characters.slice(0, limit - 1).join("")}…`;
}

/**
 * A list as the CLI's warnings print it, Python's `str()` of a list of
 * strings: `['ghost-fact', 'docbbb0000000000::4']`. The lists it prints
 * hold strings; anything else in one is written as JSON.
 */
function pythonList(values: unknown[]): string {
  return `[${values.map(pythonString).join(", ")}]`;
}

/**
 * What Python's `repr()` escapes by number: every character
 * `str.isprintable()` rejects, which is Unicode's Other and Separator
 * categories (a lone surrogate included), all but the ASCII space.
 */
const UNPRINTABLE = /[\p{C}\p{Z}]/u;

/** What `repr()` escapes by name. */
const NAMED_ESCAPES = new Map([
  ["\t", "\\t"],
  ["\n", "\\n"],
  ["\r", "\\r"],
]);

/**
 * One item of {@link pythonList}: a string as Python's `repr()` writes it,
 * in single quotes, or in double quotes when it holds a single quote and
 * no double one. A backslash and a clashing quote are escaped with a
 * backslash, a tab and a line break by name, and every other character
 * Python can't print ({@link UNPRINTABLE}) by its code point in lowercase
 * hex: `\xhh` below U+0100, `\uhhhh` below U+10000, `\Uhhhhhhhh` above.
 * So a golden fact that missed for a no-break space shows it, as the
 * terminal does. Which characters are unassigned, and so escaped, follows
 * the browser's Unicode, which can be newer than the CLI's Python: one
 * assigned in between prints as itself here.
 */
function pythonString(value: unknown): string {
  if (typeof value !== "string") return JSON.stringify(value) ?? String(value);
  const quote = value.includes("'") && !value.includes('"') ? '"' : "'";
  // Code point by code point: a lone surrogate is one, as in Python.
  const escaped = Array.from(value, (char) => {
    if (char === "\\" || char === quote) return `\\${char}`;
    const named = NAMED_ESCAPES.get(char);
    if (named !== undefined) return named;
    if (char === " " || !UNPRINTABLE.test(char)) return char;
    const code = char.codePointAt(0) ?? 0;
    const hex = code.toString(16);
    if (code < 0x100) return `\\x${hex.padStart(2, "0")}`;
    if (code < 0x10000) return `\\u${hex.padStart(4, "0")}`;
    return `\\U${hex.padStart(8, "0")}`;
  });
  return `${quote}${escaped.join("")}${quote}`;
}

/** One config of a run: its key in `configs`, and its fields. */
interface ConfigEntry {
  key: string;
  config: Record<string, unknown>;
}

/** The run's configs, in file order; an entry that isn't an object is skipped. */
function configEntries(doc: RunDocument): ConfigEntry[] {
  return blocks(doc.configs).map(([key, config]) => ({ key, config }));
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

// ── What the CLI prints after a configs table ─────────────────────────────

/**
 * The rerank document cap a run measured under, named in the unit it
 * counted (the CLI's `_rerank_cap`): `768-token cap`; `768-character cap`
 * when the reranker's tokenizer could not load; `768-character, then
 * 768-token, cap` when it loaded partway through the run. `null` unless
 * the file records both the cap and its unit, so a line that would name it
 * is left out.
 */
function rerankCap(doc: RunDocument): string | null {
  const cap = finite(doc.rerank_max_doc_tokens);
  const unit = text(doc.rerank_cap_counted_in);
  if (cap === null || unit === null) return null;
  if (unit === "tokens") return `${cap}-token cap`;
  if (unit === "mixed") return `${cap}-character, then ${cap}-token, cap`;
  return `${cap}-character cap`;
}

/**
 * The line a matrix or chat run prints when its rerank cap did not count
 * tokens throughout (the CLI's `_show_rerank_cap_note`): its rerank rows
 * then judged documents cut by characters, for all of the run or part of
 * it, so they don't compare with a token-capped run's. `null` for a run
 * capped in tokens, and for a file from before the cap was recorded.
 */
export function rerankCapNote(doc: RunDocument): string | null {
  const cap = rerankCap(doc);
  if (cap === null || doc.rerank_cap_counted_in === "tokens") return null;
  const why =
    doc.rerank_cap_counted_in === "mixed"
      ? "loaded partway through"
      : "did not load";
  return `Rerank rows measured under the ${cap}: the reranker's tokenizer ${why}`;
}

/**
 * The lines a cookbook run prints under its configs table, in the CLI's
 * order (`_show_cookbook_results`): which LLM wrote the blurbs and how many
 * the run reused and generated; on how many questions each rerank input of
 * the contextual index had the higher recall; and how many rerank
 * documents are over the length cap, with and without their blurbs.
 *
 * Each line is there only when the file has its fields, so a file from
 * before the contextual index has none. The CLI's two rerank-input lines
 * (a lead-in, then the counts indented under it) are one line here.
 */
export function cookbookNotes(doc: RunDocument): string[] {
  const notes: string[] = [];
  const blurbs = record(doc.blurbs);
  if (blurbs !== null) {
    notes.push(
      `Blurbs: ${text(doc.chat_model) ?? DASH} · ${numberText(blurbs.reused)} cached, ${numberText(blurbs.generated)} generated`,
    );
  }
  const input = record(doc.rerank_input);
  if (input !== null) {
    notes.push(
      `Rerank input, contextual hybrid + rerank, recall@${numberText(input.k)} per question: content + blurb better on ${numberText(input.content_and_blurb_better)} · content only better on ${numberText(input.content_only_better)} · the rest tied`,
    );
  }
  const overCap = record(doc.rerank_docs_over_cap);
  const cap = rerankCap(doc);
  if (overCap !== null && cap !== null) {
    const chunks = numberText(record(doc.dataset)?.chunks);
    notes.push(
      `Rerank documents over the ${cap}: content + blurb ${numberText(overCap.content_and_blurb)} of ${chunks} · content only ${numberText(overCap.content_only)} of ${chunks}`,
    );
  }
  return notes;
}

/**
 * A matrix run's chunker sweep as one table, the CLI's
 * `_show_chunker_sweep`: each chunking strategy, in file order, with its
 * chunk count and ingest seconds on its first row, then each method it was
 * measured with (by label, else by raw key) and its recall@k and pass@k at
 * the run's k values. It opens collapsed. Under it, each strategy that left
 * golden facts in no chunk names them: guaranteed misses.
 *
 * @returns The table, or `null` for a run with no sweep (the matrix runs
 *   saved before it).
 */
export function sweepTable(doc: RunDocument): RunTable | null {
  const sweep = blocks(doc.chunker_sweep);
  if (sweep.length === 0) return null;
  const ks = kValues(doc);
  const rows: RunRow[] = [];
  const notes: string[] = [];
  for (const [strategy, data] of sweep) {
    const chunks = numberText(data.chunks);
    const seconds = fixed(finite(data.ingest_seconds), 1);
    blocks(data.configs).forEach(([method, scores], row) => {
      rows.push({
        cells: [
          lead(strategy, row === 0),
          lead(chunks, row === 0),
          lead(seconds, row === 0),
          text(scores.label) ?? method,
          ...ks.map((k) => score(scores.recall, k)),
          ...ks.map((k) => score(scores.pass, k)),
        ],
      });
    });
    const unresolved = list(data.unresolved_facts);
    if (unresolved.length > 0) {
      notes.push(
        `${strategy}: ${unresolved.length} golden fact(s) not found in any chunk (guaranteed misses): ${pythonList(unresolved)}`,
      );
    }
  }
  return {
    title:
      "Chunker sweep — contextual ingest per strategy, fact-anchored golden refs",
    columns: [
      { label: "Strategy", bold: true },
      { label: "Chunks", numeric: true },
      { label: "Ingest s", numeric: true },
      { label: "Method" },
      ...ks.map((k) => ({ label: `recall@${k}`, numeric: true })),
      ...ks.map((k) => ({ label: `pass@${k}`, numeric: true, dim: true })),
    ],
    rows,
    notes,
    collapsed: true,
  };
}

/**
 * What the CLI prints after a matrix or cookbook run's configs table: the
 * lines under it, then the tables that follow it. A matrix run has its
 * rerank-cap line and its chunker sweep, a cookbook run its three notes,
 * each only when the file has its fields; any other kind has nothing.
 *
 * The CLI prints the cap line under the sweep. Here it stays under the
 * configs table it qualifies, since the sweep opens collapsed.
 */
function afterConfigs(doc: RunDocument): {
  notes: string[];
  tables: RunTable[];
} {
  switch (doc.kind) {
    case "retrieval_matrix": {
      const cap = rerankCapNote(doc);
      const sweep = sweepTable(doc);
      return {
        notes: cap === null ? [] : [cap],
        tables: sweep === null ? [] : [sweep],
      };
    }
    case "cookbook_retrieval":
      return { notes: cookbookNotes(doc), tables: [] };
    default:
      return { notes: [], tables: [] };
  }
}

/**
 * A matrix or cookbook run's tables: its configs table with the lines the
 * CLI prints under it, then any table after it (a matrix run's sweep).
 * `null` without a configs table to show.
 */
function scoredTables(doc: RunDocument): RunTable[] | null {
  const configs = configsTable(doc);
  if (configs === null) return null;
  const after = afterConfigs(doc);
  return [
    { ...configs, notes: [...configs.notes, ...after.notes] },
    ...after.tables,
  ];
}

// ── Chat, OCR and graph runs ──────────────────────────────────────────────

/** A chat run's first two slices of turns, by their summary keys, as the CLI labels them. */
const CHAT_SLICES = [
  { key: "all", label: "all turns" },
  { key: "follow_up", label: "follow-ups" },
];

/**
 * A chat-engine run's two tables, the CLI's `_show_chat_results`.
 *
 * "Chat-engine eval — …" sets the engines (the keys of `engines`, in file
 * order) side by side. For each method (`retrieval_configs`), each slice of
 * turns ("all turns", "follow-ups", then each key of the method's
 * `by_kind`, in file order) and each engine, a row holds recall@k and
 * pass@k at the run's k values. A rule parts the methods, a method or slice
 * is printed on its first row only, and a slice an engine has no scores
 * for is no row.
 *
 * "Follow-up turns — best golden rank under '…'" scores every follow-up
 * under `reranked` when the run measured it, else under its first method.
 * Each row is one follow-up of the first engine's conversations: its
 * conversation and kind, its words cut to 48 characters, each engine's
 * best golden rank (a dash when no golden fact made its top k), and what
 * each engine that rewrote the turn searched with, or a dash. Under it:
 * each engine's condense calls, the golden facts no chunk holds, and the
 * rerank-cap line.
 *
 * @returns The two tables, or `null` for a file with no engine or no
 *   method to show.
 */
export function chatTables(doc: RunDocument): RunTable[] | null {
  const engines = blocks(doc.engines);
  const methods = strings(doc.retrieval_configs);
  if (engines.length === 0 || methods.length === 0) return null;
  return [
    chatSummary(doc, engines, methods),
    chatFollowUps(doc, engines, methods),
  ];
}

/** The first of {@link chatTables}: each method's slices, engine by engine. */
function chatSummary(
  doc: RunDocument,
  engines: Block[],
  methods: string[],
): RunTable {
  const ks = kValues(doc);
  const rows: RunRow[] = [];
  for (const method of methods) {
    const summaries = engines.map(
      ([engine, data]) =>
        [engine, record(record(data.summary)?.[method])] as const,
    );
    // Every kind any engine has scores for, first seen first; each engine
    // ran the same fixtures, so in practice their kinds agree.
    const kinds = [
      ...new Set(
        summaries.flatMap(([, summary]) =>
          Object.keys(record(summary?.by_kind) ?? {}),
        ),
      ),
    ];
    const slices = [
      ...CHAT_SLICES.map(({ key, label }) => ({
        label,
        scores: (summary: Record<string, unknown> | null) =>
          record(summary?.[key]),
      })),
      ...kinds.map((kind) => ({
        label: kind,
        scores: (summary: Record<string, unknown> | null) =>
          record(record(summary?.by_kind)?.[kind]),
      })),
    ];
    let methodShown = false;
    for (const slice of slices) {
      let sliceShown = false;
      for (const [engine, summary] of summaries) {
        const scores = slice.scores(summary);
        if (scores === null) continue;
        rows.push({
          cells: [
            lead(method, !methodShown),
            lead(slice.label, !sliceShown),
            engine,
            ...ks.map((k) => score(scores.recall, k)),
            ...ks.map((k) => score(scores.pass, k)),
          ],
          // The CLI's rule between two methods.
          ...(!methodShown && rows.length > 0 ? { section: true } : {}),
        });
        methodShown = true;
        sliceShown = true;
      }
    }
  }
  return {
    title: `Chat-engine eval — ${numberText(doc.n_conversations)} conversations, ${numberText(doc.n_turns)} turns (${numberText(doc.n_follow_up_turns)} follow-ups), ${numberText(doc.chunks_ingested)} chunks`,
    columns: [
      { label: "Method", bold: true },
      { label: "Turns" },
      { label: "Engine", bold: true },
      ...ks.map((k) => ({ label: `recall@${k}`, numeric: true })),
      ...ks.map((k) => ({ label: `pass@${k}`, numeric: true, dim: true })),
    ],
    rows,
    notes: [],
  };
}

/** The second of {@link chatTables}: every follow-up, and the lines under it. */
function chatFollowUps(
  doc: RunDocument,
  engines: Block[],
  methods: string[],
): RunTable {
  const method = methods.includes("reranked") ? "reranked" : methods[0];
  // Every engine ran the same fixtures, so a turn sits at the same place in
  // each engine's conversations; the first engine's say which turns there are.
  const conversations = engines.map(([, data]) => list(data.conversations));
  const rows: RunRow[] = [];
  conversations[0].forEach((entry, position) => {
    const conversation = record(entry);
    list(conversation?.turns).forEach((step, index) => {
      const turn = record(step);
      if (turn === null || turn.turn === 0) return;
      // The same turn as each engine saved it.
      const saved = engines.map(([engine], at) => {
        const own = record(conversations[at][position]);
        return [engine, record(list(own?.turns)[index])] as const;
      });
      const rewrites = saved.flatMap(([engine, run]) =>
        run?.condensed === true ? [[engine, run.search_query] as const] : [],
      );
      const searched = rewrites
        .map(([engine, query]) => {
          const words = typeof query === "string" ? snippet(query) : DASH;
          return rewrites.length === 1 ? words : `${engine}: ${words}`;
        })
        .join("\n");
      rows.push({
        cells: [
          text(conversation?.name) ?? DASH,
          text(turn.kind) ?? DASH,
          typeof turn.query === "string" ? snippet(turn.query, 48) : DASH,
          ...saved.map(([, run]) => bestRank(run, method)),
          searched || DASH,
        ],
      });
    });
  });
  return {
    title: `Follow-up turns — best golden rank under '${method}'`,
    columns: [
      { label: "Conversation", bold: true },
      { label: "Kind", dim: true },
      { label: "Follow-up" },
      ...engines.map(([engine]) => ({ label: engine, numeric: true })),
      { label: "Searched with" },
    ],
    rows,
    notes: chatNotes(doc, engines),
  };
}

/**
 * A turn's best golden rank under `method`, as the CLI prints it: the
 * lowest rank at which any of its golden facts was found, or a dash when
 * none made the top k.
 */
function bestRank(
  turn: Record<string, unknown> | null,
  method: string,
): string {
  const scored = record(record(turn?.methods)?.[method]);
  const ranks = Object.values(record(scored?.golden_ranks) ?? {}).flatMap(
    (rank) => {
      const found = finite(rank);
      return found === null ? [] : [found];
    },
  );
  return ranks.length === 0 ? DASH : String(Math.min(...ranks));
}

/**
 * The lines under a chat run's follow-up table, in the CLI's order: what
 * each engine's condenser did (an engine whose file has no `condense`
 * block has no line), the golden facts no chunk holds, and the rerank-cap
 * line.
 */
function chatNotes(doc: RunDocument, engines: Block[]): string[] {
  const notes: string[] = [];
  for (const [engine, data] of engines) {
    const condense = record(data.condense);
    if (condense === null) continue;
    const calls = finite(condense.calls);
    notes.push(
      calls
        ? `${engine}: ${calls} condense call(s), mean ${fixed(finite(condense.mean_latency_s))} s, max ${fixed(finite(condense.max_latency_s))} s`
        : `${engine}: no condense calls`,
    );
  }
  const unresolved = list(doc.unresolved_facts);
  if (unresolved.length > 0) {
    notes.push(
      `${unresolved.length} golden fact(s) not found in any chunk (guaranteed misses): ${pythonList(unresolved)}`,
    );
  }
  const cap = rerankCapNote(doc);
  if (cap !== null) notes.push(cap);
  return notes;
}

/**
 * An OCR benchmark's two tables, the CLI's `_show_ocr_results`.
 *
 * "OCR intrinsic quality — …" has each engine's CER and WER against the
 * fixtures' ground truth, to four decimals, and its pages per second.
 * "OCR retrieval impact — …" has each engine's recall@k per method at the
 * run's k values, engine by engine. Under it, each engine whose chunk
 * boundaries left golden refs unresolvable names them: the CLI prints that
 * line between the two tables, while it builds the second.
 *
 * @returns The two tables, or `null` for a file with no engine to show.
 */
export function ocrTables(doc: RunDocument): RunTable[] | null {
  const engines = blocks(doc.engines);
  if (engines.length === 0) return null;
  const ks = kValues(doc);
  // A list of fixture names, or (as the saved runs have it) an object keyed
  // by name; anything else is a count the file doesn't hold.
  const listed = record(doc.fixtures);
  let fixtures = DASH;
  if (Array.isArray(doc.fixtures)) fixtures = String(doc.fixtures.length);
  else if (listed !== null) fixtures = String(Object.keys(listed).length);

  const retrievalRows: RunRow[] = [];
  const notes: string[] = [];
  for (const [engine, data] of engines) {
    const retrieval = record(data.retrieval);
    for (const [method, scores] of blocks(retrieval?.methods)) {
      retrievalRows.push({
        cells: [engine, method, ...ks.map((k) => score(scores.recall, k))],
      });
    }
    const unresolvable = list(retrieval?.unresolvable_golden_refs);
    if (unresolvable.length > 0) {
      notes.push(
        `${engine}: ${unresolvable.length} golden ref(s) unresolvable under this engine's chunk boundaries (counted as misses): ${pythonList(unresolvable)}`,
      );
    }
  }

  return [
    {
      title: `OCR intrinsic quality — ${fixtures} fixture PDFs (normalized CER/WER vs ground truth)`,
      columns: [
        { label: "Engine", bold: true },
        { label: "CER", numeric: true },
        { label: "WER", numeric: true },
        { label: "Pages/s", numeric: true },
      ],
      rows: engines.map(([engine, data]) => {
        const overall = record(record(data.intrinsic)?.overall);
        return {
          cells: [
            engine,
            fixed(finite(overall?.cer), 4),
            fixed(finite(overall?.wer), 4),
            fixed(finite(overall?.pages_per_sec), 3),
          ],
        };
      }),
      notes: [],
    },
    {
      title: `OCR retrieval impact — ${numberText(doc.n_scanned_queries)} scanned-doc queries (non-contextual ingest per engine)`,
      columns: [
        { label: "Engine", bold: true },
        { label: "Method" },
        ...ks.map((k) => ({ label: `recall@${k}`, numeric: true })),
      ],
      rows: retrievalRows,
      notes,
    },
  ];
}

/** A graph build's counts, in the order its E/R/C column joins them. */
const GRAPH_STATS = ["entities", "relations", "communities"];

/**
 * A graph bake-off's two tables, the CLI's `_show_graph_results`.
 *
 * "GraphRAG bake-off — …" has one row per engine the file holds (the old
 * runs' `cognee` and `graphiti` included): its version, how long its index
 * took, its entity/relation/community counts, how long the incremental
 * re-index took, its fact and provenance recall, its mean seconds per
 * question, and its failures (indexing failures plus questions that
 * raised). A build the run skipped (`--skip-build`), or a number the
 * engine doesn't report, is a dash: not reported, never zero. "By question
 * kind — …" has the same scores per kind of question, engine by engine.
 *
 * Under them: each engine that surfaced no provenance, failed to index or
 * had questions raise, then the cap on the corpus (`--message-target`,
 * which files from before the cap don't record) and whether the run reused
 * its graphs.
 *
 * @returns The two tables, or `null` for a file with no engine to show.
 */
export function graphTables(doc: RunDocument): RunTable[] | null {
  const engines = blocks(doc.engines);
  if (engines.length === 0) return null;
  const corpus = record(doc.corpus);
  const versions = record(doc.engine_versions);
  return [
    {
      title: `GraphRAG bake-off — ${text(doc.profile) ?? DASH} corpus, ${numberText(corpus?.messages)} messages in ${numberText(corpus?.threads)} threads, ${numberText(doc.n_queries)} golden queries`,
      columns: [
        { label: "Engine", bold: true },
        { label: "Version", dim: true },
        { label: "Index s", numeric: true },
        { label: "E/R/C", numeric: true, dim: true },
        { label: "Δ index s", numeric: true },
        { label: "Fact recall", numeric: true },
        { label: "Provenance", numeric: true },
        { label: "Query s", numeric: true },
        { label: "Fail", numeric: true, dim: true },
      ],
      rows: engines.map(([engine, data]) => {
        const build = record(data.build);
        const summary = record(data.summary);
        const stats = record(build?.stats);
        const failed =
          list(build?.failures).length + (finite(summary?.errors) ?? 0);
        return {
          cells: [
            engine,
            text(versions?.[engine]) ?? DASH,
            fixed(finite(build?.wall_clock_s), 1),
            GRAPH_STATS.map((key) => numberText(stats?.[key])).join("/"),
            fixed(finite(record(data.incremental)?.wall_clock_s), 1),
            fixed(finite(summary?.fact_recall)),
            fixed(finite(summary?.provenance_recall)),
            fixed(finite(summary?.mean_latency_s), 1),
            String(failed),
          ],
        };
      }),
      notes: [],
    },
    {
      title: "By question kind — the shapes the bake-off discriminates on",
      columns: [
        { label: "Engine", bold: true },
        { label: "Kind" },
        { label: "Queries", numeric: true, dim: true },
        { label: "Fact recall", numeric: true },
        { label: "Provenance", numeric: true },
        { label: "Query s", numeric: true, dim: true },
      ],
      rows: engines.flatMap(([engine, data]) =>
        blocks(data.by_kind).map(([kind, scores], row) => ({
          cells: [
            lead(engine, row === 0),
            kind,
            numberText(scores.n_queries),
            fixed(finite(scores.fact_recall)),
            fixed(finite(scores.provenance_recall)),
            fixed(finite(scores.mean_latency_s), 1),
          ],
        })),
      ),
      notes: graphNotes(doc, engines),
    },
  ];
}

/** The lines under a graph run's tables, in the CLI's order. */
function graphNotes(doc: RunDocument, engines: Block[]): string[] {
  const notes: string[] = [];
  for (const [engine, data] of engines) {
    const summary = record(data.summary);
    // Zero questions with provenance, or a null count: either way, none.
    const reported = summary?.n_provenance_reported;
    if (reported === 0 || reported === null) {
      notes.push(
        `${engine}: surfaced no message provenance on any question — reported as null, not zero`,
      );
    }
    const failures = list(record(data.build)?.failures);
    if (failures.length > 0) {
      const first =
        typeof failures[0] === "string"
          ? failures[0]
          : JSON.stringify(failures[0]);
      notes.push(
        `${engine}: ${failures.length} indexing failure(s), first: ${snippet(first)}`,
      );
    }
    const errors = finite(summary?.errors);
    if (errors) notes.push(`${engine}: ${errors} query(ies) raised`);
  }
  const target = finite(doc.message_target);
  if (target !== null) {
    notes.push(
      `--message-target ${target}: a capped slice of the ${text(doc.profile) ?? DASH} corpus ('${text(doc.corpus_stem) ?? DASH}'), comparable only to runs over the same corpus`,
    );
  }
  if (doc.skip_build === true) {
    notes.push("--skip-build: reused each engine's existing graph");
  }
  return notes;
}

// ── Which tables a run opens as ───────────────────────────────────────────

/**
 * The kinds scored per config, which open as the configs table: matrix and
 * cookbook runs, the kinds the page charts (the API's `CHART_KINDS`).
 */
const SCORED_KINDS: ReadonlySet<unknown> = new Set([
  "retrieval_matrix",
  "cookbook_retrieval",
]);

/**
 * The tables the CLI prints for a run, rebuilt from its file by the
 * builder for its `kind`: a matrix or cookbook run's configs table and
 * what follows it, or a chat, OCR or graph run's own tables. `null` for a
 * kind the page has never seen, and for a file of a known kind that holds
 * nothing those tables read; either opens as its top-level fields.
 * {@link chartNotice} reads this too, so the notice names whichever of the
 * two the page shows.
 */
function cliTables(doc: RunDocument): RunTable[] | null {
  if (SCORED_KINDS.has(doc.kind)) return scoredTables(doc);
  switch (doc.kind) {
    case "chat_eval":
      return chatTables(doc);
    case "ocr_benchmark":
      return ocrTables(doc);
    case "graph_eval":
      return graphTables(doc);
    default:
      return null;
  }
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
 * run of rows outside any heading on its own. A row that opens a section
 * ({@link RunRow.section}, the CLI's rule) starts one too.
 */
export function tableSections(rows: RunRow[]): RunRow[][] {
  const sections: RunRow[][] = [];
  let open: RunRow[] | null = null;
  let headed = false;
  for (const row of rows) {
    if (
      open === null ||
      row.heading ||
      row.section ||
      (headed && !row.indent)
    ) {
      open = [];
      sections.push(open);
      headed = row.heading === true;
    }
    open.push(row);
  }
  return sections;
}

// ── What only a run's file knows about it ─────────────────────────────────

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

/**
 * Two runs compared, as the page has them: each as the run list has it,
 * and the baseline's file (the selected run's file is the `doc` a
 * comparison is built for). The listed runs name the two in the chart's
 * legend and tooltips and in the line under the comparison's table, by the
 * time the API lists for each (`EvalRun.timestamp`), so a run reads the
 * same there as in its badge and the picker.
 */
export interface ComparedRuns {
  /** The picked run, as listed. */
  selected: EvalRun;
  /** The run it is compared with, as listed. */
  baseline: EvalRun;
  /** The baseline run's file. */
  baselineDoc: RunDocument;
}

/** What a comparison's chart says about its two runs. */
export interface ChartComparison {
  /**
   * The baseline run, as the legend and the tooltips name it, by its
   * listed save time: `2026-12-02 21:54 (baseline)`.
   */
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
 * A run's failed-retrievals chart at `k`, from its file alone, or, given
 * the run it is compared with (`compared`), the two runs side by side.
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
 * ({@link ChartComparison.baselineLacksK}). The legend and the tooltips
 * name each run by the save time the run list gives it
 * ({@link ComparedRuns}), never by its file's.
 *
 * Whether a run is charted at all is the API's `chartable`, never this
 * function's call: it draws whatever the files hold.
 */
export function chartModel(
  doc: RunDocument,
  k: number,
  compared?: ComparedRuns,
): ChartModel {
  const baseline = compared?.baselineDoc;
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
      compared === undefined
        ? null
        : {
            baseline: runLabel(compared.baseline, "baseline"),
            selected: runLabel(compared.selected, "selected"),
            baselineLacksK: !kValues(compared.baselineDoc).includes(k),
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

/**
 * A compared run as the chart's legend and tooltips name it: its save time
 * as the run list has it, then its part in the comparison
 * (`2026-12-02 21:54 (baseline)`).
 */
function runLabel(run: EvalRun, part: "baseline" | "selected"): string {
  return `${formatRunTime(run.timestamp)} (${part})`;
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
 * A matrix or cookbook run whose file records no k values has no recall@k
 * to draw. The API never calls one `chartable` (its `is_chartable` reads k
 * values as {@link kValues} does), but a run it listed as chartable gets
 * the same notice should its file, when opened, record none: one edited
 * by hand between the two reads. A matrix or cookbook run the page shows
 * as its configs table without a chart was saved before the strategy
 * table. Any other run's notice says its kind has no chart. That one and
 * the k values' also say what the tables below are, from the same
 * {@link cliTables} that {@link runTables} draws them by: the CLI's tables
 * for a kind the page rebuilds them for, and the file's top-level fields
 * for a kind it has never seen or a file they can't be built from, such as
 * a matrix or cookbook run with no k values. The sentence therefore
 * changes with the tables, and needs no edit of its own.
 */
export function chartNotice(run: EvalRun, doc: RunDocument): Notice | null {
  if (
    kValues(doc).length === 0 &&
    (run.chartable || SCORED_KINDS.has(doc.kind))
  ) {
    return {
      lead: "No chart for this run.",
      body: `Its file records no k values, so there is no recall@k to draw. ${shownTables(doc)}`,
    };
  }
  if (run.chartable) return null;
  if (SCORED_KINDS.has(doc.kind) && configsTable(doc) !== null) {
    return {
      lead: "No chart for this run.",
      body: "It was saved before the strategy table, so its configs carry no label or index group. Showing the table, keyed by raw config key.",
    };
  }
  return {
    lead: `${runTag(run)} runs have no chart.`,
    body: shownTables(doc),
  };
}

/** What a notice says the tables under it are: whichever {@link runTables} draws. */
function shownTables(doc: RunDocument): string {
  return cliTables(doc) === null
    ? "Showing this run's top-level fields."
    : "Showing the tables the CLI prints for this kind.";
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

/**
 * Whether picking `name` to compare with (`null` for none) moves the page:
 * whether it is not the run `?compare=` names. Weighed against the URL,
 * not against the comparison shown: a `?compare=` that names no candidate
 * is ignored ({@link pickCompare}), so "None" shows, and picking it clears
 * the stale name.
 */
export function changesCompare(
  requested: EvalsParams,
  name: string | null,
): boolean {
  return name !== requested.compare;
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
 * config in the baseline (`compared`), in the selected run (`doc`), and
 * the Δ between them. A comparison's table, the chart's twin, in place of
 * the run's own.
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
 * phone's width; the line under the table names the two runs by the save
 * times the run list gives them, as the chart's legend does.
 */
export function compareTable(
  doc: RunDocument,
  compared: ComparedRuns,
  k: number,
): RunTable {
  const baseline = compared.baselineDoc;
  const { groups, loose } = pairConfigs(doc, baseline);
  const rows: RunRow[] = [];
  for (const group of groups) {
    if (group.pairs.length === 0) continue;
    rows.push({ cells: [group.label], heading: true });
    for (const pair of group.pairs) rows.push(compareRow(pair, k, true));
  }
  for (const pair of loose) rows.push(compareRow(pair, k, false));

  const notes = [
    `${comparedTimes(compared)}Rows pair the two runs by config key. Δ is selected − baseline, so up is better.`,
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

/**
 * What a comparison shows in place of the selected run's (`doc`) tables:
 * {@link compareTable}, with the lines the CLI prints under the run's own
 * configs table after the comparison's own line, then the tables that
 * follow it, so a matrix run's chunker sweep stays under the comparison.
 * Both are the selected run's: the baseline (`compared`) adds only its
 * scores, and its name in the comparison's own line.
 */
export function comparisonTables(
  doc: RunDocument,
  compared: ComparedRuns,
  k: number,
): RunTable[] {
  const table = compareTable(doc, compared, k);
  const after = afterConfigs(doc);
  return [
    { ...table, notes: [...table.notes, ...after.notes] },
    ...after.tables,
  ];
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
 * it opens: `Baseline 2026-12-02 21:54 → selected 2026-12-03 22:40. `, by
 * the save times the run list gives them, as the chart's legend names them.
 */
function comparedTimes({ selected, baseline }: ComparedRuns): string {
  return `Baseline ${formatRunTime(baseline.timestamp)} → selected ${formatRunTime(selected.timestamp)}. `;
}
