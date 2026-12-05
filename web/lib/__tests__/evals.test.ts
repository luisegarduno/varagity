import { describe, expect, it } from "vitest";

import type { EvalRun } from "@/lib/api";
import {
  allZeroNotice,
  axisTick,
  chartModel,
  chartNotice,
  chartSubtitle,
  configsTable,
  DASH,
  docBadges,
  EVALS_PATH,
  evalsHref,
  fixed,
  formatRunTime,
  percent,
  pickK,
  pickRun,
  readEvalsParams,
  runBadges,
  runOptionLabel,
  runTables,
  runTag,
  tableSections,
  type ChartBar,
  type ChartModel,
  type RunDocument,
  type RunRow,
  type RunTable,
} from "@/lib/evals";

/** A run as `GET /api/evals` lists it; unset facts read as unrecorded. */
function run(partial: Partial<EvalRun> & Pick<EvalRun, "name">): EvalRun {
  return {
    kind: "retrieval_matrix",
    timestamp: "2026-12-03T22:40:04.430108Z",
    corpus: null,
    n_queries: null,
    chartable: false,
    size_bytes: 1024,
    ...partial,
  };
}

// Three of the real runs, newest first as the API lists them.
const COOKBOOK = run({
  name: "20261203T224004Z-cookbook",
  kind: "cookbook_retrieval",
  timestamp: "2026-12-03T22:40:04.430108Z",
  corpus: "anthropics/claude-cookbooks@ed9b068",
  n_queries: 248,
  chartable: true,
});
const GRAPH = run({
  name: "20260803T142803Z-graph",
  kind: "graph_eval",
  timestamp: "2026-08-03T14:28:03.290972Z",
  corpus: "full",
  n_queries: 17,
});
const OLD_MATRIX = run({
  name: "20260723T142318Z-matrix",
  kind: "retrieval_matrix",
  timestamp: "2026-07-23T14:23:18.735122Z",
  corpus: "tests/fixtures/corpus",
  n_queries: 20,
});
const UNREADABLE = run({
  name: "20261203T230000Z-cookbook",
  kind: "unreadable",
  timestamp: "2026-12-03T23:00:00Z",
});

describe("readEvalsParams", () => {
  it("reads the picked run", () => {
    const search = new URLSearchParams("run=20261203T224004Z-cookbook");
    expect(readEvalsParams(search)).toEqual({ run: COOKBOOK.name, k: null });
  });

  it("reads an absent or empty run as no pick", () => {
    expect(readEvalsParams(new URLSearchParams(""))).toEqual({
      run: null,
      k: null,
    });
    expect(readEvalsParams(new URLSearchParams("run="))).toEqual({
      run: null,
      k: null,
    });
  });

  it("keeps a name it does not know, for pickRun to judge", () => {
    expect(readEvalsParams(new URLSearchParams("run=nope"))).toEqual({
      run: "nope",
      k: null,
    });
  });

  it("ignores parameters it has no use for", () => {
    const search = new URLSearchParams("tab=graph&run=x");
    expect(readEvalsParams(search)).toEqual({ run: "x", k: null });
  });

  it("reads the chart's k, with or without a run", () => {
    expect(readEvalsParams(new URLSearchParams("run=x&k=5"))).toEqual({
      run: "x",
      k: 5,
    });
    expect(readEvalsParams(new URLSearchParams("k=20"))).toEqual({
      run: null,
      k: 20,
    });
    // A k the run doesn't have is still read: whether it applies is pickK's call.
    expect(readEvalsParams(new URLSearchParams("k=7")).k).toBe(7);
  });

  it("reads a k that is not a whole number above zero, in digits, as none", () => {
    // `+` and `%20` decode to spaces; the last is past a safe integer.
    for (const k of [
      "",
      "0",
      "-5",
      "2.5",
      "20.0",
      "1e1",
      "0x14",
      "abc",
      "+5",
      "%205",
      "5%20",
      "99999999999999999999",
    ]) {
      expect(readEvalsParams(new URLSearchParams(`k=${k}`)).k, k).toBeNull();
    }
  });
});

describe("evalsHref", () => {
  it("is the bare route with nothing picked", () => {
    expect(evalsHref({ run: null, k: null })).toBe(EVALS_PATH);
    expect(evalsHref({ run: "", k: null })).toBe("/evals");
  });

  it("names the picked run", () => {
    expect(evalsHref({ run: COOKBOOK.name, k: null })).toBe(
      "/evals?run=20261203T224004Z-cookbook",
    );
  });

  it("writes the chart's k after the run", () => {
    expect(evalsHref({ run: COOKBOOK.name, k: 5 })).toBe(
      "/evals?run=20261203T224004Z-cookbook&k=5",
    );
    expect(evalsHref({ run: null, k: 20 })).toBe("/evals?k=20");
  });

  it("round-trips through readEvalsParams, odd characters included", () => {
    for (const name of [COOKBOOK.name, "a b&c=d/e?f#g", "nope"]) {
      for (const k of [null, 5, 20]) {
        const href = evalsHref({ run: name, k });
        const search = new URL(href, "http://web").searchParams;
        expect(readEvalsParams(search)).toEqual({ run: name, k });
      }
    }
    const bare = new URL(evalsHref({ run: null, k: null }), "http://web")
      .searchParams;
    expect(readEvalsParams(bare)).toEqual({ run: null, k: null });
  });
});

describe("pickRun", () => {
  const RUNS = [COOKBOOK, GRAPH, OLD_MATRIX];

  it("returns the requested run when the list has it", () => {
    expect(pickRun(RUNS, GRAPH.name)).toBe(GRAPH);
    expect(pickRun(RUNS, OLD_MATRIX.name)).toBe(OLD_MATRIX);
  });

  it("defaults to the newest chartable run", () => {
    // The graph run is newer than the cookbook run, but has no chart.
    const newestIsGraph = [GRAPH, COOKBOOK, OLD_MATRIX];
    expect(pickRun(newestIsGraph, null)).toBe(COOKBOOK);
    expect(pickRun(RUNS, null)).toBe(COOKBOOK);
  });

  it("defaults to the newest run when none is chartable", () => {
    expect(pickRun([GRAPH, OLD_MATRIX], null)).toBe(GRAPH);
  });

  it("shows the default for a name the list doesn't have", () => {
    expect(pickRun(RUNS, "nope")).toBe(COOKBOOK);
    expect(pickRun([GRAPH, OLD_MATRIX], "nope")).toBe(GRAPH);
  });

  it("picks nothing when nothing is saved", () => {
    expect(pickRun([], null)).toBeNull();
    expect(pickRun([], COOKBOOK.name)).toBeNull();
  });
});

describe("runTag", () => {
  it("is the tag after the stamp in the file name", () => {
    expect(runTag(COOKBOOK)).toBe("cookbook");
    expect(runTag(GRAPH)).toBe("graph");
    expect(runTag(run({ name: "20260711T172924Z-ocr" }))).toBe("ocr");
  });

  it("falls back to the whole name when there is no tag", () => {
    expect(runTag(run({ name: "latest" }))).toBe("latest");
  });
});

describe("formatRunTime", () => {
  it("prints UTC to the minute", () => {
    expect(formatRunTime("2026-12-03T22:40:04.430108Z")).toBe("2026-12-03 22:40");
    expect(formatRunTime("2026-07-11T17:29:24Z")).toBe("2026-07-11 17:29");
  });

  it("converts an offset to UTC", () => {
    expect(formatRunTime("2026-12-03T17:40:04-05:00")).toBe("2026-12-03 22:40");
  });

  it("shows a timestamp that won't parse as it came", () => {
    expect(formatRunTime("yesterday")).toBe("yesterday");
  });
});

describe("runBadges", () => {
  it("says what a charted run is: kind, corpus, questions, time, chart", () => {
    expect(runBadges(COOKBOOK)).toEqual([
      "cookbook_retrieval",
      "anthropics/claude-cookbooks@ed9b068",
      "248 questions",
      "2026-12-03 22:40 UTC",
      "chart",
    ]);
  });

  it("marks a run the page shows as tables", () => {
    expect(runBadges(GRAPH)).toEqual([
      "graph_eval",
      "full",
      "17 questions",
      "2026-08-03 14:28 UTC",
      "table only",
    ]);
  });

  it("leaves out what the file doesn't record", () => {
    const old = run({ name: "20260727T064146Z-graph", kind: "graph_eval" });
    expect(runBadges(old)).toEqual([
      "graph_eval",
      "2026-12-03 22:40 UTC",
      "table only",
    ]);
  });

  it("counts one question in the singular", () => {
    expect(runBadges(run({ name: "x-chat", n_queries: 1 }))).toContain(
      "1 question",
    );
    expect(runBadges(run({ name: "x-chat", n_queries: 0 }))).toContain(
      "0 questions",
    );
  });

  it("gives an unreadable run no chart badge", () => {
    expect(runBadges(UNREADABLE)).toEqual([
      "unreadable",
      "2026-12-03 23:00 UTC",
    ]);
  });
});

describe("runOptionLabel", () => {
  it("is time, tag and question count for a charted run", () => {
    expect(runOptionLabel(COOKBOOK)).toBe("2026-12-03 22:40 · cookbook · 248 q");
  });

  it("marks a table-only run", () => {
    expect(runOptionLabel(OLD_MATRIX)).toBe(
      "2026-07-23 14:23 · matrix · 20 q · table",
    );
  });

  it("marks an unreadable run, which has no count", () => {
    expect(runOptionLabel(UNREADABLE)).toBe(
      "2026-12-03 23:00 · cookbook · unreadable",
    );
  });
});

// ── A run's file, as its tables ───────────────────────────────────────────

/** A score block as the files key it: by k, as a string. */
function at(at5: number, at10: number, at20: number) {
  return { "5": at5, "10": at10, "20": at20 };
}

/**
 * The newest cookbook run's file, cut to what the tables and the badges
 * read. Its scores are the saved ones, so the expected cells below are
 * what the CLI printed for it (`_show_cookbook_results`).
 */
const COOKBOOK_DOC: RunDocument = {
  kind: "cookbook_retrieval",
  timestamp: "2026-12-03T22:40:04.430108+00:00",
  n_queries: 248,
  k_values: [5, 10, 20],
  embedding_model: "infloat/multilingual-e5-large-instruct",
  rerank_model: "BAAI/bge-reranker-v2-m3",
  chunks_ingested: 737,
  indexes: [
    { key: "noncontextual", label: "non-contextual index" },
    { key: "contextual", label: "contextual index" },
  ],
  configs: {
    semantic_noncontextual: {
      label: "semantic",
      index: "noncontextual",
      six: true,
      seconds: 11.07,
      recall: at(0.6996447772657451, 0.7791858678955453, 0.8425979262672812),
      pass: at(0.6693548387096774, 0.7419354838709677, 0.8064516129032258),
    },
    hybrid_noncontextual: {
      label: "hybrid",
      index: "noncontextual",
      six: true,
      seconds: 15.4,
      recall: at(0.7433275729646699, 0.816820276497696, 0.8933371735791092),
      pass: at(0.7096774193548387, 0.782258064516129, 0.8588709677419355),
    },
    hybrid_rerank_noncontextual: {
      label: "hybrid + rerank",
      index: "noncontextual",
      six: true,
      seconds: 286.72,
      recall: at(0.8708717357910908, 0.8991455453149003, 0.9086981566820278),
      pass: at(0.842741935483871, 0.8629032258064516, 0.8709677419354839),
    },
    semantic_contextual: {
      label: "semantic",
      index: "contextual",
      six: true,
      seconds: 11.87,
      recall: at(0.7717933947772658, 0.8274769585253458, 0.8871927803379417),
      pass: at(0.7379032258064516, 0.7983870967741935, 0.8629032258064516),
    },
    bm25_contextual: {
      label: "BM25",
      index: "contextual",
      six: false,
      seconds: 1.04,
      recall: at(0.7552803379416282, 0.8460061443932411, 0.8908410138248849),
      pass: at(0.7258064516129032, 0.8185483870967742, 0.8629032258064516),
    },
    hybrid_contextual: {
      label: "hybrid",
      index: "contextual",
      six: true,
      seconds: 17.67,
      recall: at(0.8164842549923196, 0.8722638248847927, 0.9345718125960062),
      pass: at(0.782258064516129, 0.842741935483871, 0.9112903225806451),
    },
    hybrid_rerank_contextual: {
      label: "hybrid + rerank",
      index: "contextual",
      six: true,
      seconds: 372.22,
      recall: at(0.9002496159754225, 0.9308755760368664, 0.9556451612903228),
      pass: at(0.875, 0.907258064516129, 0.9395161290322581),
    },
    hybrid_rerank_content_only_contextual: {
      label: "hybrid + rerank, content only",
      index: "contextual",
      six: false,
      seconds: 301.94,
      recall: at(0.8795122887864824, 0.909562211981567, 0.9331317204301077),
      pass: at(0.8508064516129032, 0.875, 0.9032258064516129),
    },
  },
};

/**
 * A matrix run saved before the strategy table, as
 * `20260723T142318Z-matrix` was: no `indexes`, and configs with no label,
 * index group, `six` or `seconds`.
 */
const OLD_MATRIX_DOC: RunDocument = {
  kind: "retrieval_matrix",
  timestamp: "2026-07-23T14:23:18.735122+00:00",
  n_queries: 20,
  k_values: [5, 10, 20],
  chunks_ingested: 16,
  configs: {
    semantic_noncontextual: { recall: at(0.95, 1, 1), pass: at(0.9, 1, 1) },
    bm25_contextual: { recall: at(1, 1, 1), pass: at(1, 1, 1) },
    hybrid_rerank_contextual: { recall: at(1, 1, 1), pass: at(1, 1, 1) },
  },
};

/**
 * A table's first column as the terminal lays it out: a heading in
 * brackets, a grouped row indented, a dim row marked.
 */
function outline(table: RunTable | null): string[] {
  return (table?.rows ?? []).map((row) => {
    const label = row.heading ? `[${row.cells[0]}]` : row.cells[0];
    return `${row.indent ? "  " : ""}${label}${row.dim ? " (dim)" : ""}`;
  });
}

describe("fixed", () => {
  it("prints three decimals unless told otherwise", () => {
    expect(fixed(0.6996447772657451)).toBe("0.700");
    expect(fixed(1)).toBe("1.000");
    expect(fixed(286.72 / 248, 2)).toBe("1.16");
  });

  it("rounds an exact tie to even, as Python's format does", () => {
    // toFixed rounds each of these up: 0.063, 0.313, 1.13, -0.063, 1.
    expect(fixed(0.0625)).toBe("0.062");
    expect(fixed(0.3125)).toBe("0.312");
    expect(fixed(1.125, 2)).toBe("1.12");
    expect(fixed(-0.0625)).toBe("-0.062");
    expect(fixed(0.5, 0)).toBe("0");
    // Where the even neighbour is the larger one, the two already agree.
    expect(fixed(0.1875)).toBe("0.188");
    expect(fixed(0.9375)).toBe("0.938");
    expect(fixed(9.5, 0)).toBe("10");
  });

  it("rounds a value that only looks like a tie by what is stored", () => {
    // 0.0005 is stored a hair above the tie and 1.005 a hair below, so
    // Python rounds them apart too.
    expect(fixed(0.0005)).toBe("0.001");
    expect(fixed(1.005, 2)).toBe("1.00");
  });

  it("prints a dash for no number: not reported, never zero", () => {
    expect(fixed(null)).toBe(DASH);
    expect(fixed(null, 2)).toBe("—");
  });
});

describe("configsTable", () => {
  it("heads each index group, its configs beneath it in the file's order", () => {
    expect(outline(configsTable(COOKBOOK_DOC))).toEqual([
      "[non-contextual index]",
      "  semantic",
      "  hybrid",
      "  hybrid + rerank",
      "[contextual index]",
      "  semantic",
      "  BM25 (dim)",
      "  hybrid",
      "  hybrid + rerank",
      "  hybrid + rerank, content only (dim)",
    ]);
  });

  it("prints every cell the CLI printed for the same file", () => {
    const configs = configsTable(COOKBOOK_DOC)!.rows.filter(
      (row) => !row.heading,
    );
    // recall@5 10 20 · pass@5 10 20 · s/question, to 3 and 2 decimals.
    expect(configs.map((row) => row.cells.slice(1).join(" "))).toEqual([
      "0.700 0.779 0.843 0.669 0.742 0.806 0.04",
      "0.743 0.817 0.893 0.710 0.782 0.859 0.06",
      "0.871 0.899 0.909 0.843 0.863 0.871 1.16",
      "0.772 0.827 0.887 0.738 0.798 0.863 0.05",
      "0.755 0.846 0.891 0.726 0.819 0.863 0.00",
      "0.816 0.872 0.935 0.782 0.843 0.911 0.07",
      "0.900 0.931 0.956 0.875 0.907 0.940 1.50",
      "0.880 0.910 0.933 0.851 0.875 0.903 1.22",
    ]);
  });

  it("titles the table as the CLI does for each kind", () => {
    expect(configsTable(COOKBOOK_DOC)?.title).toBe(
      "Cookbook retrieval — 248 queries, 737 chunks",
    );
    expect(configsTable(OLD_MATRIX_DOC)?.title).toBe(
      "Retrieval matrix — 20 golden queries, 16 chunks",
    );
  });

  it("leaves a count the file doesn't hold out of the title", () => {
    const noChunks = { ...COOKBOOK_DOC, chunks_ingested: undefined };
    expect(configsTable(noChunks)?.title).toBe(
      "Cookbook retrieval — 248 queries",
    );
    const noCounts = { ...noChunks, n_queries: null };
    expect(configsTable(noCounts)?.title).toBe("Cookbook retrieval");
  });

  it("gives a kind it has no title for a plain one", () => {
    // `constructor` would be found on a plain object's prototype.
    for (const kind of ["future_eval", "constructor", undefined]) {
      expect(configsTable({ ...OLD_MATRIX_DOC, kind })?.title).toBe(
        "Retrieval configs — 20 queries, 16 chunks",
      );
    }
  });

  it("has a recall and a pass column per k, then the time per question", () => {
    const { columns } = configsTable(COOKBOOK_DOC)!;
    expect(columns).toEqual([
      { label: "Configuration" },
      { label: "recall@5", numeric: true },
      { label: "recall@10", numeric: true },
      { label: "recall@20", numeric: true },
      // The CLI prints these two dim.
      { label: "pass@5", numeric: true, dim: true },
      { label: "pass@10", numeric: true, dim: true },
      { label: "pass@20", numeric: true, dim: true },
      { label: "s/question", numeric: true, dim: true },
    ]);
  });

  it("takes the column order from k_values, never from a block's keys", () => {
    // JavaScript lists integer-like keys ascending, whatever the file says.
    const doc = {
      ...OLD_MATRIX_DOC,
      k_values: [20, 5],
      configs: {
        semantic: {
          recall: { "5": 0.1, "20": 0.9 },
          pass: { "20": 0.5, "5": 0 },
        },
      },
    };
    const table = configsTable(doc)!;
    expect(table.columns.map((column) => column.label)).toEqual([
      "Configuration",
      "recall@20",
      "recall@5",
      "pass@20",
      "pass@5",
      "s/question",
    ]);
    expect(table.rows[0].cells).toEqual([
      "semantic",
      "0.900",
      "0.100",
      "0.500",
      "0.000",
      DASH,
    ]);
  });

  it("puts configs that name no listed index after the groups, unindented", () => {
    const doc = {
      ...COOKBOOK_DOC,
      indexes: [{ key: "contextual", label: "contextual index" }],
    };
    expect(outline(configsTable(doc))).toEqual([
      "[contextual index]",
      "  semantic",
      "  BM25 (dim)",
      "  hybrid",
      "  hybrid + rerank",
      "  hybrid + rerank, content only (dim)",
      "semantic",
      "hybrid",
      "hybrid + rerank",
    ]);
  });

  it("opens a file from before the strategy table as one ungrouped table of raw keys", () => {
    const table = configsTable(OLD_MATRIX_DOC)!;
    expect(outline(table)).toEqual([
      "semantic_noncontextual",
      "bm25_contextual",
      "hybrid_rerank_contextual",
    ]);
    expect(table.rows[0].cells).toEqual([
      "semantic_noncontextual",
      "0.950",
      "1.000",
      "1.000",
      "0.900",
      "1.000",
      "1.000",
      // No seconds were saved: not reported, never zero.
      DASH,
    ]);
    expect(table.rows.map((row) => row.cells.at(-1))).toEqual([
      DASH,
      DASH,
      DASH,
    ]);
  });

  it("dims only a config marked outside the six", () => {
    const dim = configsTable(COOKBOOK_DOC)!.rows.filter((row) => row.dim);
    expect(dim.map((row) => row.cells[0])).toEqual([
      "BM25",
      "hybrid + rerank, content only",
    ]);
    // A file that never says (from before the strategy table) has no dim row.
    expect(configsTable(OLD_MATRIX_DOC)!.rows.some((row) => row.dim)).toBe(
      false,
    );
  });

  it("shows a dash for a number the file doesn't have", () => {
    const doc = {
      kind: "retrieval_matrix",
      n_queries: 20,
      k_values: [5, 10],
      configs: {
        partial: { recall: { "5": 0.5 }, pass: "n/a", seconds: "slow" },
        odd: {
          recall: { "5": null, "10": "0.5" },
          pass: { "5": 1, "10": 1 },
          seconds: 4,
        },
      },
    };
    expect(configsTable(doc)!.rows.map((row) => row.cells)).toEqual([
      ["partial", "0.500", DASH, DASH, DASH, DASH],
      ["odd", DASH, DASH, "1.000", "1.000", "0.20"],
    ]);
  });

  it("shows no time per question without a question count to divide by", () => {
    const configs = {
      a: { recall: at(1, 1, 1), pass: at(1, 1, 1), seconds: 3 },
    };
    for (const n_queries of [0, null, undefined]) {
      const table = configsTable({ ...OLD_MATRIX_DOC, n_queries, configs })!;
      expect(table.rows[0].cells.at(-1)).toBe(DASH);
    }
  });

  it("skips an index entry with no key, and labels one without a label by its key", () => {
    const doc = {
      ...COOKBOOK_DOC,
      indexes: [{ label: "orphan" }, "contextual", { key: "contextual" }],
    };
    expect(outline(configsTable(doc)).slice(0, 2)).toEqual([
      "[contextual]",
      "  semantic",
    ]);
  });

  it("has no table for a run with no configs to show", () => {
    // A chat run has k_values and no configs; a graph run has neither.
    expect(configsTable({ kind: "chat_eval", k_values: [5, 10] })).toBeNull();
    expect(configsTable({ kind: "graph_eval", engines: {} })).toBeNull();
    expect(configsTable({ ...COOKBOOK_DOC, k_values: [] })).toBeNull();
    expect(configsTable({ ...COOKBOOK_DOC, k_values: ["5"] })).toBeNull();
    expect(configsTable({ ...COOKBOOK_DOC, configs: {} })).toBeNull();
    expect(
      configsTable({ ...COOKBOOK_DOC, configs: [at(1, 1, 1)] }),
    ).toBeNull();
    expect(configsTable({ ...COOKBOOK_DOC, configs: { a: null } })).toBeNull();
  });
});

describe("runTables", () => {
  it("opens a matrix or cookbook run as its configs table", () => {
    expect(runTables(COOKBOOK_DOC)).toEqual([configsTable(COOKBOOK_DOC)]);
    expect(runTables(OLD_MATRIX_DOC)).toEqual([configsTable(OLD_MATRIX_DOC)]);
  });

  it("opens any other run as its top-level fields, in file order", () => {
    // A chat run: k_values, but no configs.
    const chat: RunDocument = {
      kind: "chat_eval",
      timestamp: "2026-07-19T08:12:14.567260+00:00",
      corpus: "tests/fixtures/corpus",
      n_turns: 21,
      k_values: [5, 10],
      ingest_seconds: 223.22,
      engines: { simple: {}, condense_context: {} },
    };
    expect(runTables(chat)).toEqual([
      {
        title: "Top-level fields",
        columns: [{ label: "Field" }, { label: "Value" }],
        rows: [
          { cells: ["kind", "chat_eval"] },
          { cells: ["timestamp", "2026-07-19T08:12:14.567260+00:00"] },
          { cells: ["corpus", "tests/fixtures/corpus"] },
          { cells: ["n_turns", "21"] },
          { cells: ["ingest_seconds", "223.22"] },
        ],
        notes: ["Nested fields not shown: k_values, engines."],
      },
    ]);
  });

  it("spells null as a dash, and true and false as the file does", () => {
    // A graph run: the cap it ran without, the build it skipped.
    const [table] = runTables({
      kind: "graph_eval",
      message_target: null,
      skip_build: true,
      contextualize: false,
    });
    expect(table.rows.map((row) => row.cells)).toEqual([
      ["kind", "graph_eval"],
      ["message_target", DASH],
      ["skip_build", "true"],
      ["contextualize", "false"],
    ]);
    expect(table.notes).toEqual([]);
  });

  it("opens an empty document as an empty fields table", () => {
    expect(runTables({})).toEqual([
      {
        title: "Top-level fields",
        columns: [{ label: "Field" }, { label: "Value" }],
        rows: [],
        notes: [],
      },
    ]);
  });
});

describe("tableSections", () => {
  const heading = (label: string): RunRow => ({
    cells: [label],
    heading: true,
  });
  const grouped = (label: string): RunRow => ({ cells: [label], indent: true });
  const loose = (label: string): RunRow => ({ cells: [label] });

  it("gives each heading a section, with the rows beneath it", () => {
    const rows = [
      heading("A"),
      grouped("a1"),
      grouped("a2"),
      heading("B"),
      grouped("b1"),
    ];
    expect(tableSections(rows)).toEqual([rows.slice(0, 3), rows.slice(3)]);
  });

  it("starts a section for the rows after the groups", () => {
    const rows = [heading("A"), grouped("a1"), loose("x"), loose("y")];
    expect(tableSections(rows)).toEqual([rows.slice(0, 2), rows.slice(2)]);
  });

  it("keeps rows before the first heading, and a heading with nothing beneath it, apart", () => {
    const rows = [loose("x"), heading("A"), heading("B"), grouped("b1")];
    expect(tableSections(rows)).toEqual([[rows[0]], [rows[1]], rows.slice(2)]);
  });

  it("keeps an ungrouped table whole, and has no section for no rows", () => {
    const rows = [loose("x"), loose("y")];
    expect(tableSections(rows)).toEqual([rows]);
    expect(tableSections([])).toEqual([]);
  });

  it("sections the cookbook run as its two index groups", () => {
    const sections = tableSections(configsTable(COOKBOOK_DOC)!.rows);
    expect(sections.map((section) => section.length)).toEqual([4, 6]);
  });
});

describe("docBadges", () => {
  it("names the chunks and the models, without their owners", () => {
    expect(docBadges(COOKBOOK_DOC)).toEqual([
      "737 chunks",
      "multilingual-e5-large-instruct",
      "bge-reranker-v2-m3",
    ]);
  });

  it("counts one chunk in the singular", () => {
    expect(docBadges({ chunks_ingested: 1 })).toEqual(["1 chunk"]);
    expect(docBadges({ chunks_ingested: 0 })).toEqual(["0 chunks"]);
  });

  it("leaves out what the file doesn't record", () => {
    // An ocr run measures no reranker.
    expect(
      docBadges({ embedding_model: "infloat/multilingual-e5-large-instruct" }),
    ).toEqual(["multilingual-e5-large-instruct"]);
    expect(docBadges({})).toEqual([]);
    expect(
      docBadges({
        chunks_ingested: "737",
        embedding_model: "",
        rerank_model: null,
      }),
    ).toEqual([]);
  });

  it("keeps a name with no owner whole, and never shows an empty badge", () => {
    expect(docBadges({ embedding_model: "local-e5" })).toEqual(["local-e5"]);
    expect(docBadges({ rerank_model: "BAAI/" })).toEqual(["BAAI/"]);
  });
});

// ── The failed-retrievals chart ───────────────────────────────────────────

/** Each facet's bars as the chart prints them: label, value, and the best marked. */
function printed(model: ChartModel): string[][] {
  return model.facets.map((facet) =>
    facet.bars.map(
      (bar) =>
        `${bar.label} ${percent(bar.failed)}${bar.best ? " (best)" : ""}`,
    ),
  );
}

/** A run whose configs are these, keyed by label, in one `contextual` group. */
function oneGroup(
  configs: Record<string, Record<string, unknown>>,
): RunDocument {
  return {
    kind: "retrieval_matrix",
    k_values: [5, 10, 20],
    indexes: [{ key: "contextual", label: "contextual index" }],
    configs: Object.fromEntries(
      Object.entries(configs).map(([label, config]) => [
        label,
        { label, index: "contextual", six: true, ...config },
      ]),
    ),
  };
}

/** Recall at all three k, for a config that fails `failed`% at each. */
function failing(failed: number) {
  const recall = 1 - failed / 100;
  return { recall: at(recall, recall, recall) };
}

/**
 * A labelled matrix run on the fixture corpus, as `20261202T195022Z-matrix`
 * was: 16 chunks, 20 questions, and every config scoring 1.000 at every k.
 */
const SATURATED_DOC: RunDocument = {
  ...COOKBOOK_DOC,
  kind: "retrieval_matrix",
  n_queries: 20,
  chunks_ingested: 16,
  configs: Object.fromEntries(
    Object.entries(COOKBOOK_DOC.configs as Record<string, object>).map(
      ([key, config]) => [
        key,
        { ...config, recall: at(1, 1, 1), pass: at(1, 1, 1) },
      ],
    ),
  ),
};

describe("pickK", () => {
  it("draws at the requested k when the run has it", () => {
    expect(pickK(COOKBOOK_DOC, 5)).toBe(5);
    expect(pickK(COOKBOOK_DOC, 10)).toBe(10);
    expect(pickK(COOKBOOK_DOC, 20)).toBe(20);
  });

  it("falls back to the run's largest k, not its last", () => {
    expect(pickK(COOKBOOK_DOC, null)).toBe(20);
    expect(pickK(COOKBOOK_DOC, 7)).toBe(20);
    expect(pickK({ k_values: [20, 5, 10] }, null)).toBe(20);
    expect(pickK({ k_values: [1, 3, 5] }, 20)).toBe(5);
  });

  it("has no k for a run without k values", () => {
    expect(pickK({}, null)).toBeNull();
    expect(pickK({ k_values: [] }, 5)).toBeNull();
    expect(pickK({ k_values: ["5", null] }, 5)).toBeNull();
  });
});

describe("chartModel", () => {
  it("draws one facet per index group, in file order, its configs as bars in file order", () => {
    const model = chartModel(COOKBOOK_DOC, 20);
    expect(model.facets.map((facet) => [facet.key, facet.label])).toEqual([
      ["noncontextual", "non-contextual index"],
      ["contextual", "contextual index"],
    ]);
    expect(
      model.facets.map((facet) => facet.bars.map((bar) => bar.key)),
    ).toEqual([
      [
        "semantic_noncontextual",
        "hybrid_noncontextual",
        "hybrid_rerank_noncontextual",
      ],
      [
        "semantic_contextual",
        "bm25_contextual",
        "hybrid_contextual",
        "hybrid_rerank_contextual",
        "hybrid_rerank_content_only_contextual",
      ],
    ]);
  });

  it("fails (1 − recall@k) × 100 at each k, and labels each facet's lowest bar", () => {
    // The numbers the page's manual check reads off the newest cookbook run.
    expect(printed(chartModel(COOKBOOK_DOC, 20))).toEqual([
      ["semantic 15.7%", "hybrid 10.7%", "hybrid + rerank 9.1% (best)"],
      [
        "semantic 11.3%",
        "BM25 10.9%",
        "hybrid 6.5%",
        "hybrid + rerank 4.4% (best)",
        "hybrid + rerank, content only 6.7%",
      ],
    ]);
    expect(printed(chartModel(COOKBOOK_DOC, 10))).toEqual([
      ["semantic 22.1%", "hybrid 18.3%", "hybrid + rerank 10.1% (best)"],
      [
        "semantic 17.3%",
        "BM25 15.4%",
        "hybrid 12.8%",
        "hybrid + rerank 6.9% (best)",
        "hybrid + rerank, content only 9.0%",
      ],
    ]);
    expect(printed(chartModel(COOKBOOK_DOC, 5))).toEqual([
      ["semantic 30.0%", "hybrid 25.7%", "hybrid + rerank 12.9% (best)"],
      [
        "semantic 22.8%",
        "BM25 24.5%",
        "hybrid 18.4%",
        "hybrid + rerank 10.0% (best)",
        "hybrid + rerank, content only 12.0%",
      ],
    ]);
    const [semantic] = chartModel(COOKBOOK_DOC, 20).facets[0].bars;
    expect(semantic.failed).toBeCloseTo(15.7402, 4);
  });

  it("keeps a bar's own numbers for its tooltip", () => {
    const [semantic] = chartModel(COOKBOOK_DOC, 20).facets[0].bars;
    expect(semantic).toEqual<ChartBar>({
      key: "semantic_noncontextual",
      label: "semantic",
      six: true,
      failed: expect.closeTo(15.7402, 4),
      recall: 0.8425979262672812,
      pass: 0.8064516129032258,
      perQuestion: 11.07 / 248,
      best: false,
      fill: "var(--color-six)",
    });
  });

  it("draws the six in their color and every other config in the other", () => {
    const bars = chartModel(COOKBOOK_DOC, 20).facets.flatMap(
      (facet) => facet.bars,
    );
    expect(
      bars.filter((bar) => !bar.six).map((bar) => [bar.label, bar.fill]),
    ).toEqual([
      ["BM25", "var(--color-other)"],
      ["hybrid + rerank, content only", "var(--color-other)"],
    ]);
    expect(bars.filter((bar) => bar.six)).toHaveLength(6);
    expect(
      bars.every((bar) => bar.six === (bar.fill === "var(--color-six)")),
    ).toBe(true);
  });

  it("needs a legend only when some config is outside the six", () => {
    expect(chartModel(COOKBOOK_DOC, 20).others).toBe(true);
    // The first cookbook run measured only the non-contextual index.
    const firstCookbook = {
      ...COOKBOOK_DOC,
      indexes: [{ key: "noncontextual", label: "non-contextual index" }],
    };
    expect(chartModel(firstCookbook, 20).others).toBe(false);
  });

  it("marks every bar that prints the lowest value best, and only those", () => {
    const doc = oneGroup({
      a: failing(4.44),
      b: failing(4.36),
      c: failing(4.46),
      d: failing(12),
    });
    expect(printed(chartModel(doc, 20))).toEqual([
      ["a 4.4% (best)", "b 4.4% (best)", "c 4.5%", "d 12.0%"],
    ]);
  });

  it("puts every facet on one value axis, with a round ceiling", () => {
    // The tallest bar across both facets sets it: semantic, non-contextual.
    const at20 = chartModel(COOKBOOK_DOC, 20);
    expect([at20.max, at20.ticks]).toEqual([20, [0, 5, 10, 15, 20]]);
    const at10 = chartModel(COOKBOOK_DOC, 10);
    expect([at10.max, at10.ticks]).toEqual([25, [0, 5, 10, 15, 20, 25]]);
    const at5 = chartModel(COOKBOOK_DOC, 5);
    expect([at5.max, at5.ticks]).toEqual([40, [0, 10, 20, 30, 40]]);
  });

  it("counts the axis in the finest step that needs no more than six ticks above zero", () => {
    const axis = (failed: number) => {
      const { max, ticks } = chartModel(oneGroup({ a: failing(failed) }), 20);
      return [max, ticks.length];
    };
    expect(axis(3.2)).toEqual([4, 5]);
    expect(axis(11)).toEqual([12, 7]);
    expect(axis(13)).toEqual([15, 7]);
    expect(axis(42)).toEqual([50, 6]);
    // Past 12%, steps of 2 would need seven ticks: 2.5 takes over.
    const quarter = chartModel(oneGroup({ a: failing(13) }), 20);
    expect(quarter.ticks).toEqual([0, 2.5, 5, 7.5, 10, 12.5, 15]);
  });

  it("adds a step of headroom when the tallest bar nearly touches the top, never past 100%", () => {
    const top = (failed: number) =>
      chartModel(oneGroup({ a: failing(failed) }), 20).max;
    expect(top(18)).toBe(20);
    expect(top(19)).toBe(25);
    expect(top(5.6)).toBe(7);
    expect(top(97)).toBe(100);
    expect(top(100)).toBe(100);
  });

  it("keeps a config with no recall@k as a slot with no bar", () => {
    const doc = oneGroup({
      a: failing(10),
      b: { recall: { "5": 0.5 } },
      c: { recall: "n/a" },
    });
    const [, b, c] = chartModel(doc, 20).facets[0].bars;
    for (const bar of [b, c]) {
      expect(bar).toMatchObject({ failed: null, recall: null, best: false });
    }
    expect(printed(chartModel(doc, 20))).toEqual([
      ["a 10.0% (best)", "b —", "c —"],
    ]);
    // No bar has a number: nothing is best, and the axis keeps one step.
    const blank = chartModel(oneGroup({ a: { recall: {} } }), 20);
    expect(blank.facets[0].bars[0].best).toBe(false);
    expect([blank.max, blank.ticks]).toEqual([1, [0, 1]]);
  });

  it("keeps a failed share within 0–100%, and floating-point dust at zero", () => {
    const doc = oneGroup({
      dust: { recall: at(0.9999999999999999, 1, 1) },
      over: { recall: at(1.2, 1, 1) },
      under: { recall: at(-0.5, 1, 1) },
    });
    expect(chartModel(doc, 5).facets[0].bars.map((bar) => bar.failed)).toEqual([
      0, 0, 100,
    ]);
  });

  it("says when every config found every golden chunk", () => {
    expect(chartModel(SATURATED_DOC, 20).allZero).toBe(true);
    expect(chartModel(COOKBOOK_DOC, 20).allZero).toBe(false);
    // A config without a number isn't a zero.
    const gap = oneGroup({ a: failing(0), b: { recall: {} } });
    expect(chartModel(gap, 20).allZero).toBe(false);
    // Nothing to draw isn't all zero either.
    expect(chartModel({ ...COOKBOOK_DOC, indexes: [] }, 20).allZero).toBe(
      false,
    );
  });

  it("skips a group with no configs, a repeated group, and a config that names no listed group", () => {
    const doc = {
      ...COOKBOOK_DOC,
      indexes: [
        { key: "late_chunking", label: "late-chunking index" },
        { key: "contextual", label: "contextual index" },
        { key: "contextual", label: "again" },
      ],
    };
    const model = chartModel(doc, 20);
    expect(model.facets.map((facet) => facet.label)).toEqual([
      "contextual index",
    ]);
    expect(model.facets[0].bars).toHaveLength(5);
  });

  it("charts a file from before the strategy table as nothing: it names no groups", () => {
    expect(chartModel(OLD_MATRIX_DOC, 20).facets).toEqual([]);
  });

  it("offers the run's own k values, in file order, each once", () => {
    expect(chartModel(COOKBOOK_DOC, 20).kValues).toEqual([5, 10, 20]);
    const odd = { ...COOKBOOK_DOC, k_values: [20, 5, 20, "10"] };
    expect(chartModel(odd, 5)).toMatchObject({ k: 5, kValues: [20, 5] });
  });

  it("carries the counts its sentences need", () => {
    expect(chartModel(COOKBOOK_DOC, 20)).toMatchObject({
      questions: 248,
      chunks: 737,
    });
    expect(chartModel(oneGroup({ a: failing(1) }), 20)).toMatchObject({
      questions: null,
      chunks: null,
    });
  });
});

describe("percent", () => {
  it("prints one decimal and a percent sign, as the CLI rounds", () => {
    expect(percent(15.740207373271875)).toBe("15.7%");
    expect(percent(9.975038402457749)).toBe("10.0%");
    expect(percent(0)).toBe("0.0%");
    expect(percent(100)).toBe("100.0%");
    // An exact tie keeps the even digit, as Python's format does.
    expect(percent(0.25)).toBe("0.2%");
  });

  it("prints a dash for no number", () => {
    expect(percent(null)).toBe(DASH);
  });
});

describe("axisTick", () => {
  it("prints a whole percent bare and a half step with its decimal", () => {
    expect([0, 5, 20, 100].map(axisTick)).toEqual(["0%", "5%", "20%", "100%"]);
    expect([2.5, 7.5].map(axisTick)).toEqual(["2.5%", "7.5%"]);
  });
});

describe("chartSubtitle", () => {
  it("says what a bar measures, over how many questions, and which way is better", () => {
    expect(chartSubtitle(chartModel(COOKBOOK_DOC, 20))).toBe(
      "Share of golden chunks missing from each configuration's top 20, averaged over 248 questions (1 − recall@20). Lower is better.",
    );
    expect(chartSubtitle(chartModel(COOKBOOK_DOC, 5))).toContain(
      "top 5, averaged over 248 questions (1 − recall@5)",
    );
  });

  it("leaves out a question count the file doesn't hold, and counts one in the singular", () => {
    const noCount = { ...COOKBOOK_DOC, n_queries: null };
    expect(chartSubtitle(chartModel(noCount, 20))).toBe(
      "Share of golden chunks missing from each configuration's top 20 (1 − recall@20). Lower is better.",
    );
    const one = { ...COOKBOOK_DOC, n_queries: 1 };
    expect(chartSubtitle(chartModel(one, 20))).toContain(
      "averaged over 1 question (",
    );
  });
});

describe("allZeroNotice", () => {
  it("says why a run that found everything draws no bars", () => {
    expect(allZeroNotice(chartModel(SATURATED_DOC, 20))).toEqual({
      lead: "Every configuration found every golden chunk in its top 20.",
      body: "Failed retrievals are 0.0% for all 8 configs, so this run can't tell the strategies apart. It asked 20 questions over 16 chunks.",
    });
  });

  it("leaves the run's size out when the file doesn't hold it", () => {
    const unsized = { ...SATURATED_DOC, chunks_ingested: undefined };
    expect(allZeroNotice(chartModel(unsized, 5)).body).toBe(
      "Failed retrievals are 0.0% for all 8 configs, so this run can't tell the strategies apart.",
    );
  });
});

describe("chartNotice", () => {
  const GRAPH_DOC: RunDocument = {
    kind: "graph_eval",
    corpus_stem: "full",
    engines: { lightrag: {} },
  };

  it("has nothing to say for a run the page charts", () => {
    expect(chartNotice(COOKBOOK, COOKBOOK_DOC)).toBeNull();
  });

  it("says a run from before the strategy table opens as its raw-key table", () => {
    expect(chartNotice(OLD_MATRIX, OLD_MATRIX_DOC)).toEqual({
      lead: "No chart for this run.",
      body: "It was saved before the strategy table, so its configs carry no label or index group. Showing the table, keyed by raw config key.",
    });
  });

  it("says another kind has no chart, by the tag in its name", () => {
    expect(chartNotice(GRAPH, GRAPH_DOC)).toEqual({
      lead: "graph runs have no chart.",
      body: "Showing this run's top-level fields.",
    });
    const ocr = run({ name: "20260711T172924Z-ocr", kind: "ocr_benchmark" });
    expect(chartNotice(ocr, { kind: "ocr_benchmark" })?.lead).toBe(
      "ocr runs have no chart.",
    );
  });

  it("says a chartable run with no k values has nothing to draw", () => {
    expect(chartNotice(COOKBOOK, { ...COOKBOOK_DOC, k_values: [] })).toEqual({
      lead: "No chart for this run.",
      body: "Its file records no k values, so there is no recall@k to draw.",
    });
  });

  it("names the tables the page draws under it, by the same rule", () => {
    // The page has no tables of its own for these kinds yet, so each opens
    // as its top-level fields, and the notice says exactly that.
    const cases: [EvalRun, RunDocument][] = [
      [GRAPH, GRAPH_DOC],
      [
        run({ name: "20260719T081214Z-chat", kind: "chat_eval" }),
        { kind: "chat_eval", n_turns: 24 },
      ],
      [
        run({ name: "20261204T000000Z-novel", kind: "novel_eval" }),
        { kind: "novel_eval" },
      ],
    ];
    for (const [entry, doc] of cases) {
      expect(runTables(doc).map((table) => table.title)).toEqual([
        "Top-level fields",
      ]);
      expect(chartNotice(entry, doc)?.body).toBe(
        "Showing this run's top-level fields.",
      );
    }
  });
});
