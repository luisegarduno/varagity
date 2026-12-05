import { describe, expect, it } from "vitest";

import type { EvalRun } from "@/lib/api";
import {
  allZeroNotice,
  axisTick,
  barSummary,
  cellText,
  cellTone,
  chartModel,
  chartNotice,
  chartSubtitle,
  compareCandidates,
  compareNote,
  compareOptions,
  compareTable,
  configsTable,
  DASH,
  docBadges,
  EVALS_PATH,
  evalsHref,
  fixed,
  formatRunTime,
  keptCompare,
  percent,
  pickCompare,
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
    expect(readEvalsParams(search)).toEqual({
      run: COOKBOOK.name,
      compare: null,
      k: null,
    });
  });

  it("reads an absent or empty run as no pick", () => {
    for (const query of ["", "run="]) {
      expect(readEvalsParams(new URLSearchParams(query))).toEqual({
        run: null,
        compare: null,
        k: null,
      });
    }
  });

  it("keeps a name it does not know, for pickRun to judge", () => {
    expect(readEvalsParams(new URLSearchParams("run=nope"))).toEqual({
      run: "nope",
      compare: null,
      k: null,
    });
  });

  it("ignores parameters it has no use for", () => {
    const search = new URLSearchParams("tab=graph&run=x");
    expect(readEvalsParams(search)).toEqual({
      run: "x",
      compare: null,
      k: null,
    });
  });

  it("reads the run to compare with, and an empty one as none", () => {
    const search = new URLSearchParams("run=a&compare=b&k=20");
    expect(readEvalsParams(search)).toEqual({ run: "a", compare: "b", k: 20 });
    expect(readEvalsParams(new URLSearchParams("compare=")).compare).toBeNull();
    // A name it does not know is kept: whether it compares is pickCompare's call.
    expect(readEvalsParams(new URLSearchParams("compare=nope")).compare).toBe(
      "nope",
    );
  });

  it("reads the chart's k, with or without a run", () => {
    expect(readEvalsParams(new URLSearchParams("run=x&k=5"))).toEqual({
      run: "x",
      compare: null,
      k: 5,
    });
    expect(readEvalsParams(new URLSearchParams("k=20"))).toEqual({
      run: null,
      compare: null,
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
    expect(evalsHref({ run: null, compare: null, k: null })).toBe(EVALS_PATH);
    expect(evalsHref({ run: "", compare: "", k: null })).toBe("/evals");
  });

  it("names the picked run", () => {
    expect(evalsHref({ run: COOKBOOK.name, compare: null, k: null })).toBe(
      "/evals?run=20261203T224004Z-cookbook",
    );
  });

  it("writes the chart's k after the run", () => {
    expect(evalsHref({ run: COOKBOOK.name, compare: null, k: 5 })).toBe(
      "/evals?run=20261203T224004Z-cookbook&k=5",
    );
    expect(evalsHref({ run: null, compare: null, k: 20 })).toBe("/evals?k=20");
  });

  it("writes the run to compare with between the run and k", () => {
    expect(
      evalsHref({
        run: COOKBOOK.name,
        compare: "20261202T215456Z-cookbook",
        k: 20,
      }),
    ).toBe(
      "/evals?run=20261203T224004Z-cookbook&compare=20261202T215456Z-cookbook&k=20",
    );
  });

  it("round-trips through readEvalsParams, odd characters included", () => {
    for (const name of [COOKBOOK.name, "a b&c=d/e?f#g", "nope"]) {
      for (const compare of [null, "20261202T215456Z-cookbook", "x&k=1"]) {
        for (const k of [null, 5, 20]) {
          const params = { run: name, compare, k };
          const search = new URL(evalsHref(params), "http://web").searchParams;
          expect(readEvalsParams(search)).toEqual(params);
        }
      }
    }
    const bare = new URL(
      evalsHref({ run: null, compare: null, k: null }),
      "http://web",
    ).searchParams;
    expect(readEvalsParams(bare)).toEqual({ run: null, compare: null, k: null });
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

// ── Two runs, compared ────────────────────────────────────────────────────

// The other charted runs, as the API lists them: two more cookbook runs (the
// first measured only the non-contextual index) and the labelled matrix run.
const COOKBOOK_MID = run({
  name: "20261203T055707Z-cookbook",
  kind: "cookbook_retrieval",
  timestamp: "2026-12-03T05:57:07.189311Z",
  corpus: "anthropics/claude-cookbooks@ed9b068",
  n_queries: 248,
  chartable: true,
});
const COOKBOOK_FIRST = run({
  name: "20261202T215456Z-cookbook",
  kind: "cookbook_retrieval",
  timestamp: "2026-12-02T21:54:56.753353Z",
  corpus: "anthropics/claude-cookbooks@ed9b068",
  n_queries: 248,
  chartable: true,
});
const MATRIX = run({
  name: "20261202T195022Z-matrix",
  kind: "retrieval_matrix",
  timestamp: "2026-12-02T19:50:22.116673Z",
  corpus: "tests/fixtures/corpus",
  n_queries: 20,
  chartable: true,
});

/** Every run above, newest first, with one caught half-written. */
const LISTED = [
  UNREADABLE,
  COOKBOOK,
  COOKBOOK_MID,
  COOKBOOK_FIRST,
  MATRIX,
  GRAPH,
  OLD_MATRIX,
];

/**
 * The first cookbook run's file, as `20261202T215456Z-cookbook` was: the
 * non-contextual index only, its three configs scoring what the newest
 * run's do (the blurb cache pins the contexts).
 */
const FIRST_COOKBOOK_DOC: RunDocument = {
  ...COOKBOOK_DOC,
  timestamp: "2026-12-02T21:54:56.753353+00:00",
  indexes: [{ key: "noncontextual", label: "non-contextual index" }],
  configs: Object.fromEntries(
    Object.entries(COOKBOOK_DOC.configs as Record<string, object>).slice(0, 3),
  ),
};

/** Each facet's pairs as the chart draws them: label, baseline → selected, status. */
function paired(model: ChartModel): string[][] {
  return model.facets.map((facet) =>
    facet.bars.map(
      (bar) =>
        `${bar.label} ${percent(bar.baseline ?? null)} → ${percent(bar.failed)} (${bar.status})${bar.best ? " best" : ""}`,
    ),
  );
}

/** A run of one `contextual` group whose configs are these, each `{ recall, pass }` at 20. */
function scored(
  configs: Record<string, [number, number] | Record<string, unknown>>,
): RunDocument {
  return oneGroup(
    Object.fromEntries(
      Object.entries(configs).map(([label, value]) => [
        label,
        Array.isArray(value)
          ? {
              recall: at(value[0], value[0], value[0]),
              pass: at(value[1], value[1], value[1]),
            }
          : value,
      ]),
    ),
  );
}

describe("compareCandidates", () => {
  it("offers the other charted runs of the run's kind, newest first", () => {
    expect(compareCandidates(LISTED, COOKBOOK)).toEqual([
      COOKBOOK_MID,
      COOKBOOK_FIRST,
    ]);
    expect(compareCandidates(LISTED, COOKBOOK_FIRST)).toEqual([
      COOKBOOK,
      COOKBOOK_MID,
    ]);
  });

  it("offers nothing of another kind, nor a run without a chart", () => {
    // The matrix run's only kin was saved before the strategy table.
    expect(compareCandidates(LISTED, MATRIX)).toEqual([]);
    expect(compareCandidates([MATRIX, COOKBOOK], MATRIX)).toEqual([]);
    expect(compareCandidates(LISTED, OLD_MATRIX)).toEqual([]);
    expect(compareCandidates(LISTED, GRAPH)).toEqual([]);
    expect(compareCandidates(LISTED, UNREADABLE)).toEqual([]);
  });
});

describe("pickCompare", () => {
  it("compares with the requested run when it is a candidate", () => {
    expect(pickCompare(LISTED, COOKBOOK, COOKBOOK_FIRST.name)).toBe(
      COOKBOOK_FIRST,
    );
  });

  it("ignores anything else: none, unknown, itself, another kind, no chart", () => {
    for (const requested of [
      null,
      "nope",
      COOKBOOK.name,
      MATRIX.name,
      UNREADABLE.name,
      OLD_MATRIX.name,
    ]) {
      expect(pickCompare(LISTED, COOKBOOK, requested), requested ?? "null").toBe(
        null,
      );
    }
    expect(pickCompare(LISTED, OLD_MATRIX, MATRIX.name)).toBeNull();
  });
});

describe("keptCompare", () => {
  it("keeps the comparison while it is a candidate for the next run", () => {
    expect(keptCompare(LISTED, COOKBOOK_MID.name, COOKBOOK_FIRST.name)).toBe(
      COOKBOOK_FIRST.name,
    );
  });

  it("clears it when it no longer is", () => {
    // Another kind, a run without a chart, the baseline itself.
    for (const next of [MATRIX, GRAPH, COOKBOOK_FIRST]) {
      expect(keptCompare(LISTED, next.name, COOKBOOK_FIRST.name)).toBeNull();
    }
    expect(keptCompare(LISTED, "nope", COOKBOOK_FIRST.name)).toBeNull();
    expect(keptCompare(LISTED, COOKBOOK_MID.name, null)).toBeNull();
  });
});

describe("compareOptions", () => {
  it("offers None, then each candidate as the run picker prints it", () => {
    expect(
      compareOptions(COOKBOOK, compareCandidates(LISTED, COOKBOOK)),
    ).toEqual([
      { value: null, label: "None" },
      { value: COOKBOOK_MID.name, label: "2026-12-03 05:57 · cookbook · 248 q" },
      {
        value: COOKBOOK_FIRST.name,
        label: "2026-12-02 21:54 · cookbook · 248 q",
      },
    ]);
  });

  it("says why there is nothing to pick", () => {
    expect(compareOptions(MATRIX, [])).toEqual([
      { value: null, label: "No other charted matrix runs" },
    ]);
  });
});

describe("compareNote", () => {
  it("says nothing when the two runs are like for like", () => {
    expect(compareNote(COOKBOOK, COOKBOOK_FIRST)).toBeNull();
  });

  it("flags a different question count", () => {
    const fewer = { ...COOKBOOK_FIRST, n_queries: 200 };
    expect(compareNote(COOKBOOK, fewer)).toBe(
      "The two runs asked different numbers of questions: 200 in the baseline, 248 in the selected run.",
    );
  });

  it("flags a different corpus", () => {
    const older = {
      ...COOKBOOK_FIRST,
      corpus: "anthropics/claude-cookbooks@0123abc",
    };
    expect(compareNote(COOKBOOK, older)).toBe(
      "The two runs measured different corpora: anthropics/claude-cookbooks@0123abc in the baseline, anthropics/claude-cookbooks@ed9b068 in the selected run.",
    );
  });

  it("flags both in one line", () => {
    expect(compareNote(MATRIX, { ...COOKBOOK, kind: MATRIX.kind })).toBe(
      "The two runs measured different corpora and asked different numbers of questions: 248 questions of anthropics/claude-cookbooks@ed9b068 in the baseline, 20 of tests/fixtures/corpus in the selected run.",
    );
  });

  it("counts only a fact both runs record", () => {
    const unknown = { ...COOKBOOK_FIRST, corpus: null, n_queries: null };
    expect(compareNote(COOKBOOK, unknown)).toBeNull();
    expect(compareNote(unknown, COOKBOOK)).toBeNull();
  });
});

describe("chartModel, comparing two runs", () => {
  it("pairs the bars by config key, the selected run's order first", () => {
    // The page's manual check: three pairs at 15.7% and below, then five
    // configs only the newer run measured.
    expect(paired(chartModel(COOKBOOK_DOC, 20, FIRST_COOKBOOK_DOC))).toEqual([
      [
        "semantic 15.7% → 15.7% (both)",
        "hybrid 10.7% → 10.7% (both)",
        "hybrid + rerank 9.1% → 9.1% (both) best",
      ],
      [
        "semantic — → 11.3% (new)",
        "BM25 — → 10.9% (new)",
        "hybrid — → 6.5% (new)",
        "hybrid + rerank — → 4.4% (new) best",
        "hybrid + rerank, content only — → 6.7% (new)",
      ],
    ]);
  });

  it("marks a config only the baseline has dropped, under a group only it names", () => {
    const swapped = chartModel(FIRST_COOKBOOK_DOC, 20, COOKBOOK_DOC);
    expect(swapped.facets.map((facet) => facet.label)).toEqual([
      "non-contextual index",
      "contextual index",
    ]);
    expect(paired(swapped)[1]).toEqual([
      "semantic 11.3% → — (dropped)",
      "BM25 10.9% → — (dropped)",
      "hybrid 6.5% → — (dropped)",
      "hybrid + rerank 4.4% → — (dropped)",
      "hybrid + rerank, content only 6.7% → — (dropped)",
    ]);
    // Nothing of the selected run's is in that facet, so nothing is best.
    expect(swapped.facets[1].bars.some((bar) => bar.best)).toBe(false);
  });

  it("puts a config only the baseline has after the selected run's, in its group", () => {
    const selected = scored({ b: [0.9, 0.9], c: [0.8, 0.8] });
    const baseline = scored({ a: [0.7, 0.7], b: [0.95, 0.95] });
    expect(paired(chartModel(selected, 20, baseline))).toEqual([
      [
        "b 5.0% → 10.0% (both) best",
        "c — → 20.0% (new)",
        "a 30.0% → — (dropped)",
      ],
    ]);
  });

  it("places a config both runs have where the selected run puts it", () => {
    const moved = {
      ...FIRST_COOKBOOK_DOC,
      configs: {
        semantic_noncontextual: {
          ...(FIRST_COOKBOOK_DOC.configs as Record<string, object>)
            .semantic_noncontextual,
          index: "contextual",
        },
      },
    };
    const model = chartModel(COOKBOOK_DOC, 20, moved);
    expect(
      model.facets.map((facet) =>
        facet.bars
          .filter((bar) => bar.status === "both")
          .map((bar) => `${bar.key} in ${facet.key}`),
      ),
    ).toEqual([["semantic_noncontextual in noncontextual"], []]);
  });

  it("gives the paired bars no fill of their own, so each run's bar keeps its color", () => {
    const bars = chartModel(COOKBOOK_DOC, 20, FIRST_COOKBOOK_DOC).facets.flatMap(
      (facet) => facet.bars,
    );
    expect(bars).toHaveLength(8);
    // Recharts spreads a row over its bars' props: even `fill: undefined`
    // would override the <Bar>'s own fill.
    expect(bars.some((bar) => "fill" in bar)).toBe(false);
    // One run alone still colors each bar by its row.
    const alone = chartModel(COOKBOOK_DOC, 20).facets[0].bars[0];
    expect(alone.fill).toBe("var(--color-six)");
    expect("baseline" in alone || "status" in alone).toBe(false);
  });

  it("keeps the selected run's numbers for the tooltip, and the pair's", () => {
    const [semantic] = chartModel(COOKBOOK_DOC, 20, FIRST_COOKBOOK_DOC)
      .facets[0].bars;
    expect(semantic).toEqual<ChartBar>({
      key: "semantic_noncontextual",
      label: "semantic",
      six: true,
      failed: expect.closeTo(15.7402, 4),
      recall: 0.8425979262672812,
      pass: 0.8064516129032258,
      perQuestion: 11.07 / 248,
      best: false,
      baseline: expect.closeTo(15.7402, 4),
      status: "both",
    });
    const [dropped] = chartModel(FIRST_COOKBOOK_DOC, 20, COOKBOOK_DOC)
      .facets[1].bars;
    expect(dropped).toMatchObject({
      label: "semantic",
      failed: null,
      recall: null,
      pass: null,
      perQuestion: null,
      status: "dropped",
    });
  });

  it("names the two runs by their save times", () => {
    expect(chartModel(COOKBOOK_DOC, 20, FIRST_COOKBOOK_DOC).comparison).toEqual(
      {
        baseline: "2026-12-02 21:54 (baseline)",
        selected: "2026-12-03 22:40 (selected)",
        baselineLacksK: false,
      },
    );
    expect(chartModel(COOKBOOK_DOC, 20).comparison).toBeNull();
    const untimed = { ...FIRST_COOKBOOK_DOC, timestamp: undefined };
    expect(chartModel(untimed, 20, untimed).comparison).toMatchObject({
      baseline: "Baseline",
      selected: "Selected",
    });
  });

  it("puts both runs on one value axis", () => {
    const selected = scored({ a: [0.96, 0.96] });
    const baseline = scored({ a: [0.82, 0.82] });
    expect(chartModel(selected, 20).max).toBe(5);
    expect(chartModel(selected, 20, baseline).max).toBe(20);
    // A dropped bar counts too.
    const gone = scored({ b: [0.82, 0.82] });
    expect(chartModel(selected, 20, gone).max).toBe(20);
  });

  it("keeps k the selected run's, and says when the baseline has no scores there", () => {
    const chatty = {
      ...FIRST_COOKBOOK_DOC,
      k_values: [1, 3, 5],
      configs: {
        semantic_noncontextual: {
          label: "semantic",
          index: "noncontextual",
          recall: { "1": 0.5, "3": 0.7, "5": 0.8 },
        },
      },
    };
    const model = chartModel(COOKBOOK_DOC, 20, chatty);
    expect(model.k).toBe(20);
    expect(model.kValues).toEqual([5, 10, 20]);
    expect(model.comparison?.baselineLacksK).toBe(true);
    expect(paired(model)[0][0]).toBe("semantic — → 15.7% (both)");
    expect(chartSubtitle(model)).toBe(
      "Share of golden chunks missing from each configuration's top 20, averaged over 248 questions (1 − recall@20). Lower is better. The baseline run records no recall@20, so only the selected run's bars are drawn.",
    );
    // At a k both have, it draws.
    expect(chartModel(COOKBOOK_DOC, 5, chatty).comparison?.baselineLacksK).toBe(
      false,
    );
  });

  it("counts the questions and chunks only when both runs agree", () => {
    expect(chartModel(COOKBOOK_DOC, 20, FIRST_COOKBOOK_DOC)).toMatchObject({
      questions: 248,
      chunks: 737,
    });
    const other = { ...FIRST_COOKBOOK_DOC, n_queries: 200, chunks_ingested: 9 };
    const model = chartModel(COOKBOOK_DOC, 20, other);
    expect(model).toMatchObject({ questions: null, chunks: null });
    expect(chartSubtitle(model)).toBe(
      "Share of golden chunks missing from each configuration's top 20 (1 − recall@20). Lower is better.",
    );
  });

  it("is all zero only when every run that measured a config found everything", () => {
    const both = chartModel(SATURATED_DOC, 20, SATURATED_DOC);
    expect(both.allZero).toBe(true);
    expect(allZeroNotice(both)).toEqual({
      lead: "Every configuration found every golden chunk in its top 20, in both runs.",
      body: "Failed retrievals are 0.0% for all 8 configs across the two runs, so neither can tell the strategies apart. Each asked 20 questions over 16 chunks.",
    });
    expect(chartModel(SATURATED_DOC, 20, COOKBOOK_DOC).allZero).toBe(false);
    expect(chartModel(COOKBOOK_DOC, 20, SATURATED_DOC).allZero).toBe(false);
    // A config one run lacks counts only where it was measured.
    const fewer = scored({ a: [1, 1] });
    const more = scored({ a: [1, 1], b: [1, 1] });
    expect(chartModel(more, 20, fewer).allZero).toBe(true);
    // A baseline with no number for a shared config isn't a zero.
    const blank = scored({ a: { recall: {} } });
    expect(chartModel(fewer, 20, blank).allZero).toBe(false);
  });
});

describe("barSummary", () => {
  it("reads one bar, or both runs' bars of a pair", () => {
    const [alone] = chartModel(COOKBOOK_DOC, 20).facets[0].bars;
    expect(barSummary(alone)).toBe("semantic 15.7%");
    const model = chartModel(COOKBOOK_DOC, 20, FIRST_COOKBOOK_DOC);
    expect(barSummary(model.facets[0].bars[0])).toBe(
      "semantic: baseline 15.7%, selected 15.7%",
    );
    expect(barSummary(model.facets[1].bars[3])).toBe(
      "hybrid + rerank: new, selected 4.4%",
    );
    const swapped = chartModel(FIRST_COOKBOOK_DOC, 20, COOKBOOK_DOC);
    expect(barSummary(swapped.facets[1].bars[1])).toBe(
      "BM25: dropped, baseline 10.9%",
    );
  });
});

describe("compareTable", () => {
  it("sets each config's scores at k side by side, baseline, selected and Δ", () => {
    const table = compareTable(COOKBOOK_DOC, FIRST_COOKBOOK_DOC, 20);
    expect(table.columns).toEqual([
      { label: "Configuration" },
      { label: "recall@20 baseline", numeric: true, dim: true },
      { label: "recall@20 selected", numeric: true },
      { label: "Δ recall@20", numeric: true },
      { label: "pass@20 baseline", numeric: true, dim: true },
      { label: "pass@20 selected", numeric: true },
      { label: "Δ pass@20", numeric: true },
    ]);
    expect(table.title).toBe("Recall and pass@20, side by side");
    expect(outline(table)).toEqual([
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
    const cells = table.rows.map((row) => row.cells.map(cellText));
    // Shared configs scored the same in both runs; the contextual ones are new.
    expect(cells[1]).toEqual([
      "semantic",
      "0.843",
      "0.843",
      "+0.000",
      "0.806",
      "0.806",
      "+0.000",
    ]);
    expect(cells[6]).toEqual([
      "BM25",
      DASH,
      "0.891",
      "new",
      DASH,
      "0.863",
      "new",
    ]);
  });

  it("marks a config only the baseline has dropped", () => {
    const table = compareTable(FIRST_COOKBOOK_DOC, COOKBOOK_DOC, 5);
    expect(table.rows[5].cells).toEqual([
      "semantic",
      "0.772",
      DASH,
      "dropped",
      "0.738",
      DASH,
      "dropped",
    ]);
    expect(table.title).toBe("Recall and pass@5, side by side");
    expect(table.notes[0]).toMatch(
      /^Baseline 2026-12-03 22:40 → selected 2026-12-02 21:54\. /,
    );
  });

  it("signs Δ, to three decimals, toned by which way the score moved", () => {
    const baseline = scored({
      up: [0.85, 0.5],
      down: [0.85, 0.5],
      still: [0.85, 0.5],
      nudge: [0.85, 0.5],
    });
    const selected = scored({
      up: [0.9, 0.5625],
      down: [0.8, 0.4375],
      still: [0.85, 0.5],
      nudge: [0.8501, 0.4999],
    });
    const rows = compareTable(selected, baseline, 20).rows.slice(1);
    expect(rows.map((row) => [row.cells[3], row.cells[6]])).toEqual([
      [
        { text: "+0.050", tone: "better" },
        { text: "+0.062", tone: "better" },
      ],
      // A minus sign, not a hyphen.
      [
        { text: "−0.050", tone: "worse" },
        { text: "−0.062", tone: "worse" },
      ],
      // No change, and a change too small to print, read +0.000, untoned.
      ["+0.000", "+0.000"],
      ["+0.000", "+0.000"],
    ]);
    expect(rows.map((row) => cellTone(row.cells[3]))).toEqual([
      "better",
      "worse",
      undefined,
      undefined,
    ]);
  });

  it("shows a dash for a score either run has no number for", () => {
    const baseline = scored({ a: { recall: at(0.5, 0.5, 0.5) } });
    const selected = scored({ a: { pass: at(0.5, 0.5, 0.5) } });
    expect(compareTable(selected, baseline, 20).rows[1].cells).toEqual([
      "a",
      "0.500",
      DASH,
      DASH,
      DASH,
      "0.500",
      DASH,
    ]);
  });

  it("names the two runs and says how rows pair, and when the baseline has no scores at k", () => {
    const pairing =
      "Rows pair the two runs by config key. Δ is selected − baseline, so up is better.";
    const note = `Baseline 2026-12-02 21:54 → selected 2026-12-03 22:40. ${pairing}`;
    expect(compareTable(COOKBOOK_DOC, FIRST_COOKBOOK_DOC, 20).notes).toEqual([
      note,
    ]);
    const chatty = { ...FIRST_COOKBOOK_DOC, k_values: [1, 3, 5] };
    expect(compareTable(COOKBOOK_DOC, chatty, 20).notes).toEqual([
      note,
      "The baseline run records no scores at k = 20, so its columns are dashes.",
    ]);
    // A file without a save time can't be named by one: the line says only how rows pair.
    const untimed = { ...FIRST_COOKBOOK_DOC, timestamp: undefined };
    expect(compareTable(COOKBOOK_DOC, untimed, 20).notes).toEqual([pairing]);
  });

  it("lists configs that name no listed group after the groups, and skips an empty group", () => {
    const selected = {
      ...scored({ a: [0.9, 0.9] }),
      indexes: [
        { key: "late_chunking", label: "late-chunking index" },
        { key: "contextual", label: "contextual index" },
      ],
    };
    const baseline = {
      ...scored({}),
      configs: { stray: { label: "stray", index: "nowhere", recall: at(1, 1, 1) } },
    };
    expect(outline(compareTable(selected, baseline, 20))).toEqual([
      "[contextual index]",
      "  a",
      "stray",
    ]);
    // The chart leaves the stray config out.
    expect(
      chartModel(selected, 20, baseline).facets.map((facet) => facet.key),
    ).toEqual(["contextual"]);
  });
});

describe("cellText and cellTone", () => {
  it("read a plain cell and a toned one alike", () => {
    expect(cellText("0.843")).toBe("0.843");
    expect(cellTone("0.843")).toBeUndefined();
    expect(cellText({ text: "+0.050", tone: "better" })).toBe("+0.050");
    expect(cellTone({ text: "−0.050", tone: "worse" })).toBe("worse");
    expect(cellTone({ text: "+0.000" })).toBeUndefined();
  });
});
