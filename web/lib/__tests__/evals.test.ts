import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { EvalRun } from "@/lib/api";
import {
  allZeroNotice,
  axisTick,
  barSummary,
  cellRepeat,
  cellText,
  cellTone,
  changesCompare,
  changesRun,
  chartModel,
  chartNotice,
  chartSubtitle,
  chatTables,
  compareCandidates,
  compareNote,
  compareOptions,
  compareTable,
  comparisonTables,
  configsTable,
  cookbookNotes,
  DASH,
  docBadges,
  EVALS_PATH,
  evalsHref,
  fixed,
  formatRunTime,
  graphTables,
  keptCompare,
  ocrTables,
  percent,
  pickCompare,
  pickK,
  pickRun,
  readEvalsParams,
  rerankCapNote,
  runBadges,
  runOptionLabel,
  runTables,
  runTag,
  sweepTable,
  tableSections,
  type ChartBar,
  type ChartModel,
  type ComparedRuns,
  type EvalsParams,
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

describe("changesRun", () => {
  const RUNS = [COOKBOOK, GRAPH, OLD_MATRIX];
  const asking = (name: string | null): EvalsParams => ({
    run: name,
    compare: null,
    k: null,
  });

  it("pins the run shown in place of a ?run= that names no saved run", () => {
    // /evals?run=…-cookbok (a typo) shows the default under a notice; picking
    // that run writes its name over the typo, which clears the notice.
    const requested = asking("20261203T224004Z-cookbok");
    const shown = pickRun(RUNS, requested.run)!;
    expect(shown).toBe(COOKBOOK);
    expect(changesRun(requested, shown, COOKBOOK.name)).toBe(true);
    expect(changesRun(requested, shown, GRAPH.name)).toBe(true);
  });

  it("pins the only saved run, one without a chart, in place of a stale name", () => {
    // No compare or k control shows for it: the run picker is the only way out.
    const requested = asking("nope");
    const shown = pickRun([GRAPH], requested.run)!;
    expect(shown).toBe(GRAPH);
    expect(changesRun(requested, shown, GRAPH.name)).toBe(true);
  });

  it("leaves the URL as it is for the run it asks for", () => {
    expect(changesRun(asking(GRAPH.name), GRAPH, GRAPH.name)).toBe(false);
    // Bare /evals asks for the default run: the run it shows.
    expect(changesRun(asking(null), COOKBOOK, COOKBOOK.name)).toBe(false);
  });

  it("moves to any other run", () => {
    expect(changesRun(asking(GRAPH.name), GRAPH, COOKBOOK.name)).toBe(true);
    expect(changesRun(asking(null), COOKBOOK, OLD_MATRIX.name)).toBe(true);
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

/**
 * A table's cells as the terminal prints them: a value the row above
 * already shows is blank, as the CLI leaves it.
 */
function terminal(table: RunTable | null | undefined): string[][] {
  return (table?.rows ?? []).map((row) =>
    row.cells.map((cell) => (cellRepeat(cell) ? "" : cellText(cell))),
  );
}

// ── Each kind's file, as tests/unit/test_cli_eval.py builds it ────────────

/** A score block at one k, as that module's `_scores` writes it: pass is recall + 0.005. */
function scores(k: number, recall: number) {
  return { recall: { [k]: recall }, pass: { [k]: recall + 0.005 } };
}

/** The strategies the chunker sweep measures, by key, as the strategy table labels them. */
const SWEPT = {
  semantic: "semantic",
  bm25: "BM25",
  hybrid: "hybrid",
  hybrid_rerank: "hybrid + rerank",
  hybrid_rerank_content_only: "hybrid + rerank, content only",
};

/** One chunker of a sweep: each swept strategy, the nth scoring `base` + n / 100 at k = 5. */
function sweptChunker(
  chunks: number,
  seconds: number,
  unresolved: string[],
  base: number,
) {
  return {
    chunks,
    ingest_seconds: seconds,
    unresolved_facts: unresolved,
    configs: Object.fromEntries(
      Object.entries(SWEPT).map(([key, label], position) => [
        key,
        {
          label,
          index: "contextual",
          six: key !== "bm25" && key !== "hybrid_rerank_content_only",
          seconds: 2.2,
          ...scores(5, base + position / 100),
        },
      ]),
    ),
  };
}

/** A matrix run with a chunker sweep, as `matrix_doc()` builds one, cut to one config. */
const MATRIX_DOC: RunDocument = {
  kind: "retrieval_matrix",
  n_queries: 11,
  k_values: [5],
  chunks_ingested: 42,
  indexes: [{ key: "contextual", label: "contextual index" }],
  configs: {
    hybrid_rerank_contextual: {
      label: "hybrid + rerank",
      index: "contextual",
      six: true,
      seconds: 11,
      ...scores(5, 0.4),
    },
  },
  rerank_max_doc_tokens: 768,
  rerank_max_query_tokens: 256,
  rerank_cap_counted_in: "tokens",
  chunker_sweep: {
    recursive_character: sweptChunker(42, 12.34, [], 0.61),
    markdown_aware: sweptChunker(39, 8.9, ["stray-fact"], 0.71),
  },
};

/** The same matrix run saved before the sweep. */
const UNSWEPT_MATRIX_DOC: RunDocument = {
  ...MATRIX_DOC,
  chunker_sweep: undefined,
};

/**
 * The fields the newest cookbook run's three notes read, as it saved them
 * (`20261203T224004Z-cookbook`): what `cookbook_doc()` adds to a run.
 */
const COOKBOOK_NOTES: RunDocument = {
  dataset: {
    repo: "anthropics/claude-cookbooks",
    commit: "ed9b068",
    documents: 90,
    chunks: 737,
  },
  chat_model: "Qwythos-9B-Claude-Mythos-5-1M-Q8_0.gguf",
  blurbs: { reused: 737, generated: 0, empty: 0, generate_seconds: 0 },
  rerank_max_doc_tokens: 768,
  rerank_max_query_tokens: 256,
  rerank_cap_counted_in: "tokens",
  rerank_docs_over_cap: { content_only: 1, content_and_blurb: 5 },
  rerank_input: {
    k: 10,
    content_and_blurb_better: 13,
    content_only_better: 2,
    tied: 233,
  },
};

/** The newest cookbook run with its notes' fields. */
const NOTED_COOKBOOK_DOC: RunDocument = { ...COOKBOOK_DOC, ...COOKBOOK_NOTES };

/** The methods a chat run measures. */
const CHAT_METHODS = ["hybrid", "reranked"];

/** One engine's slice scores per method at k = 1, as `_engine_summary` builds them. */
function engineSummary(base: number) {
  return Object.fromEntries(
    CHAT_METHODS.map((method) => [
      method,
      {
        all: scores(1, base),
        follow_up: scores(1, base + 0.05),
        // Only the kinds a fixture set holds are there.
        by_kind: { pronoun: scores(1, base + 0.1) },
      },
    ]),
  );
}

/** One saved turn, ranked the same under every method. */
function savedTurn(
  index: number,
  kind: string | null,
  query: string,
  searched: string,
  condensed: boolean,
  ranks: Record<string, number | null>,
) {
  return {
    turn: index,
    kind,
    query,
    search_query: searched,
    condensed,
    methods: Object.fromEntries(
      CHAT_METHODS.map((method) => [method, { golden_ranks: ranks }]),
    ),
  };
}

/**
 * The two conversations as one engine saved them: an engine that condenses
 * rewrites the pronoun follow-up and finds its fact at rank 2.
 */
function savedConversations(condenses: boolean) {
  return [
    {
      name: "kelp-corridor",
      turns: [
        savedTurn(
          0,
          null,
          "How long is the kelp corridor?",
          "How long is the kelp corridor?",
          false,
          { length: 1 },
        ),
        savedTurn(
          1,
          "pronoun",
          "How deep is it?",
          condenses ? "How deep is the kelp corridor?" : "How deep is it?",
          condenses,
          condenses
            ? { depth: 2, length: null }
            : { depth: null, length: null },
        ),
      ],
    },
    {
      name: "reactor",
      turns: [
        savedTurn(
          0,
          null,
          "What powers Aurora?",
          "What powers Aurora?",
          false,
          {
            power: 1,
          },
        ),
        // Neither engine rewrites this follow-up.
        savedTurn(
          1,
          "topic_shift",
          "And the backup system?",
          "And the backup system?",
          false,
          { backup: 3 },
        ),
      ],
    },
  ];
}

/** A chat-engine run, as `chat_doc()` builds one. */
const CHAT_DOC: RunDocument = {
  kind: "chat_eval",
  n_conversations: 2,
  n_turns: 4,
  n_follow_up_turns: 2,
  k_values: [1],
  retrieval_configs: CHAT_METHODS,
  chunks_ingested: 37,
  unresolved_facts: ["ghost-fact"],
  engines: {
    condense_context: {
      summary: engineSummary(0.7),
      condense: { calls: 1, mean_latency_s: 8.612, max_latency_s: 8.612 },
      conversations: savedConversations(true),
    },
    simple: {
      summary: engineSummary(0.5),
      condense: { calls: 0, mean_latency_s: null, max_latency_s: null },
      conversations: savedConversations(false),
    },
  },
  rerank_max_doc_tokens: 768,
  rerank_max_query_tokens: 256,
  rerank_cap_counted_in: "tokens",
};

/** An OCR benchmark, as `ocr_doc()` builds one. */
const OCR_DOC: RunDocument = {
  kind: "ocr_benchmark",
  k_values: [5],
  fixtures: ["scan-a.pdf", "scan-b.pdf"],
  n_scanned_queries: 4,
  engines: {
    tesseract: {
      intrinsic: {
        overall: { cer: 0.0421, wer: 0.1234, pages_per_sec: 1.52 },
      },
      retrieval: {
        unresolvable_golden_refs: [],
        methods: { semantic: scores(5, 0.75), hybrid: scores(5, 0.85) },
      },
    },
    easyocr: {
      intrinsic: {
        overall: { cer: 0.1005, wer: 0.2311, pages_per_sec: 0.44 },
      },
      retrieval: {
        unresolvable_golden_refs: ["docbbb0000000000::4"],
        methods: { semantic: scores(5, 0.5) },
      },
    },
  },
};

/** One engine of a graph run, as `_graph_engine` builds it. */
function graphEngine({
  factRecall,
  provenance,
  reported,
  build,
  incremental,
  errors = 0,
}: {
  factRecall: number;
  provenance: number | null;
  reported: number;
  build: Record<string, unknown> | null;
  incremental: Record<string, unknown> | null;
  errors?: number;
}) {
  const summary = (scale: number, questions: number) => ({
    n_queries: questions,
    fact_recall: factRecall * scale,
    provenance_recall: provenance === null ? null : provenance * scale,
    n_provenance_reported: reported,
    mean_latency_s: 12.5,
    errors,
  });
  return {
    workdir: "data/eval/graph/smoke/lightrag",
    build,
    incremental,
    session_wall_clock_s: 640,
    summary: summary(1, 3),
    by_kind: { aggregation: summary(1, 2), relation: summary(0.5, 1) },
    queries: [],
  };
}

/** A graph bake-off, as `graph_doc()` builds one: one engine with no provenance and a raised question. */
const GRAPH_DOC: RunDocument = {
  kind: "graph_eval",
  profile: "smoke",
  message_target: null,
  corpus_stem: "smoke",
  seed: 13,
  n_queries: 3,
  kinds: ["aggregation", "verification", "relation"],
  mode: null,
  skip_build: false,
  incremental_new_messages: 10,
  corpus: { messages: 226, scripted: 226, filler: 0, tapbacks: 7, threads: 10 },
  engine_versions: { lightrag: "1.5.4", graphiti: null },
  engines: {
    lightrag: graphEngine({
      factRecall: 0.667,
      provenance: 0.85,
      reported: 3,
      build: {
        messages_seen: 226,
        wall_clock_s: 310.1,
        failures: ["transcript 4 timed out after 600s"],
        stats: { entities: 9, relations: 5, communities: null },
      },
      incremental: {
        messages_seen: 236,
        wall_clock_s: 41.2,
        failures: [],
        stats: { entities: 11, relations: 6, communities: null },
      },
    }),
    graphiti: graphEngine({
      factRecall: 0.5,
      provenance: null,
      reported: 0,
      errors: 1,
      build: {
        messages_seen: 226,
        wall_clock_s: 1084.7,
        failures: [],
        stats: { entities: 10, relations: 7, communities: 4 },
      },
      incremental: null,
    }),
  },
};

/** One kind slice of a graph engine, cut to what the table reads. */
function graphSlice(
  questions: number,
  factRecall: number,
  provenance: number,
  latency: number,
) {
  return {
    n_queries: questions,
    fact_recall: factRecall,
    provenance_recall: provenance,
    mean_latency_s: latency,
  };
}

/**
 * The oldest graph run's file (`20260727T064146Z-graph`), cut to what the
 * tables read: three engines, two of them since dropped, and saved before
 * the run recorded `message_target` or `corpus_stem`.
 */
const OLD_GRAPH_DOC: RunDocument = {
  kind: "graph_eval",
  timestamp: "2026-07-27T06:41:46.437732+00:00",
  profile: "smoke",
  n_queries: 17,
  skip_build: false,
  corpus: { messages: 226, threads: 10 },
  engine_versions: { cognee: "1.4.0", graphiti: "0.29.2", lightrag: "1.5.4" },
  engines: {
    cognee: {
      build: {
        wall_clock_s: 2007.08,
        failures: [],
        stats: { entities: 67, relations: 116, communities: null },
      },
      incremental: { wall_clock_s: 394.31 },
      summary: {
        fact_recall: 0.5686,
        provenance_recall: 1,
        n_provenance_reported: 17,
        mean_latency_s: 15.6,
        errors: 0,
      },
      by_kind: {
        aggregation: graphSlice(5, 0.8, 1, 25),
        verification: graphSlice(5, 0.6333, 1, 11.17),
        relation: graphSlice(7, 0.3571, 1, 12.05),
      },
    },
    graphiti: {
      build: {
        wall_clock_s: 11547.77,
        failures: [
          "build_communities: skipped — graphiti-core 0.29.2 label_propagation has no iteration cap and oscillates on non-trivial graphs (hung 9 h on the 226-message smoke corpus)",
        ],
        stats: { entities: 54, relations: 52, communities: 0 },
      },
      incremental: { wall_clock_s: 293.76 },
      summary: {
        fact_recall: 0.3235,
        provenance_recall: 0.4412,
        n_provenance_reported: 17,
        mean_latency_s: 9.66,
        errors: 0,
      },
      by_kind: {
        aggregation: graphSlice(5, 0.3333, 0.3, 12.42),
        verification: graphSlice(5, 0.3667, 0.4, 7.18),
        relation: graphSlice(7, 0.2857, 0.5714, 9.46),
      },
    },
    lightrag: {
      build: {
        wall_clock_s: 1877.45,
        failures: [],
        stats: { entities: 52, relations: 43, communities: null },
      },
      incremental: { wall_clock_s: 140.45 },
      summary: {
        fact_recall: 0.3725,
        provenance_recall: 0.7647,
        n_provenance_reported: 17,
        mean_latency_s: 43.51,
        errors: 0,
      },
      by_kind: {
        aggregation: graphSlice(5, 0.6, 0.8, 40.54),
        verification: graphSlice(5, 0.2667, 0.8, 36.34),
        relation: graphSlice(7, 0.2857, 0.7143, 50.76),
      },
    },
  },
};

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

  it("opens a matrix run's chunker sweep, collapsed, after its configs table", () => {
    expect(runTables(MATRIX_DOC)).toEqual([
      configsTable(MATRIX_DOC),
      sweepTable(MATRIX_DOC),
    ]);
    expect(runTables(MATRIX_DOC)[1].collapsed).toBe(true);
    // A run from before the sweep has its configs table alone.
    expect(runTables(UNSWEPT_MATRIX_DOC)).toEqual([
      configsTable(UNSWEPT_MATRIX_DOC),
    ]);
  });

  it("puts what the CLI prints under the configs table under it", () => {
    const [cookbook] = runTables(NOTED_COOKBOOK_DOC);
    expect(cookbook.notes).toEqual(cookbookNotes(NOTED_COOKBOOK_DOC));
    expect(cookbook.notes).toHaveLength(3);
    // The matrix run's cap line stays under its configs table, not the
    // collapsed sweep it follows in the terminal.
    const chars = { ...MATRIX_DOC, rerank_cap_counted_in: "chars" };
    const [configs, sweep] = runTables(chars);
    expect(configs.notes).toEqual([rerankCapNote(chars)]);
    expect(sweep.notes).toEqual(sweepTable(chars)!.notes);
  });

  it("opens a chat, an ocr and a graph run as the tables the CLI prints for each", () => {
    expect(runTables(CHAT_DOC)).toEqual(chatTables(CHAT_DOC));
    expect(runTables(OCR_DOC)).toEqual(ocrTables(OCR_DOC));
    expect(runTables(GRAPH_DOC)).toEqual(graphTables(GRAPH_DOC));
    const titles = (doc: RunDocument) =>
      runTables(doc).map((table) => table.title);
    expect(titles(CHAT_DOC)).toEqual([
      "Chat-engine eval — 2 conversations, 4 turns (2 follow-ups), 37 chunks",
      "Follow-up turns — best golden rank under 'reranked'",
    ]);
    expect(titles(OCR_DOC)).toEqual([
      "OCR intrinsic quality — 2 fixture PDFs (normalized CER/WER vs ground truth)",
      "OCR retrieval impact — 4 scanned-doc queries (non-contextual ingest per engine)",
    ]);
    expect(titles(GRAPH_DOC)).toEqual([
      "GraphRAG bake-off — smoke corpus, 226 messages in 10 threads, 3 golden queries",
      "By question kind — the shapes the bake-off discriminates on",
    ]);
  });

  it("opens a kind it has never seen as its top-level fields, in file order", () => {
    // A kind from after this page: k_values, and blocks it has no table for.
    const novel: RunDocument = {
      kind: "novel_eval",
      timestamp: "2026-07-19T08:12:14.567260+00:00",
      corpus: "tests/fixtures/corpus",
      n_turns: 21,
      k_values: [5, 10],
      ingest_seconds: 223.22,
      engines: { simple: {}, condense_context: {} },
    };
    expect(runTables(novel)).toEqual([
      {
        title: "Top-level fields",
        columns: [{ label: "Field" }, { label: "Value" }],
        rows: [
          { cells: ["kind", "novel_eval"] },
          { cells: ["timestamp", "2026-07-19T08:12:14.567260+00:00"] },
          { cells: ["corpus", "tests/fixtures/corpus"] },
          { cells: ["n_turns", "21"] },
          { cells: ["ingest_seconds", "223.22"] },
        ],
        notes: ["Nested fields not shown: k_values, engines."],
      },
    ]);
    // Configs alone don't make a kind the page knows.
    expect(
      runTables({ ...OLD_MATRIX_DOC, kind: "novel_eval" }).map(
        (table) => table.title,
      ),
    ).toEqual(["Top-level fields"]);
  });

  it("opens a known kind as its fields when its file holds nothing its tables read", () => {
    for (const doc of [
      // A chat run with no methods, and one with no engines.
      { kind: "chat_eval", n_turns: 24, engines: { simple: {} } },
      { kind: "chat_eval", retrieval_configs: ["hybrid"], engines: [] },
      // An ocr run whose engines aren't objects, a graph run with none.
      { kind: "ocr_benchmark", engines: { tesseract: null } },
      { kind: "graph_eval", engines: {} },
      // A matrix run with a sweep but no configs.
      { ...MATRIX_DOC, configs: undefined },
    ]) {
      expect(runTables(doc).map((table) => table.title)).toEqual([
        "Top-level fields",
      ]);
    }
  });

  it("spells null as a dash, and true and false as the file does", () => {
    // The cap a run ran without, the build it skipped.
    const [table] = runTables({
      kind: "novel_eval",
      message_target: null,
      skip_build: true,
      contextualize: false,
    });
    expect(table.rows.map((row) => row.cells)).toEqual([
      ["kind", "novel_eval"],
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

describe("sweepTable", () => {
  it("lists each chunker's methods by label, its numbers on its first row only", () => {
    const table = sweepTable(MATRIX_DOC);
    const rows = terminal(table);
    // The method column: every swept strategy's label, once per chunker.
    expect(rows.map((row) => row[3])).toEqual([
      ...Object.values(SWEPT),
      ...Object.values(SWEPT),
    ]);
    // Strategy, chunks and ingest seconds (one decimal) lead each chunker.
    expect(
      rows.filter((row) => row[0] !== "").map((row) => row.slice(0, 3)),
    ).toEqual([
      ["recursive_character", "42", "12.3"],
      ["markdown_aware", "39", "8.9"],
    ]);
    expect(rows[0].slice(4)).toEqual(["0.610", "0.615"]);
    expect(rows[1]).toEqual(["", "", "", "BM25", "0.620", "0.625"]);
    // The blank cells still hold their values, for screen readers.
    expect(table!.rows[1].cells.slice(0, 3)).toEqual([
      { text: "recursive_character", repeat: true },
      { text: "42", repeat: true },
      { text: "12.3", repeat: true },
    ]);
  });

  it("is titled and laid out as the CLI's, and opens collapsed", () => {
    const table = sweepTable(MATRIX_DOC)!;
    expect(table.title).toBe(
      "Chunker sweep — contextual ingest per strategy, fact-anchored golden refs",
    );
    expect(table.columns).toEqual([
      { label: "Strategy", bold: true },
      { label: "Chunks", numeric: true },
      { label: "Ingest s", numeric: true },
      { label: "Method" },
      { label: "recall@5", numeric: true },
      { label: "pass@5", numeric: true, dim: true },
    ]);
    expect(table.collapsed).toBe(true);
  });

  it("names a chunker's golden facts no chunk holds, as Python prints the list", () => {
    expect(sweepTable(MATRIX_DOC)!.notes).toEqual([
      "markdown_aware: 1 golden fact(s) not found in any chunk (guaranteed misses): ['stray-fact']",
    ]);
    const quoted = {
      ...MATRIX_DOC,
      chunker_sweep: {
        semantic: sweptChunker(
          13,
          128.12,
          [
            "Moorhen's dredge",
            'say "hi"',
            "back\\slash",
            `it's "x"`,
            "tab\there",
          ],
          0.5,
        ),
      },
    };
    expect(sweepTable(quoted)!.notes).toEqual([
      `semantic: 5 golden fact(s) not found in any chunk (guaranteed misses): ["Moorhen's dredge", 'say "hi"', 'back\\\\slash', 'it\\'s "x"', 'tab\\there']`,
    ]);
  });

  it("escapes every character Python's repr() does: what str.isprintable() rejects", () => {
    // The facts, and the line Python printed for them (the CLI's
    // `f"…{data['unresolved_facts']}"`), as Python wrote both: an NBSP that
    // missed reads `\xa0`, as in the terminal, not as a plain space.
    const facts = [
      "foo\xa0bar",
      "next\x85line",
      "file\x1cseparator",
      "zero\u{200b}width",
      "\u{feff}bom",
      "thin\u{2009}space",
      "ideographic\u{3000}space",
      "line\u{2028}separator",
      "paragraph\u{2029}separator",
      "del\x7f",
      "nul\x00",
      "soft\xadhyphen",
      "caf\xe9",
      "lone\u{d800}surrogate",
      "rocket \u{1f680}",
      "tag\u{e0001}",
      "private\u{e000}",
      "unassigned\u{378}",
      `it's\xa0"x"`,
      "Moorhen's\u{200b}dredge",
      "back\\slash\ttab",
    ];
    const unprintable = {
      ...MATRIX_DOC,
      chunker_sweep: { semantic: sweptChunker(13, 128.12, facts, 0.5) },
    };
    expect(sweepTable(unprintable)!.notes).toEqual([
      "semantic: 21 golden fact(s) not found in any chunk (guaranteed misses): ['foo\\xa0bar', 'next\\x85line', 'file\\x1cseparator', 'zero\\u200bwidth', '\\ufeffbom', 'thin\\u2009space', 'ideographic\\u3000space', 'line\\u2028separator', 'paragraph\\u2029separator', 'del\\x7f', 'nul\\x00', 'soft\\xadhyphen', 'café', 'lone\\ud800surrogate', 'rocket 🚀', 'tag\\U000e0001', 'private\\ue000', 'unassigned\\u0378', 'it\\'s\\xa0\"x\"', \"Moorhen's\\u200bdredge\", 'back\\\\slash\\ttab']",
    ]);
  });

  it("prints a sweep from before the strategy table by its raw keys", () => {
    const old = {
      ...MATRIX_DOC,
      chunker_sweep: {
        recursive_character: {
          chunks: 42,
          ingest_seconds: 12.34,
          unresolved_facts: [],
          configs: { semantic: scores(5, 0.61), reranked: scores(5, 0.71) },
        },
      },
    };
    expect(terminal(sweepTable(old)).map((row) => row[3])).toEqual([
      "semantic",
      "reranked",
    ]);
  });

  it("has no table for a run without a sweep", () => {
    expect(sweepTable(UNSWEPT_MATRIX_DOC)).toBeNull();
    expect(sweepTable({ ...MATRIX_DOC, chunker_sweep: {} })).toBeNull();
    expect(sweepTable({ ...MATRIX_DOC, chunker_sweep: [] })).toBeNull();
  });
});

describe("rerankCapNote", () => {
  it("says nothing for a cap counted in tokens, or a file from before the cap", () => {
    expect(rerankCapNote(MATRIX_DOC)).toBeNull();
    expect(rerankCapNote(OLD_MATRIX_DOC)).toBeNull();
    expect(
      rerankCapNote({ ...MATRIX_DOC, rerank_max_doc_tokens: undefined }),
    ).toBeNull();
  });

  it("names a cap counted in characters, and one that changed unit mid-run", () => {
    expect(
      rerankCapNote({ ...MATRIX_DOC, rerank_cap_counted_in: "chars" }),
    ).toBe(
      "Rerank rows measured under the 768-character cap: the reranker's tokenizer did not load",
    );
    expect(rerankCapNote({ ...CHAT_DOC, rerank_cap_counted_in: "mixed" })).toBe(
      "Rerank rows measured under the 768-character, then 768-token, cap: the reranker's tokenizer loaded partway through",
    );
  });
});

describe("cookbookNotes", () => {
  it("prints the blurbs, the rerank input and the over-cap counts, in the CLI's order", () => {
    expect(cookbookNotes(NOTED_COOKBOOK_DOC)).toEqual([
      "Blurbs: Qwythos-9B-Claude-Mythos-5-1M-Q8_0.gguf · 737 cached, 0 generated",
      "Rerank input, contextual hybrid + rerank, recall@10 per question: content + blurb better on 13 · content only better on 2 · the rest tied",
      "Rerank documents over the 768-token cap: content + blurb 5 of 737 · content only 1 of 737",
    ]);
  });

  it("names the cap in the unit it counted", () => {
    const counted = (unit: string) =>
      cookbookNotes({ ...NOTED_COOKBOOK_DOC, rerank_cap_counted_in: unit })[2];
    expect(counted("chars")).toBe(
      "Rerank documents over the 768-character cap: content + blurb 5 of 737 · content only 1 of 737",
    );
    expect(counted("mixed")).toBe(
      "Rerank documents over the 768-character, then 768-token, cap: content + blurb 5 of 737 · content only 1 of 737",
    );
  });

  it("prints a model's name as it is spelled", () => {
    const notes = cookbookNotes({
      ...NOTED_COOKBOOK_DOC,
      chat_model: "qwen[q8]:rocket:.gguf",
      blurbs: { reused: 700, generated: 37 },
    });
    expect(notes[0]).toBe(
      "Blurbs: qwen[q8]:rocket:.gguf · 700 cached, 37 generated",
    );
  });

  it("leaves out each line whose fields the file lacks", () => {
    // A file from before the contextual index.
    expect(cookbookNotes(COOKBOOK_DOC)).toEqual([]);
    // The over-cap counts mean nothing without the cap they were counted against.
    expect(
      cookbookNotes({
        ...NOTED_COOKBOOK_DOC,
        rerank_cap_counted_in: undefined,
      }),
    ).toHaveLength(2);
    // A count the block doesn't hold is a dash.
    expect(
      cookbookNotes({ ...NOTED_COOKBOOK_DOC, dataset: undefined })[2],
    ).toBe(
      "Rerank documents over the 768-token cap: content + blurb 5 of — · content only 1 of —",
    );
  });
});

describe("chatTables", () => {
  it("sets the engines side by side, per method and slice, a rule between the methods", () => {
    const [summary] = chatTables(CHAT_DOC)!;
    expect(summary.columns).toEqual([
      { label: "Method", bold: true },
      { label: "Turns" },
      { label: "Engine", bold: true },
      { label: "recall@1", numeric: true },
      { label: "pass@1", numeric: true, dim: true },
    ]);
    const hybrid = [
      ["hybrid", "all turns", "condense_context", "0.700", "0.705"],
      ["", "", "simple", "0.500", "0.505"],
      ["", "follow-ups", "condense_context", "0.750", "0.755"],
      ["", "", "simple", "0.550", "0.555"],
      ["", "pronoun", "condense_context", "0.800", "0.805"],
      ["", "", "simple", "0.600", "0.605"],
    ];
    const reranked = hybrid.map((row, index) =>
      index === 0 ? ["reranked", ...row.slice(1)] : row,
    );
    expect(terminal(summary)).toEqual([...hybrid, ...reranked]);
    expect(summary.rows.map((row) => row.section === true)).toEqual([
      ...hybrid.map(() => false),
      ...reranked.map((_, index) => index === 0),
    ]);
    expect(tableSections(summary.rows).map((rows) => rows.length)).toEqual([
      6, 6,
    ]);
  });

  it("takes the slices after the first two from by_kind, in file order, each where an engine has it", () => {
    const engines = CHAT_DOC.engines as Record<string, Record<string, unknown>>;
    const withKinds = (byKind: Record<string, unknown>) => ({
      ...engines.condense_context,
      summary: {
        reranked: {
          all: scores(1, 0.7),
          follow_up: scores(1, 0.75),
          by_kind: byKind,
        },
      },
    });
    const doc = {
      ...CHAT_DOC,
      retrieval_configs: ["reranked"],
      engines: {
        condense_context: withKinds({
          topic_shift: scores(1, 0.9),
          pronoun: scores(1, 0.8),
        }),
        // An engine with only one of the kinds: no row for the other.
        simple: withKinds({ pronoun: scores(1, 0.6) }),
      },
    };
    expect(terminal(chatTables(doc)![0]).map((row) => row.slice(0, 3))).toEqual(
      [
        ["reranked", "all turns", "condense_context"],
        ["", "", "simple"],
        ["", "follow-ups", "condense_context"],
        ["", "", "simple"],
        ["", "topic_shift", "condense_context"],
        ["", "pronoun", "condense_context"],
        ["", "", "simple"],
      ],
    );
  });

  it("ranks each follow-up per engine, with the rewrite it searched with", () => {
    const [, detail] = chatTables(CHAT_DOC)!;
    expect(detail.title).toBe(
      "Follow-up turns — best golden rank under 'reranked'",
    );
    expect(detail.columns).toEqual([
      { label: "Conversation", bold: true },
      { label: "Kind", dim: true },
      { label: "Follow-up" },
      { label: "condense_context", numeric: true },
      { label: "simple", numeric: true },
      { label: "Searched with" },
    ]);
    // The first turn of each conversation is no follow-up; a golden fact
    // in no engine's top k is a dash, and so is a turn nobody rewrote.
    expect(terminal(detail)).toEqual([
      [
        "kelp-corridor",
        "pronoun",
        "How deep is it?",
        "2",
        DASH,
        "How deep is the kelp corridor?",
      ],
      ["reactor", "topic_shift", "And the backup system?", "3", "3", DASH],
    ]);
  });

  it("names each rewrite by its engine when more than one rewrote, and cuts the words as the CLI does", () => {
    const engines = CHAT_DOC.engines as Record<string, Record<string, unknown>>;
    const rewritten = (query: string, searched: string) => ({
      ...engines.simple,
      conversations: [
        {
          name: "kelp-corridor",
          turns: [
            savedTurn(0, null, "Q?", "Q?", false, { a: 1 }),
            savedTurn(1, "elliptical", query, searched, true, { a: 4, b: 2 }),
          ],
        },
      ],
    });
    const long = `What about   the\nsecond corridor's depth, at ${"low ".repeat(10)}tide?`;
    const doc = {
      ...CHAT_DOC,
      engines: {
        condense_context: rewritten(
          long,
          `How deep is the 🌊 corridor ${"x".repeat(90)}`,
        ),
        simple: rewritten(long, "How deep is the second corridor?"),
      },
    };
    const [row] = terminal(chatTables(doc)![1]);
    // Python's cut, trailing space and all.
    expect(row[2]).toBe("What about the second corridor's depth, at low …");
    expect(Array.from(row[2])).toHaveLength(48);
    expect(row.slice(3, 5)).toEqual(["2", "2"]);
    const [first, second] = row[5].split("\n");
    expect(first).toMatch(
      /^condense_context: How deep is the 🌊 corridor x+…$/,
    );
    // Cut at 80 characters, the wave one of them.
    expect(Array.from(first.slice("condense_context: ".length))).toHaveLength(
      80,
    );
    expect(second).toBe("simple: How deep is the second corridor?");
  });

  it("collapses whitespace as Python's str.split() does, not as JavaScript's \\s", () => {
    const engines = CHAT_DOC.engines as Record<string, Record<string, unknown>>;
    // One engine that searched with the turn's own words.
    const asked = (words: string): RunDocument => ({
      ...CHAT_DOC,
      engines: {
        condense_context: {
          ...engines.condense_context,
          conversations: [
            {
              name: "kelp-corridor",
              turns: [
                savedTurn(0, null, "Q?", "Q?", false, { a: 1 }),
                savedTurn(1, "pronoun", words, words, true, { a: 2 }),
              ],
            },
          ],
        },
      },
    });
    // Each text, then the CLI's `_snippet` of it at 48 characters (the
    // follow-up) and at 80 (what it searched with), as Python printed them.
    const cases: [string, string, string][] = [
      // U+001C–U+001F and U+0085 are whitespace to Python, not to \s.
      [
        "How\x1cdeep\x1dis\x1ethe\x1fkelp\x85corridor?",
        "How deep is the kelp corridor?",
        "How deep is the kelp corridor?",
      ],
      // U+FEFF is whitespace to \s, not to Python.
      [
        "\u{feff}How deep is it?\u{feff}",
        "\u{feff}How deep is it?\u{feff}",
        "\u{feff}How deep is it?\u{feff}",
      ],
      // Both split on these; neither on U+200B.
      [
        "a\xa0b\u{3000}c\u{2028}d\u{2029}e\u{200b}f",
        "a b c d e\u{200b}f",
        "a b c d e\u{200b}f",
      ],
      // The cut counts what the collapse left.
      [
        Array(12).fill("word").join("\x85"),
        "word word word word word word word word word wo…",
        "word word word word word word word word word word word word",
      ],
    ];
    for (const [words, followUp, searched] of cases) {
      const [row] = terminal(chatTables(asked(words))![1]);
      expect([row[2], row[4]]).toEqual([followUp, searched]);
    }
  });

  it("scores the follow-ups under the first method when the run has no reranked one", () => {
    const doc = { ...CHAT_DOC, retrieval_configs: ["hybrid", "semantic"] };
    expect(chatTables(doc)![1].title).toBe(
      "Follow-up turns — best golden rank under 'hybrid'",
    );
  });

  it("says what each engine's condenser did, then the facts no chunk holds, then the cap", () => {
    expect(chatTables(CHAT_DOC)![1].notes).toEqual([
      "condense_context: 1 condense call(s), mean 8.612 s, max 8.612 s",
      "simple: no condense calls",
      "1 golden fact(s) not found in any chunk (guaranteed misses): ['ghost-fact']",
    ]);
    const chars = {
      ...CHAT_DOC,
      unresolved_facts: [],
      rerank_cap_counted_in: "chars",
    };
    expect(chatTables(chars)![1].notes).toEqual([
      "condense_context: 1 condense call(s), mean 8.612 s, max 8.612 s",
      "simple: no condense calls",
      "Rerank rows measured under the 768-character cap: the reranker's tokenizer did not load",
    ]);
  });

  it("has no tables without an engine or a method to show", () => {
    expect(chatTables({ ...CHAT_DOC, engines: {} })).toBeNull();
    expect(chatTables({ ...CHAT_DOC, retrieval_configs: [] })).toBeNull();
    expect(
      chatTables({ ...CHAT_DOC, retrieval_configs: undefined }),
    ).toBeNull();
  });

  it("fills what a file doesn't hold with a dash, never an error", () => {
    const tables = chatTables({
      kind: "chat_eval",
      retrieval_configs: ["hybrid"],
      engines: { simple: { conversations: [{ turns: [{ turn: 1 }, "?"] }] } },
    })!;
    expect(tables[0].title).toBe(
      "Chat-engine eval — — conversations, — turns (— follow-ups), — chunks",
    );
    expect(terminal(tables[0])).toEqual([]);
    expect(terminal(tables[1])).toEqual([[DASH, DASH, DASH, DASH, DASH]]);
    expect(tables[1].notes).toEqual([]);
  });
});

describe("ocrTables", () => {
  it("lists each engine's CER and WER to four decimals, and its pages per second", () => {
    const [intrinsic] = ocrTables(OCR_DOC)!;
    expect(intrinsic.columns).toEqual([
      { label: "Engine", bold: true },
      { label: "CER", numeric: true },
      { label: "WER", numeric: true },
      { label: "Pages/s", numeric: true },
    ]);
    expect(terminal(intrinsic)).toEqual([
      ["tesseract", "0.0421", "0.1234", "1.520"],
      ["easyocr", "0.1005", "0.2311", "0.440"],
    ]);
    expect(intrinsic.notes).toEqual([]);
  });

  it("lists each engine's recall per method, and the golden refs it couldn't resolve", () => {
    const [, retrieval] = ocrTables(OCR_DOC)!;
    expect(retrieval.columns).toEqual([
      { label: "Engine", bold: true },
      { label: "Method" },
      { label: "recall@5", numeric: true },
    ]);
    expect(terminal(retrieval)).toEqual([
      ["tesseract", "semantic", "0.750"],
      ["tesseract", "hybrid", "0.850"],
      ["easyocr", "semantic", "0.500"],
    ]);
    expect(retrieval.notes).toEqual([
      "easyocr: 1 golden ref(s) unresolvable under this engine's chunk boundaries (counted as misses): ['docbbb0000000000::4']",
    ]);
  });

  it("counts the fixtures however the file lists them", () => {
    const title = (fixtures: unknown) =>
      ocrTables({ ...OCR_DOC, fixtures })![0].title;
    // The saved runs key them by name, with their page counts.
    expect(
      title({ "moorhen_dredging_memo.pdf": 1, "breakwater_survey.pdf": 2 }),
    ).toBe(
      "OCR intrinsic quality — 2 fixture PDFs (normalized CER/WER vs ground truth)",
    );
    expect(title(undefined)).toBe(
      "OCR intrinsic quality — — fixture PDFs (normalized CER/WER vs ground truth)",
    );
  });

  it("has no tables without an engine to show", () => {
    expect(ocrTables({ ...OCR_DOC, engines: undefined })).toBeNull();
  });
});

describe("graphTables", () => {
  it("has one row per engine, with a dash for every number it doesn't report", () => {
    const [headline] = graphTables(GRAPH_DOC)!;
    expect(headline.columns).toEqual([
      { label: "Engine", bold: true },
      { label: "Version", dim: true },
      { label: "Index s", numeric: true },
      { label: "E/R/C", numeric: true, dim: true },
      { label: "Δ index s", numeric: true },
      { label: "Fact recall", numeric: true },
      { label: "Provenance", numeric: true },
      { label: "Query s", numeric: true },
      { label: "Fail", numeric: true, dim: true },
    ]);
    // A failed build and a raised question each count as a failure.
    expect(terminal(headline)).toEqual([
      [
        "lightrag",
        "1.5.4",
        "310.1",
        "9/5/—",
        "41.2",
        "0.667",
        "0.850",
        "12.5",
        "1",
      ],
      ["graphiti", DASH, "1084.7", "10/7/4", DASH, "0.500", DASH, "12.5", "1"],
    ]);
  });

  it("splits each engine's scores by question kind", () => {
    const [, slices] = graphTables(GRAPH_DOC)!;
    expect(slices.columns.map((column) => column.label)).toEqual([
      "Engine",
      "Kind",
      "Queries",
      "Fact recall",
      "Provenance",
      "Query s",
    ]);
    expect(terminal(slices)).toEqual([
      ["lightrag", "aggregation", "2", "0.667", "0.850", "12.5"],
      ["", "relation", "1", "0.334", "0.425", "12.5"],
      ["graphiti", "aggregation", "2", "0.500", DASH, "12.5"],
      ["", "relation", "1", "0.250", DASH, "12.5"],
    ]);
  });

  it("says which engine surfaced no provenance, failed to index, or raised", () => {
    expect(graphTables(GRAPH_DOC)![1].notes).toEqual([
      "lightrag: 1 indexing failure(s), first: transcript 4 timed out after 600s",
      "graphiti: surfaced no message provenance on any question — reported as null, not zero",
      "graphiti: 1 query(ies) raised",
    ]);
  });

  it("says when the run was capped, and only then", () => {
    const capped = {
      ...GRAPH_DOC,
      profile: "full",
      message_target: 1000,
      corpus_stem: "full-mt1000",
    };
    expect(graphTables(capped)![1].notes.at(-1)).toBe(
      "--message-target 1000: a capped slice of the full corpus ('full-mt1000'), comparable only to runs over the same corpus",
    );
    const notes = (doc: RunDocument) => graphTables(doc)![1].notes.join("\n");
    expect(notes(GRAPH_DOC)).not.toContain("--message-target");
    // A file from before the cap doesn't record it.
    const before = {
      ...GRAPH_DOC,
      message_target: undefined,
      corpus_stem: undefined,
    };
    expect(notes(before)).not.toContain("--message-target");
  });

  it("leaves a build the run skipped out, and says it reused the graphs", () => {
    const engines = GRAPH_DOC.engines as Record<
      string,
      Record<string, unknown>
    >;
    const skipped = {
      ...GRAPH_DOC,
      skip_build: true,
      engines: Object.fromEntries(
        Object.entries(engines).map(([engine, data]) => [
          engine,
          { ...data, build: null, incremental: null },
        ]),
      ),
    };
    const [headline, slices] = graphTables(skipped)!;
    expect(terminal(headline)).toEqual([
      ["lightrag", "1.5.4", DASH, "—/—/—", DASH, "0.667", "0.850", "12.5", "0"],
      ["graphiti", DASH, DASH, "—/—/—", DASH, "0.500", DASH, "12.5", "1"],
    ]);
    expect(slices.notes.at(-1)).toBe(
      "--skip-build: reused each engine's existing graph",
    );
  });

  it("opens a file that still carries cognee and graphiti with all three engines", () => {
    const [headline, slices] = graphTables(OLD_GRAPH_DOC)!;
    expect(headline.title).toBe(
      "GraphRAG bake-off — smoke corpus, 226 messages in 10 threads, 17 golden queries",
    );
    // What the CLI printed for the same file.
    expect(terminal(headline)).toEqual([
      [
        "cognee",
        "1.4.0",
        "2007.1",
        "67/116/—",
        "394.3",
        "0.569",
        "1.000",
        "15.6",
        "0",
      ],
      [
        "graphiti",
        "0.29.2",
        "11547.8",
        "54/52/0",
        "293.8",
        "0.324",
        "0.441",
        "9.7",
        "1",
      ],
      [
        "lightrag",
        "1.5.4",
        "1877.5",
        "52/43/—",
        "140.4",
        "0.372",
        "0.765",
        "43.5",
        "0",
      ],
    ]);
    expect(terminal(slices).map((row) => row.slice(0, 2))).toEqual([
      ["cognee", "aggregation"],
      ["", "verification"],
      ["", "relation"],
      ["graphiti", "aggregation"],
      ["", "verification"],
      ["", "relation"],
      ["lightrag", "aggregation"],
      ["", "verification"],
      ["", "relation"],
    ]);
    expect(terminal(slices)[2]).toEqual([
      "",
      "relation",
      "7",
      "0.357",
      "1.000",
      "12.1",
    ]);
    // The failure is cut to 80 characters; the file records no cap.
    expect(slices.notes).toEqual([
      "graphiti: 1 indexing failure(s), first: build_communities: skipped — graphiti-core 0.29.2 label_propagation has no iter…",
    ]);
  });

  it("has no tables without an engine to show", () => {
    expect(graphTables({ ...GRAPH_DOC, engines: { lightrag: 3 } })).toBeNull();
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

  it("starts a section at a row that opens one, the CLI's rule", () => {
    const rule: RunRow = { cells: ["c"], section: true };
    const rows = [loose("a"), loose("b"), rule, loose("d")];
    expect(tableSections(rows)).toEqual([rows.slice(0, 2), rows.slice(2)]);
    // A rule under a heading ends the heading's section.
    const headed = [heading("A"), grouped("a1"), { ...rule, indent: true }];
    expect(tableSections(headed)).toEqual([headed.slice(0, 2), [headed[2]]]);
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
      body: "Showing the tables the CLI prints for this kind.",
    });
    const ocr = run({ name: "20260711T172924Z-ocr", kind: "ocr_benchmark" });
    expect(chartNotice(ocr, { kind: "ocr_benchmark" })?.lead).toBe(
      "ocr runs have no chart.",
    );
  });

  /** The notice of a matrix or cookbook run whose file records no k values. */
  const NO_K_NOTICE = {
    lead: "No chart for this run.",
    body: "Its file records no k values, so there is no recall@k to draw. Showing this run's top-level fields.",
  };

  it("says a matrix or cookbook run with no k values has nothing to draw", () => {
    // The API calls none of these chartable (its is_chartable reads k values
    // as kValues does), so the list shows each as table only; and with no k
    // there is no configs table either, so the file's fields show.
    const listed = { ...COOKBOOK, chartable: false };
    const unset = Object.fromEntries(
      Object.entries(COOKBOOK_DOC).filter(([key]) => key !== "k_values"),
    );
    for (const doc of [
      unset,
      { ...COOKBOOK_DOC, k_values: [] },
      { ...COOKBOOK_DOC, k_values: [true] },
      { ...COOKBOOK_DOC, k_values: ["5"] },
      { ...COOKBOOK_DOC, k_values: [null] },
    ]) {
      expect(runTables(doc).map((table) => table.title)).toEqual([
        "Top-level fields",
      ]);
      expect(chartNotice(listed, doc)).toEqual(NO_K_NOTICE);
    }
    // One from before the strategy table too: never "matrix runs have no chart".
    expect(chartNotice(OLD_MATRIX, { ...OLD_MATRIX_DOC, k_values: [] })).toEqual(
      NO_K_NOTICE,
    );
  });

  it("says the same of a run listed as chartable whose file has no k values when opened", () => {
    // Edited by hand between the two reads: the list's row is the older.
    expect(chartNotice(COOKBOOK, { ...COOKBOOK_DOC, k_values: [] })).toEqual(
      NO_K_NOTICE,
    );
  });

  it("names the tables the page draws under it, by the same rule", () => {
    // A chat, an ocr and a graph run open as the tables the CLI prints for
    // their kind, and the notice says so.
    const chat = run({ name: "20260719T081214Z-chat", kind: "chat_eval" });
    const ocr = run({ name: "20260711T172924Z-ocr", kind: "ocr_benchmark" });
    const cli: [EvalRun, RunDocument][] = [
      [chat, CHAT_DOC],
      [ocr, OCR_DOC],
      [GRAPH, GRAPH_DOC],
      [GRAPH, OLD_GRAPH_DOC],
    ];
    for (const [entry, doc] of cli) {
      expect(runTables(doc).map((table) => table.title)).not.toContain(
        "Top-level fields",
      );
      expect(chartNotice(entry, doc)?.body).toBe(
        "Showing the tables the CLI prints for this kind.",
      );
    }
    // A kind the page has never seen opens as its top-level fields, even
    // with configs, and so does a file of a known kind that holds nothing
    // its tables read; the notice says exactly that.
    const novel = run({ name: "20261204T000000Z-novel", kind: "novel_eval" });
    const fields: [EvalRun, RunDocument][] = [
      [novel, { kind: "novel_eval" }],
      [novel, { ...OLD_MATRIX_DOC, kind: "novel_eval" }],
      [chat, { kind: "chat_eval", n_turns: 24 }],
    ];
    for (const [entry, doc] of fields) {
      expect(runTables(doc).map((table) => table.title)).toEqual([
        "Top-level fields",
      ]);
      expect(chartNotice(entry, doc)).toEqual({
        lead: `${runTag(entry)} runs have no chart.`,
        body: "Showing this run's top-level fields.",
      });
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

/**
 * A comparison with `baselineDoc` as the page makes one: the two runs as
 * the list has them, by default the newest cookbook run (selected) and the
 * first (baseline), whose listed times are their files'.
 */
function versus(
  baselineDoc: RunDocument,
  baseline: EvalRun = COOKBOOK_FIRST,
  selected: EvalRun = COOKBOOK,
): ComparedRuns {
  return { selected, baseline, baselineDoc };
}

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

describe("changesCompare", () => {
  const asking = (compare: string | null): EvalsParams => ({
    run: COOKBOOK.name,
    compare,
    k: null,
  });

  it("clears a ?compare= the page ignores when None is picked", () => {
    // The picker shows None for each: unknown, another kind, the run itself,
    // a run without a chart.
    for (const ignored of [
      "nope",
      MATRIX.name,
      COOKBOOK.name,
      UNREADABLE.name,
    ]) {
      const requested = asking(ignored);
      expect(pickCompare(LISTED, COOKBOOK, requested.compare)).toBeNull();
      expect(changesCompare(requested, null), ignored).toBe(true);
    }
  });

  it("leaves the URL as it is for the comparison it asks for", () => {
    expect(changesCompare(asking(null), null)).toBe(false);
    expect(
      changesCompare(asking(COOKBOOK_FIRST.name), COOKBOOK_FIRST.name),
    ).toBe(false);
  });

  it("moves to any other comparison, or to none", () => {
    expect(changesCompare(asking(null), COOKBOOK_FIRST.name)).toBe(true);
    expect(changesCompare(asking(COOKBOOK_FIRST.name), COOKBOOK_MID.name)).toBe(
      true,
    );
    expect(changesCompare(asking(COOKBOOK_FIRST.name), null)).toBe(true);
    expect(changesCompare(asking("nope"), COOKBOOK_MID.name)).toBe(true);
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
    expect(
      paired(chartModel(COOKBOOK_DOC, 20, versus(FIRST_COOKBOOK_DOC))),
    ).toEqual([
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
    const swapped = chartModel(
      FIRST_COOKBOOK_DOC,
      20,
      versus(COOKBOOK_DOC, COOKBOOK, COOKBOOK_FIRST),
    );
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
    expect(paired(chartModel(selected, 20, versus(baseline)))).toEqual([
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
    const model = chartModel(COOKBOOK_DOC, 20, versus(moved));
    expect(
      model.facets.map((facet) =>
        facet.bars
          .filter((bar) => bar.status === "both")
          .map((bar) => `${bar.key} in ${facet.key}`),
      ),
    ).toEqual([["semantic_noncontextual in noncontextual"], []]);
  });

  it("gives the paired bars no fill of their own, so each run's bar keeps its color", () => {
    const bars = chartModel(
      COOKBOOK_DOC,
      20,
      versus(FIRST_COOKBOOK_DOC),
    ).facets.flatMap((facet) => facet.bars);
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
    const [semantic] = chartModel(COOKBOOK_DOC, 20, versus(FIRST_COOKBOOK_DOC))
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
    const [dropped] = chartModel(
      FIRST_COOKBOOK_DOC,
      20,
      versus(COOKBOOK_DOC, COOKBOOK, COOKBOOK_FIRST),
    ).facets[1].bars;
    expect(dropped).toMatchObject({
      label: "semantic",
      failed: null,
      recall: null,
      pass: null,
      perQuestion: null,
      status: "dropped",
    });
  });

  it("names the two runs by the save times the run list gives them", () => {
    expect(
      chartModel(COOKBOOK_DOC, 20, versus(FIRST_COOKBOOK_DOC)).comparison,
    ).toEqual({
      baseline: "2026-12-02 21:54 (baseline)",
      selected: "2026-12-03 22:40 (selected)",
      baselineLacksK: false,
    });
    expect(chartModel(COOKBOOK_DOC, 20).comparison).toBeNull();
    // Not by the files' own: a file without one is named all the same.
    const untimed = { ...FIRST_COOKBOOK_DOC, timestamp: undefined };
    expect(
      chartModel(untimed, 20, versus(untimed)).comparison,
    ).toMatchObject({
      baseline: "2026-12-02 21:54 (baseline)",
      selected: "2026-12-03 22:40 (selected)",
    });
  });

  it("puts both runs on one value axis", () => {
    const selected = scored({ a: [0.96, 0.96] });
    const baseline = scored({ a: [0.82, 0.82] });
    expect(chartModel(selected, 20).max).toBe(5);
    expect(chartModel(selected, 20, versus(baseline)).max).toBe(20);
    // A dropped bar counts too.
    const gone = scored({ b: [0.82, 0.82] });
    expect(chartModel(selected, 20, versus(gone)).max).toBe(20);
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
    const model = chartModel(COOKBOOK_DOC, 20, versus(chatty));
    expect(model.k).toBe(20);
    expect(model.kValues).toEqual([5, 10, 20]);
    expect(model.comparison?.baselineLacksK).toBe(true);
    expect(paired(model)[0][0]).toBe("semantic — → 15.7% (both)");
    expect(chartSubtitle(model)).toBe(
      "Share of golden chunks missing from each configuration's top 20, averaged over 248 questions (1 − recall@20). Lower is better. The baseline run records no recall@20, so only the selected run's bars are drawn.",
    );
    // At a k both have, it draws.
    expect(
      chartModel(COOKBOOK_DOC, 5, versus(chatty)).comparison?.baselineLacksK,
    ).toBe(false);
  });

  it("counts the questions and chunks only when both runs agree", () => {
    expect(
      chartModel(COOKBOOK_DOC, 20, versus(FIRST_COOKBOOK_DOC)),
    ).toMatchObject({
      questions: 248,
      chunks: 737,
    });
    const other = { ...FIRST_COOKBOOK_DOC, n_queries: 200, chunks_ingested: 9 };
    const model = chartModel(COOKBOOK_DOC, 20, versus(other));
    expect(model).toMatchObject({ questions: null, chunks: null });
    expect(chartSubtitle(model)).toBe(
      "Share of golden chunks missing from each configuration's top 20 (1 − recall@20). Lower is better.",
    );
  });

  it("is all zero only when every run that measured a config found everything", () => {
    const both = chartModel(SATURATED_DOC, 20, versus(SATURATED_DOC));
    expect(both.allZero).toBe(true);
    expect(allZeroNotice(both)).toEqual({
      lead: "Every configuration found every golden chunk in its top 20, in both runs.",
      body: "Failed retrievals are 0.0% for all 8 configs across the two runs, so neither can tell the strategies apart. Each asked 20 questions over 16 chunks.",
    });
    expect(chartModel(SATURATED_DOC, 20, versus(COOKBOOK_DOC)).allZero).toBe(
      false,
    );
    expect(chartModel(COOKBOOK_DOC, 20, versus(SATURATED_DOC)).allZero).toBe(
      false,
    );
    // A config one run lacks counts only where it was measured.
    const fewer = scored({ a: [1, 1] });
    const more = scored({ a: [1, 1], b: [1, 1] });
    expect(chartModel(more, 20, versus(fewer)).allZero).toBe(true);
    // A baseline with no number for a shared config isn't a zero.
    const blank = scored({ a: { recall: {} } });
    expect(chartModel(fewer, 20, versus(blank)).allZero).toBe(false);
  });
});

describe("barSummary", () => {
  it("reads one bar, or both runs' bars of a pair", () => {
    const [alone] = chartModel(COOKBOOK_DOC, 20).facets[0].bars;
    expect(barSummary(alone)).toBe("semantic 15.7%");
    const model = chartModel(COOKBOOK_DOC, 20, versus(FIRST_COOKBOOK_DOC));
    expect(barSummary(model.facets[0].bars[0])).toBe(
      "semantic: baseline 15.7%, selected 15.7%",
    );
    expect(barSummary(model.facets[1].bars[3])).toBe(
      "hybrid + rerank: new, selected 4.4%",
    );
    const swapped = chartModel(
      FIRST_COOKBOOK_DOC,
      20,
      versus(COOKBOOK_DOC, COOKBOOK, COOKBOOK_FIRST),
    );
    expect(barSummary(swapped.facets[1].bars[1])).toBe(
      "BM25: dropped, baseline 10.9%",
    );
  });
});

describe("compareTable", () => {
  it("sets each config's scores at k side by side, baseline, selected and Δ", () => {
    const table = compareTable(COOKBOOK_DOC, versus(FIRST_COOKBOOK_DOC), 20);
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
    const table = compareTable(
      FIRST_COOKBOOK_DOC,
      versus(COOKBOOK_DOC, COOKBOOK, COOKBOOK_FIRST),
      5,
    );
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
    const rows = compareTable(selected, versus(baseline), 20).rows.slice(1);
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
    expect(compareTable(selected, versus(baseline), 20).rows[1].cells).toEqual([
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
    expect(
      compareTable(COOKBOOK_DOC, versus(FIRST_COOKBOOK_DOC), 20).notes,
    ).toEqual([note]);
    const chatty = { ...FIRST_COOKBOOK_DOC, k_values: [1, 3, 5] };
    expect(compareTable(COOKBOOK_DOC, versus(chatty), 20).notes).toEqual([
      note,
      "The baseline run records no scores at k = 20, so its columns are dashes.",
    ]);
    // The times are the run list's, so a file without its own is named too.
    const untimed = { ...FIRST_COOKBOOK_DOC, timestamp: undefined };
    expect(compareTable(COOKBOOK_DOC, versus(untimed), 20).notes).toEqual([
      note,
    ]);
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
    expect(outline(compareTable(selected, versus(baseline), 20))).toEqual([
      "[contextual index]",
      "  a",
      "stray",
    ]);
    // The chart leaves the stray config out.
    expect(
      chartModel(selected, 20, versus(baseline)).facets.map(
        (facet) => facet.key,
      ),
    ).toEqual(["contextual"]);
  });
});

describe("a compared run's save time", () => {
  // Far enough from UTC that a stamp read as local time moves by hours.
  beforeEach(() => {
    vi.stubEnv("TZ", "America/Chicago");
  });
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it("reads in the legend, the tooltips and the table's line as in the run's badge", () => {
    // The pin holds: here an ISO stamp without an offset reads 6 h later.
    expect(new Date("2026-12-03T22:40:04").toISOString()).toBe(
      "2026-12-04T04:40:04.000Z",
    );
    // A baseline stamped past the years the API reads, so it lists the run
    // by the stamp in its name, and its row as `summarize_run` makes it.
    const baselineDoc = {
      ...FIRST_COOKBOOK_DOC,
      timestamp: "9999-12-31T23:59:59-05:00",
    };
    const baseline = { ...COOKBOOK_FIRST, timestamp: "2026-12-02T21:54:56Z" };
    // A selected run stamped without an offset, which the API reads as UTC.
    const selected = { ...COOKBOOK, timestamp: "2026-12-03T22:40:04Z" };
    expect(runBadges(selected)).toContain("2026-12-03 22:40 UTC");
    expect(runBadges(baseline)).toContain("2026-12-02 21:54 UTC");
    const compared = { selected, baseline, baselineDoc };

    // Either form `datetime.fromisoformat` reads.
    for (const stamp of ["2026-12-03T22:40:04", "2026-12-03 22:40:04"]) {
      const doc = { ...COOKBOOK_DOC, timestamp: stamp };
      // The legend and each bar's tooltip print these two labels.
      expect(chartModel(doc, 20, compared).comparison).toMatchObject({
        baseline: "2026-12-02 21:54 (baseline)",
        selected: "2026-12-03 22:40 (selected)",
      });
      expect(compareTable(doc, compared, 20).notes[0]).toMatch(
        /^Baseline 2026-12-02 21:54 → selected 2026-12-03 22:40\. /,
      );
    }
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

describe("cellRepeat", () => {
  it("tells a value the row above already shows from one it prints", () => {
    expect(cellRepeat("hybrid")).toBe(false);
    expect(cellRepeat({ text: "+0.050", tone: "better" })).toBe(false);
    expect(cellRepeat({ text: "hybrid", repeat: true })).toBe(true);
    // Its text is still there, for screen readers.
    expect(cellText({ text: "hybrid", repeat: true })).toBe("hybrid");
  });
});

describe("comparisonTables", () => {
  it("puts the selected run's lines under the comparison's own", () => {
    const runs = versus(FIRST_COOKBOOK_DOC);
    const tables = comparisonTables(NOTED_COOKBOOK_DOC, runs, 20);
    const compared = compareTable(NOTED_COOKBOOK_DOC, runs, 20);
    expect(tables).toEqual([
      {
        ...compared,
        notes: [...compared.notes, ...cookbookNotes(NOTED_COOKBOOK_DOC)],
      },
    ]);
    // The baseline's lines are its own run's: swapped, none of them show.
    const swapped = versus(NOTED_COOKBOOK_DOC, COOKBOOK, COOKBOOK_FIRST);
    expect(comparisonTables(FIRST_COOKBOOK_DOC, swapped, 20)).toEqual([
      compareTable(FIRST_COOKBOOK_DOC, swapped, 20),
    ]);
  });

  it("keeps a matrix run's cap line and chunker sweep under the comparison", () => {
    const selected = { ...MATRIX_DOC, rerank_cap_counted_in: "mixed" };
    const [compared, sweep, ...rest] = comparisonTables(
      selected,
      versus(UNSWEPT_MATRIX_DOC),
      5,
    );
    expect(compared.title).toBe("Recall and pass@5, side by side");
    expect(compared.notes.at(-1)).toBe(rerankCapNote(selected));
    expect(sweep).toEqual(sweepTable(selected));
    expect(rest).toEqual([]);
  });

  it("adds nothing for a kind the CLI prints nothing after, whatever its fields", () => {
    const novel = { ...NOTED_COOKBOOK_DOC, kind: "novel_eval" };
    expect(comparisonTables(novel, versus(FIRST_COOKBOOK_DOC), 20)).toEqual([
      compareTable(novel, versus(FIRST_COOKBOOK_DOC), 20),
    ]);
  });
});
