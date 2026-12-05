import { describe, expect, it } from "vitest";

import type { EvalRun } from "@/lib/api";
import {
  EVALS_PATH,
  evalsHref,
  formatRunTime,
  pickRun,
  readEvalsParams,
  runBadges,
  runOptionLabel,
  runTag,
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
    expect(readEvalsParams(search)).toEqual({ run: COOKBOOK.name });
  });

  it("reads an absent or empty run as no pick", () => {
    expect(readEvalsParams(new URLSearchParams(""))).toEqual({ run: null });
    expect(readEvalsParams(new URLSearchParams("run="))).toEqual({ run: null });
  });

  it("keeps a name it does not know, for pickRun to judge", () => {
    expect(readEvalsParams(new URLSearchParams("run=nope"))).toEqual({
      run: "nope",
    });
  });

  it("ignores parameters it has no use for", () => {
    const search = new URLSearchParams("tab=graph&run=x");
    expect(readEvalsParams(search)).toEqual({ run: "x" });
  });
});

describe("evalsHref", () => {
  it("is the bare route with nothing picked", () => {
    expect(evalsHref({ run: null })).toBe(EVALS_PATH);
    expect(evalsHref({ run: "" })).toBe("/evals");
  });

  it("names the picked run", () => {
    expect(evalsHref({ run: COOKBOOK.name })).toBe(
      "/evals?run=20261203T224004Z-cookbook",
    );
  });

  it("round-trips through readEvalsParams, odd characters included", () => {
    for (const name of [COOKBOOK.name, "a b&c=d/e?f#g", "nope"]) {
      const href = evalsHref({ run: name });
      const search = new URL(href, "http://web").searchParams;
      expect(readEvalsParams(search)).toEqual({ run: name });
    }
    const bare = new URL(evalsHref({ run: null }), "http://web").searchParams;
    expect(readEvalsParams(bare)).toEqual({ run: null });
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
