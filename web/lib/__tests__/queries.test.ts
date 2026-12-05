import { QueryClient } from "@tanstack/react-query";
import { describe, expect, it } from "vitest";

import {
  backupsQuery,
  configQuery,
  conversationQuery,
  conversationsQuery,
  documentsQuery,
  evalRunQuery,
  evalRunsQuery,
  graphDocumentsQuery,
  graphStatusQuery,
  groupsQuery,
  previewQuery,
  queryKeys,
  settingsQuery,
} from "@/lib/queries";

describe("query keys", () => {
  it("points each dataset at its key", () => {
    expect(conversationsQuery().queryKey).toEqual(queryKeys.conversations);
    expect(conversationQuery("abc").queryKey).toEqual(
      queryKeys.conversation("abc"),
    );
    expect(groupsQuery().queryKey).toEqual(queryKeys.groups);
    expect(configQuery().queryKey).toEqual(queryKeys.config);
    expect(settingsQuery().queryKey).toEqual(queryKeys.settings);
    expect(documentsQuery().queryKey).toEqual(queryKeys.documents);
    expect(graphStatusQuery().queryKey).toEqual(queryKeys.graphStatus);
    expect(graphDocumentsQuery().queryKey).toEqual(queryKeys.graphDocuments);
    expect(previewQuery("d0", "d0::3", "text").queryKey).toEqual(
      queryKeys.preview("d0", "d0::3"),
    );
    expect(backupsQuery("rag").queryKey).toEqual(queryKeys.backups("rag"));
    expect(evalRunsQuery().queryKey).toEqual(queryKeys.evalRuns);
    expect(evalRunQuery("20261203T224004Z-cookbook").queryKey).toEqual(
      queryKeys.evalRun("20261203T224004Z-cookbook"),
    );
  });

  it("keeps the group list disjoint from the conversation keys", () => {
    // Group CRUD invalidates `groups`; a move invalidates the conversation
    // list. Neither may prefix-match the other's cache entries.
    const client = new QueryClient();
    client.setQueryData(queryKeys.groups, []);
    client.setQueryData(queryKeys.conversations, []);

    const matched = client
      .getQueryCache()
      .findAll({ queryKey: queryKeys.groups })
      .map((query) => query.queryKey);

    expect(matched).toEqual([queryKeys.groups]);
  });

  it("keeps one conversation's key distinct from another's", () => {
    expect(queryKeys.conversation("a")).not.toEqual(queryKeys.conversation("b"));
  });

  it("keys previews per chunk, not per locate text", () => {
    // The chunk id embeds the content-hashed doc id, so it fully names the
    // result; hanging the (up to 20 kB) chunk text off the key would only
    // bloat every cache lookup.
    expect(queryKeys.preview("d0", "d0::3")).toEqual(["preview", "d0", "d0::3"]);
    expect(queryKeys.preview("d0", "d0::3")).not.toEqual(
      queryKeys.preview("d0", "d0::4"),
    );
  });

  it("keeps the conversation list disjoint from a transcript", () => {
    // Invalidation is prefix-matched. If the list's key were a prefix of a
    // transcript's, then every persisted turn — which invalidates the list
    // to re-order it — would also discard the transcript that turn was just
    // folded into, and re-fetch it for nothing.
    const client = new QueryClient();
    client.setQueryData(queryKeys.conversations, []);
    client.setQueryData(queryKeys.conversation("abc"), { messages: [] });

    const matched = client
      .getQueryCache()
      .findAll({ queryKey: queryKeys.conversations })
      .map((query) => query.queryKey);

    expect(matched).toEqual([queryKeys.conversations]);
  });
});

describe("configQuery", () => {
  it("never re-asks, since capabilities are fixed for the API's lifetime", () => {
    expect(configQuery().staleTime).toBe(Infinity);
  });
});

describe("graph queries", () => {
  it("keeps the graph's size and its corpus listing disjoint", () => {
    // A build changes the graph but not the corpus directory; an upload
    // the other way round. Invalidation is prefix-matched, so neither key
    // may be a prefix of the other's.
    const client = new QueryClient();
    client.setQueryData(queryKeys.graphStatus, {});
    client.setQueryData(queryKeys.graphDocuments, []);

    const matched = client
      .getQueryCache()
      .findAll({ queryKey: queryKeys.graphStatus })
      .map((query) => query.queryKey);

    expect(matched).toEqual([queryKeys.graphStatus]);
  });

  it("goes stale quickly — a running build grows the counts as you watch", () => {
    expect(graphStatusQuery().staleTime).toBe(5_000);
  });
});

describe("previewQuery", () => {
  it("never goes stale — doc_id is content-hashed, so a located page is final", () => {
    const query = previewQuery("a398491c7441925f", "a398491c7441925f::0", "x");
    expect(query.staleTime).toBe(Infinity);
    expect(query.retry).toBe(1);
  });
});

describe("backup queries", () => {
  it("keys each corpus's bundle list under its own backups prefix", () => {
    expect(queryKeys.backups("rag")).toEqual(["backups", "rag"]);
    expect(queryKeys.backups("rag")).not.toEqual(queryKeys.backups("graph"));
  });

  it("keeps the backups prefix disjoint from the corpus and graph keys", () => {
    // An export's end invalidates ["backups", corpus]; prefix matching must
    // never reach the document table, the graph's keys, or the other
    // corpus's list.
    const client = new QueryClient();
    client.setQueryData(queryKeys.backups("rag"), []);
    client.setQueryData(queryKeys.backups("graph"), []);
    client.setQueryData(queryKeys.documents, []);
    client.setQueryData(queryKeys.graphStatus, {});
    client.setQueryData(queryKeys.graphDocuments, []);

    const matched = client
      .getQueryCache()
      .findAll({ queryKey: queryKeys.backups("rag") })
      .map((query) => query.queryKey);

    expect(matched).toEqual([queryKeys.backups("rag")]);
  });
});

describe("the graph prefix", () => {
  it("reaches every graph key a restore must refresh — and nothing else", () => {
    // A finished graph restore invalidates ["graph"]: the status, the
    // sources, and /graph's cached slices and entities all show a graph
    // that no longer exists.
    const client = new QueryClient();
    client.setQueryData(queryKeys.graphStatus, {});
    client.setQueryData(queryKeys.graphDocuments, []);
    client.setQueryData(queryKeys.graphExport(5000), {});
    client.setQueryData(queryKeys.graphEntity("BOB"), {});
    client.setQueryData(queryKeys.backups("graph"), []);
    client.setQueryData(queryKeys.documents, []);
    client.setQueryData(queryKeys.settings, {});

    const matched = client
      .getQueryCache()
      .findAll({ queryKey: queryKeys.graph })
      .map((query) => query.queryKey);

    expect(matched).toHaveLength(4);
    expect(matched).toEqual(
      expect.arrayContaining([
        queryKeys.graphStatus,
        queryKeys.graphDocuments,
        queryKeys.graphExport(5000),
        queryKeys.graphEntity("BOB"),
      ]),
    );
  });
});

describe("eval queries", () => {
  it("keys the run list under its own evals prefix", () => {
    expect(queryKeys.evalRuns).toEqual(["evals", "list"]);
  });

  it("keeps the run list out of every other dataset's prefix", () => {
    // Nothing the app does invalidates the run list (only the CLI writes
    // runs), and no other key's invalidation may reach it either. Nor may
    // it reach an opened run.
    const client = new QueryClient();
    client.setQueryData(queryKeys.evalRuns, []);
    client.setQueryData(queryKeys.evalRun("a"), {});
    for (const key of [
      queryKeys.conversations,
      queryKeys.documents,
      queryKeys.graph,
      queryKeys.backups("rag"),
      queryKeys.settings,
    ]) {
      const matched = client
        .getQueryCache()
        .findAll({ queryKey: key })
        .map((query) => query.queryKey);
      expect(matched).not.toContainEqual(queryKeys.evalRuns);
      expect(matched).not.toContainEqual(queryKeys.evalRun("a"));
    }
  });

  it("keys each opened run by name, beside the list under the evals prefix", () => {
    expect(queryKeys.evalRun("a")).toEqual(["evals", "run", "a"]);
    expect(queryKeys.evalRun("a")).not.toEqual(queryKeys.evalRun("b"));
    // A run named like the list's leaf is still a run.
    expect(queryKeys.evalRun("list")).not.toEqual(queryKeys.evalRuns);
  });

  it("keeps the run list and an opened run disjoint", () => {
    // The list refetches on focus to find new runs; an opened run is final.
    // Invalidation is prefix-matched, so neither key may prefix the other.
    const client = new QueryClient();
    client.setQueryData(queryKeys.evalRuns, []);
    client.setQueryData(queryKeys.evalRun("a"), {});
    client.setQueryData(queryKeys.evalRun("b"), {});

    const find = (queryKey: readonly unknown[]) =>
      client
        .getQueryCache()
        .findAll({ queryKey })
        .map((query) => query.queryKey);

    expect(find(queryKeys.evalRuns)).toEqual([queryKeys.evalRuns]);
    expect(find(queryKeys.evalRun("a"))).toEqual([queryKeys.evalRun("a")]);
  });

  it("never re-asks for an opened run, since a saved run never changes", () => {
    expect(evalRunQuery("20261203T224004Z-cookbook").staleTime).toBe(Infinity);
  });
});
