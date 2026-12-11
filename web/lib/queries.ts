/**
 * The TanStack Query layer over {@link file://./api.ts}.
 *
 * One `queryOptions` factory per server dataset, so every consumer of the
 * same data shares one cache entry and one in-flight request: the sidebar
 * and the ⌘K palette read the same conversation list, the settings drawer
 * and the composer's quick-toggles the same catalog. Mutations elsewhere
 * announce themselves on the window buses (`lib/*-bus.ts`), and
 * `QueryBusBridge` turns each event into `invalidateQueries` against these
 * keys. A factory sets `staleTime` or `retry` only where its dataset differs
 * from the client defaults (`components/query-provider.tsx`), and says why.
 *
 * Keys are namespaced so the conversation *list* and a conversation's
 * *transcript* invalidate independently: a persisted turn re-orders the
 * list without discarding the open transcript that was just folded into
 * the cache.
 */
import { queryOptions } from "@tanstack/react-query";

import {
  getConfig,
  getConversation,
  getEvalRun,
  getSettings,
  graphDocuments,
  graphEntity,
  graphExport,
  graphStatus,
  listBackups,
  listConversations,
  listDocuments,
  listEvalRuns,
  listGroups,
  locatePreview,
  type TargetCorpus,
} from "@/lib/api";

/**
 * Every query key the app uses. Exported (and asserted in the unit suite)
 * because a typo here silently breaks invalidation rather than failing.
 */
export const queryKeys = {
  /** The conversation list — deliberately disjoint from `conversation`. */
  conversations: ["conversations", "list"] as const,
  /** One conversation's transcript. */
  conversation: (id: string) => ["conversations", "detail", id] as const,
  /** The sidebar's conversation groups (folders). */
  groups: ["groups"] as const,
  config: ["config"] as const,
  settings: ["settings"] as const,
  documents: ["documents"] as const,
  /**
   * Every graph key at once — status, documents, slices, entities — by
   * prefix. Never a query's own key: it exists to invalidate them all, which
   * a graph restore does (the whole graph was just replaced), and so does a
   * settings change, which may have flipped `GRAPH_ENABLED`.
   */
  graph: ["graph"] as const,
  /**
   * The graph's size + build state. Disjoint from `graphDocuments`: a
   * build changes the graph but not the corpus directory, and an upload
   * the other way round.
   */
  graphStatus: ["graph", "status"] as const,
  /** The graph corpus directory listing. */
  graphDocuments: ["graph", "documents"] as const,
  /** The drawable graph slice, keyed by its caps (each is its own picture). */
  graphExport: (maxNodes: number) => ["graph", "export", maxNodes] as const,
  /** One entity's detail + drill-down (keyed by name). */
  graphEntity: (name: string) => ["graph", "entity", name] as const,
  /** One chunk's located page preview (keyed by chunk, not its text). */
  preview: (docId: string, chunkKey: string) =>
    ["preview", docId, chunkKey] as const,
  /**
   * One corpus's backup bundles. Its own `backups` prefix, so an export's
   * invalidation never reaches the document table or the graph keys — nor
   * the other corpus's bundle list.
   */
  backups: (corpus: TargetCorpus) => ["backups", corpus] as const,
  /**
   * The saved eval runs (`/evals`' picker). A `list` leaf under its own
   * `evals` prefix, so a run's own key can sit beside it without either
   * prefix-matching the other.
   */
  evalRuns: ["evals", "list"] as const,
  /** One saved run, opened (`/evals`' tables): its row and its file. */
  evalRun: (name: string) => ["evals", "run", name] as const,
};

/** The conversation list, most recently updated first (the sidebar, ⌘K). */
export function conversationsQuery() {
  return queryOptions({
    queryKey: queryKeys.conversations,
    queryFn: () => listConversations(),
  });
}

/** One conversation's full transcript, including each answer's sources. */
export function conversationQuery(id: string) {
  return queryOptions({
    queryKey: queryKeys.conversation(id),
    queryFn: () => getConversation(id),
  });
}

/** The sidebar's conversation groups, name order (the folder list). */
export function groupsQuery() {
  return queryOptions({
    queryKey: queryKeys.groups,
    queryFn: () => listGroups(),
  });
}

/**
 * Static capabilities + upload constraints. These are fixed for the life of
 * the API process, so the cache never needs to look again.
 */
export function configQuery() {
  return queryOptions({
    queryKey: queryKeys.config,
    queryFn: () => getConfig(),
    staleTime: Infinity,
  });
}

/** The effective settings catalog + the corpus-stale flag. */
export function settingsQuery() {
  return queryOptions({
    queryKey: queryKeys.settings,
    queryFn: () => getSettings(),
  });
}

/** The ingested-document table. */
export function documentsQuery() {
  return queryOptions({
    queryKey: queryKeys.documents,
    queryFn: () => listDocuments(),
  });
}

/**
 * The graph's size, staleness, and build state.
 *
 * A short `staleTime` because a running build grows the entity/relation
 * counts continuously. Nothing polls it: the tab reads it again on a remount
 * or a window focus, and after a build, an upload, a delete or a restore.
 */
export function graphStatusQuery() {
  return queryOptions({
    queryKey: queryKeys.graphStatus,
    queryFn: () => graphStatus(),
    staleTime: 5_000,
  });
}

/** The graph corpus directory listing (the Graph RAG tab's file table). */
export function graphDocumentsQuery() {
  return queryOptions({
    queryKey: queryKeys.graphDocuments,
    queryFn: () => graphDocuments(),
  });
}

/**
 * The drawable graph slice.
 *
 * Long `staleTime`: a slice costs a graph walk server-side and a layout
 * client-side. Nothing invalidates it on a completed build and nothing
 * needs to — a build runs for minutes at least, so the view is always
 * stale by the time anyone navigates back to it, and the mount refetches.
 * A `403` or `503` here is a *state the view renders* (disabled, broken),
 * so retrying would only delay saying so.
 */
export function graphExportQuery(maxNodes: number) {
  return queryOptions({
    queryKey: queryKeys.graphExport(maxNodes),
    queryFn: () => graphExport({ maxNodes }),
    staleTime: 60_000,
    retry: false,
  });
}

/** One entity's summary, relations, and source days (the inspect panel). */
export function graphEntityQuery(name: string) {
  return queryOptions({
    queryKey: queryKeys.graphEntity(name),
    queryFn: () => graphEntity(name),
    staleTime: 60_000,
    retry: false,
  });
}

/**
 * The bundles in one corpus's `varagity-exports/` folder (the backup panel's
 * list). Refetched when a backup run ends — the panel's stream invalidates
 * this key — and on mount, since a bundle can also arrive by hand (a file
 * manager, `scp`).
 */
export function backupsQuery(corpus: TargetCorpus) {
  return queryOptions({
    queryKey: queryKeys.backups(corpus),
    queryFn: () => listBackups(corpus),
  });
}

/**
 * The saved eval runs, newest first (the `/evals` picker). Nothing in the
 * app writes a run — the evals save them from the host's CLI — so there is
 * nothing to invalidate on: the default staleness refetches on mount and
 * window focus, which is how a run saved meanwhile appears.
 */
export function evalRunsQuery() {
  return queryOptions({
    queryKey: queryKeys.evalRuns,
    queryFn: () => listEvalRuns(),
  });
}

/**
 * One saved run, opened: its row and its file as written (the `/evals`
 * tables). A run never changes once saved — the next run is a new file — so
 * it is cached for the life of the tab, and switching back to a run is
 * instant. A run that answered `422` (caught half-written) cached no data,
 * so the next mount or window focus asks for it again.
 */
export function evalRunQuery(name: string) {
  return queryOptions({
    queryKey: queryKeys.evalRun(name),
    queryFn: () => getEvalRun(name),
    staleTime: Infinity,
  });
}

/**
 * Where one chunk's text lives in its source document. The preview
 * component mounts on first expand — mounting is the fetch trigger — and
 * `doc_id` is content-hashed, so a located page can never go stale: cache it
 * for the life of the tab and re-expand instantly.
 */
export function previewQuery(docId: string, chunkKey: string, text: string) {
  return queryOptions({
    queryKey: queryKeys.preview(docId, chunkKey),
    queryFn: () => locatePreview(docId, text),
    staleTime: Infinity,
    retry: 1,
  });
}
