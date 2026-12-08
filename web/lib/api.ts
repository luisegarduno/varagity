/**
 * Typed client for the Varagity HTTP API (spec_v2 §4).
 *
 * Every wire shape is re-exported from the generated `lib/types.ts`
 * (`bun run gen:types` against the live `/openapi.json`) — nothing here is
 * hand-maintained. `streamChat` speaks the POST-SSE chat protocol:
 * `fetch()` → `response.body` → `eventsource-parser`, because the native
 * `EventSource` is GET-only and cannot carry the JSON request body.
 */
import { EventSourceParserStream } from "eventsource-parser/stream";

import type { components } from "@/lib/types";

type Schemas = components["schemas"];

export type ChatRequest = Schemas["ChatRequest"];
export type ChatOverrides = Schemas["ChatOverrides"];
export type ConversationSummary = Schemas["ConversationSummaryOut"];
export type ConversationDetail = Schemas["ConversationDetailOut"];
export type GroupOut = Schemas["GroupOut"];
export type ChatMessage = Schemas["MessageOut"];
export type RetrievalEvent = Schemas["RetrievalEvent"];
export type RetrievedChunk = Schemas["RetrievedChunk"];
export type RetrievalTrace = Schemas["RetrievalTrace"];
export type DeltaEvent = Schemas["DeltaEvent"];
export type StatsEvent = Schemas["StatsEvent"];
export type DoneEvent = Schemas["DoneEvent"];
export type ChatErrorEvent = Schemas["ErrorEvent"];
export type ErrorResponse = Schemas["ErrorResponse"];
export type HealthResponse = Schemas["HealthResponse"];
export type ConfigResponse = Schemas["ConfigResponse"];
export type SettingOut = Schemas["SettingOut"];
export type SettingsResponse = Schemas["SettingsResponse"];
export type DocumentOut = Schemas["DocumentOut"];
export type PreviewRect = Schemas["PreviewRect"];
export type PreviewLocateRequest = Schemas["PreviewLocateRequest"];
export type PreviewLocateResponse = Schemas["PreviewLocateResponse"];
export type UploadResponse = Schemas["UploadResponse"];
export type UploadedFile = Schemas["UploadedFileOut"];
export type DocumentDeleteResponse = Schemas["DocumentDeleteResponse"];
export type DocumentBulkDeleteResponse = Schemas["DocumentBulkDeleteResponse"];
export type IngestRun = Schemas["IngestRunOut"];
export type IngestSummary = Schemas["IngestSummaryOut"];
export type IngestStatusEvent = Schemas["IngestStatusEvent"];
export type IngestProgressEvent = Schemas["IngestProgressEvent"];
export type IngestLogEvent = Schemas["IngestLogEvent"];
export type GraphRetrievalPayload = Schemas["GraphRetrievalPayload"];
export type GraphEntity = Schemas["GraphEntityOut"];
export type GraphRelation = Schemas["GraphRelationOut"];
export type GraphTranscript = Schemas["GraphTranscriptOut"];
export type GraphDocument = Schemas["GraphDocumentOut"];
export type GraphParseSummary = Schemas["GraphParseSummary"];
export type GraphUploadResponse = Schemas["GraphUploadResponse"];
export type GraphDocumentDeleteResponse = Schemas["GraphDocumentDeleteResponse"];
export type GraphBuildRequest = Schemas["GraphBuildRequest"];
export type GraphBuildRun = Schemas["GraphBuildRunOut"];
export type GraphBuildSummary = Schemas["GraphBuildSummaryOut"];
export type GraphStatus = Schemas["GraphStatusOut"];
export type GraphBuildStatusEvent = Schemas["GraphBuildStatusEvent"];
export type GraphBuildProgressEvent = Schemas["GraphBuildProgressEvent"];
export type GraphBuildLogEvent = Schemas["GraphBuildLogEvent"];
export type GraphExport = Schemas["GraphExportOut"];
export type GraphExportNode = Schemas["GraphExportNodeOut"];
export type GraphExportEdge = Schemas["GraphExportEdgeOut"];
export type GraphEntityDetail = Schemas["GraphEntityDetailOut"];
export type GraphTranscriptRef = Schemas["GraphTranscriptRefOut"];
export type BundleOut = Schemas["BundleOut"];
export type BundleManifest = Schemas["BundleManifestOut"];
export type BackupRestoreRequest = Schemas["BackupRestoreRequest"];
export type BackupRun = Schemas["BackupRunOut"];
export type BackupSummary = Schemas["BackupSummaryOut"];
export type BackupStatusEvent = Schemas["BackupStatusEvent"];
export type BackupProgressEvent = Schemas["BackupProgressEvent"];
export type BackupLogEvent = Schemas["BackupLogEvent"];
export type EvalRun = Schemas["EvalRunOut"];
export type EvalRunResponse = Schemas["EvalRunResponse"];

/** Which corpus a chat turn targets (`ChatRequest.corpus`, spec_graphrag §4.2). */
export type TargetCorpus = NonNullable<ChatRequest["corpus"]>;

/** A JSON scalar a setting value can take on the wire (spec_v2 §4.7). */
export type SettingValue = boolean | number | string;

/**
 * Browser-reachable API origin. Inlined at build time (`NEXT_PUBLIC_*`),
 * so the compose build passes it as a build arg.
 */
export const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

/** A non-2xx API response, carrying the structured `{code, message}` envelope. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

/** Parse a failed response's error envelope into an {@link ApiError}. */
async function toApiError(response: Response): Promise<ApiError> {
  let code = `http_${response.status}`;
  let message = response.statusText || `Request failed (${response.status})`;
  try {
    const body = (await response.json()) as ErrorResponse;
    if (body?.error?.code) {
      code = body.error.code;
      message = body.error.message;
    }
  } catch {
    // Non-JSON failure body (proxy error page, …) — keep the status text.
  }
  return new ApiError(response.status, code, message);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: { "content-type": "application/json", ...init?.headers },
  });
  if (!response.ok) throw await toApiError(response);
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

/** List conversations, most recently updated first. */
export function listConversations(): Promise<ConversationSummary[]> {
  return request("/api/conversations");
}

/** Create a conversation (auto-titled by the first chat turn unless named). */
export function createConversation(
  title?: string,
): Promise<ConversationSummary> {
  return request("/api/conversations", {
    method: "POST",
    body: JSON.stringify({ title: title ?? null }),
  });
}

/** Fetch a full transcript (messages plus each answer's stored sources). */
export function getConversation(id: string): Promise<ConversationDetail> {
  return request(`/api/conversations/${encodeURIComponent(id)}`);
}

/** Delete a conversation; its messages and sources cascade server-side. */
export function deleteConversation(id: string): Promise<void> {
  return request(`/api/conversations/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

/** List the sidebar conversation groups, name order. */
export function listGroups(): Promise<GroupOut[]> {
  return request("/api/groups");
}

/** Create a conversation group (a sidebar folder). */
export function createGroup(name: string): Promise<GroupOut> {
  return request("/api/groups", {
    method: "POST",
    body: JSON.stringify({ name }),
  });
}

/** Delete a group; its conversations survive, ungrouped. */
export function deleteGroup(id: string): Promise<void> {
  return request(`/api/groups/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

/** File a conversation under a group (`null` ungroups it). */
export function setConversationGroup(
  conversationId: string,
  groupId: string | null,
): Promise<void> {
  return request(`/api/conversations/${encodeURIComponent(conversationId)}`, {
    method: "PATCH",
    body: JSON.stringify({ group_id: groupId }),
  });
}

/** Fetch the static capabilities + upload constraints (spec_v2 §4.2). */
export function getConfig(): Promise<ConfigResponse> {
  return request("/api/config");
}

/** Fetch the effective settings catalog + the corpus-stale flag (§4.7). */
export function getSettings(): Promise<SettingsResponse> {
  return request("/api/settings");
}

/**
 * Apply runtime setting overrides (`null` clears one). Query-time knobs
 * take effect on the next question; a reingest-affecting change flips
 * `corpus_stale` in the response.
 */
export function patchSettings(
  overrides: Record<string, SettingValue | null>,
): Promise<SettingsResponse> {
  return request("/api/settings", {
    method: "PATCH",
    body: JSON.stringify({ overrides }),
  });
}

/** List the ingested documents (the corpus-management table). */
export function listDocuments(): Promise<DocumentOut[]> {
  return request("/api/documents");
}

/**
 * Upload files into the corpus directory (no auto-ingest). The browser
 * sets the multipart boundary itself, so no content-type header here.
 * `paths` (folder uploads, spec_v3 §5.2) pairs one relative path per file,
 * positionally — the server rejects the batch when the lengths differ.
 * Each file's `lastModified` rides along the same way (`modified`, epoch
 * ms) so stored files keep the document's clock, not the upload instant.
 */
export async function uploadDocuments(
  files: File[],
  paths?: readonly string[] | null,
): Promise<UploadResponse> {
  const form = new FormData();
  for (const file of files) form.append("files", file, file.name);
  if (paths != null) for (const path of paths) form.append("paths", path);
  // The document's own clock (epoch ms): the server restamps each stored
  // file's mtime so `file_modified_at` provenance survives the upload.
  for (const file of files) form.append("modified", String(file.lastModified));
  const response = await fetch(`${API_URL}/api/documents`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) throw await toApiError(response);
  return (await response.json()) as UploadResponse;
}

/**
 * Remove documents' chunks from both stores in one round trip (optionally
 * their files too) — the corpus table's delete, for one row or a whole
 * selection. A `POST` sub-path, not a body on `DELETE`.
 *
 * Ids that no longer exist come back in `not_found` rather than failing the
 * batch, so a selection made before a concurrent delete still removes what
 * is left. The single-document `DELETE /api/documents/{doc_id}` route
 * remains the REST shape for API consumers; the GUI has no second delete
 * path of its own.
 */
export function deleteDocuments(
  docIds: readonly string[],
  options?: { removeFile?: boolean },
): Promise<DocumentBulkDeleteResponse> {
  const query = options?.removeFile ? "?remove_file=true" : "";
  return request(`/api/documents/delete${query}`, {
    method: "POST",
    body: JSON.stringify({ doc_ids: docIds }),
  });
}

/**
 * Locate a chunk's text in its source document for the page preview
 * (ADR-010). Every degradable condition (file changed, format
 * unsupported, no text match, …) comes back `200 available:false` with a
 * `reason` — only an unknown `doc_id` rejects.
 */
export function locatePreview(
  docId: string,
  text: string,
): Promise<PreviewLocateResponse> {
  return request(
    `/api/documents/${encodeURIComponent(docId)}/preview/locate`,
    { method: "POST", body: JSON.stringify({ text }) },
  );
}

/**
 * URL of one rendered page image — a plain `<img src>`. The response is
 * `Cache-Control: immutable` (sound: `doc_id` is content-hashed), so the
 * browser is the cache layer and no query machinery is involved.
 */
export function previewPageUrl(docId: string, page: number): string {
  return `${API_URL}/api/documents/${encodeURIComponent(docId)}/preview/page/${page}`;
}

/** Trigger a background ingest run; 409s while one is in flight. */
export function startIngest(reingest: boolean): Promise<IngestRun> {
  return request("/api/ingest", {
    method: "POST",
    body: JSON.stringify({ reingest }),
  });
}

/**
 * The graph's size, staleness, and build state (spec_graphrag §5.2) — the
 * Graph RAG tab's poll surface. Answers `200` even with the subsystem off
 * (`enabled: false`), so the tab can render honestly rather than error.
 */
export function graphStatus(): Promise<GraphStatus> {
  return request("/api/graph/status");
}

/** List every file in the graph corpus directory (a directory scan). */
export function graphDocuments(): Promise<GraphDocument[]> {
  return request("/api/graph/documents");
}

/**
 * Upload message-source file(s) into `GRAPH_DOCS_PATH` (no auto-build).
 *
 * Deliberately unlike {@link uploadDocuments}: no client-side extension
 * gate (a copied `chat.db` is routinely renamed — the server sniffs the
 * stored bytes and answers `unsupported_graph_source`), no relative paths
 * (the graph corpus is flat), and no `modified` restamp (nothing reads a
 * graph source's mtime as provenance — the messages carry their own).
 * `403 graph_disabled` while the kill switch is off.
 */
export async function uploadGraphDocuments(
  files: File[],
): Promise<GraphUploadResponse> {
  const form = new FormData();
  for (const file of files) form.append("files", file, file.name);
  const response = await fetch(`${API_URL}/api/graph/documents`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) throw await toApiError(response);
  return (await response.json()) as GraphUploadResponse;
}

/**
 * Remove one file from the graph corpus directory.
 *
 * The graph keeps that file's messages until a `reingest` rebuild, so the
 * response reports the graph flagged stale. `relativePath` is encoded
 * segment by segment: the route's `{name:path}` takes a path, so its
 * separators must survive the encoding.
 */
export function deleteGraphDocument(
  relativePath: string,
): Promise<GraphDocumentDeleteResponse> {
  const encoded = relativePath.split("/").map(encodeURIComponent).join("/");
  return request(`/api/graph/documents/${encoded}`, { method: "DELETE" });
}

/**
 * Trigger a background graph build and return its handle.
 *
 * Also how a killed build **resumes**: the engine keeps document statuses
 * on disk, so pressing Build again finishes the work instead of repeating
 * it. `409` while one is in flight, `403` while the kill switch is off.
 */
export function startGraphBuild(
  body: Partial<GraphBuildRequest> = {},
): Promise<GraphBuildRun> {
  return request("/api/graph/build", {
    method: "POST",
    body: JSON.stringify({ reingest: false, ...body }),
  });
}

/**
 * Read a drawable slice of the graph (spec_graphrag §4.4) — the graph
 * view's whole data source.
 *
 * The default is the *whole* graph, degree-ordered so the cap keeps the
 * most connected entities; `truncated` says when the cap bit, and the view
 * surfaces that rather than implying it drew everything. An unbuilt graph
 * answers an empty slice (not an error); the kill switch answers
 * `403 graph_disabled`, and an unopenable engine `503 graph_unavailable` —
 * three states the view must tell apart.
 */
export function graphExport(
  options: { label?: string; maxDepth?: number; maxNodes?: number } = {},
): Promise<GraphExport> {
  const params = new URLSearchParams();
  if (options.label !== undefined) params.set("label", options.label);
  if (options.maxDepth !== undefined)
    params.set("max_depth", String(options.maxDepth));
  if (options.maxNodes !== undefined)
    params.set("max_nodes", String(options.maxNodes));
  const query = params.toString();
  return request(`/api/graph/export${query === "" ? "" : `?${query}`}`);
}

/**
 * Inspect one entity: its summary, its immediate relations, and the
 * transcript days it was extracted from (the drill-down).
 *
 * `404 entity_not_found` for a name the graph does not hold — which
 * includes every name while the graph is unbuilt.
 */
export function graphEntity(name: string): Promise<GraphEntityDetail> {
  const encoded = name.split("/").map(encodeURIComponent).join("/");
  return request(`/api/graph/entities/${encoded}`);
}

/**
 * List the backup bundles in a corpus's reserved `varagity-exports/` folder
 * (ADR-019), newest first — each with its `bundle.json` summary, or a
 * `null` manifest for a zip that isn't a readable Varagity backup.
 */
export function listBackups(corpus: TargetCorpus): Promise<BundleOut[]> {
  return request(`/api/backups/${corpus}`);
}

/**
 * Start exporting a corpus into a new bundle and return the run handle.
 *
 * `409 corpus_busy` while any operation (another export included) holds the
 * corpus, `422 nothing_to_export` when it is empty.
 */
export function startExport(corpus: TargetCorpus): Promise<BackupRun> {
  return request(`/api/backups/${corpus}/export`, { method: "POST" });
}

/**
 * Start restoring a corpus from one of its bundles and return the run handle.
 *
 * Restore **replaces** the corpus with the bundle's rows (no reprocessing).
 * Everything a cheap look can see answers before the run exists:
 * `404 bundle_not_found`, `409 corpus_busy` (another operation holds the
 * corpus, or an ingest in another process holds its lock),
 * `422 bundle_invalid` (unsound, or found damaged by an earlier restore) and
 * `422 bundle_incompatible` (another embedding model, dimension, corpus or
 * format version). The run itself checks every member's sha256 as it loads
 * the bundle: a bundle damaged inside an intact zip fails its first run with
 * the corpus untouched, and is refused here from then on.
 */
export function startRestore(corpus: TargetCorpus, name: string): Promise<BackupRun> {
  const body: BackupRestoreRequest = { name };
  return request(`/api/backups/${corpus}/restore`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/**
 * URL of one bundle as a download — a plain `<a href>`. The route answers
 * `Content-Disposition: attachment`, so a navigation saves the file with no
 * cross-origin fetch (and no CORS) involved.
 */
export function backupFileUrl(corpus: TargetCorpus, name: string): string {
  return `${API_URL}/api/backups/${corpus}/files/${encodeURIComponent(name)}`;
}

/**
 * List the saved eval runs in `data/eval/results/`, newest first — the
 * `/evals` picker. A run file that is not a JSON object the API can send
 * (one that won't parse, say) still lists, as kind `unreadable` and never
 * chartable; only files named like a run list at all.
 */
export function listEvalRuns(): Promise<EvalRun[]> {
  return request("/api/evals");
}

/**
 * Open one saved eval run: the row the list shows for it, and its file as
 * written (`document`, which `lib/evals.ts` interprets).
 *
 * `404 eval_run_not_found` for a name that is no saved run, and
 * `422 eval_run_unreadable` for a run whose file is not a JSON object the
 * API can send — one caught half-written, or holding text that isn't UTF-8
 * or nesting too deep: the runs the list shows as kind `unreadable`.
 */
export function getEvalRun(name: string): Promise<EvalRunResponse> {
  return request(`/api/evals/${encodeURIComponent(name)}`);
}

/**
 * One parsed frame of the chat SSE protocol, discriminated on the event
 * name (spec_v2 §4.3): `retrieval` → `reasoning`/`token` deltas → `done`,
 * with `error` as the in-band mid-stream failure. Throttled `stats`
 * frames (live decode throughput) interleave with the deltas — but only
 * when the model server reports its own timings (llama.cpp does), so a
 * turn with zero `stats` frames is normal, not stalled.
 */
export type ChatEvent =
  | { type: "retrieval"; data: RetrievalEvent }
  | { type: "reasoning"; data: DeltaEvent }
  | { type: "token"; data: DeltaEvent }
  | { type: "stats"; data: StatsEvent }
  | { type: "done"; data: DoneEvent }
  | { type: "error"; data: ChatErrorEvent };

const CHAT_EVENT_NAMES = new Set([
  "retrieval",
  "reasoning",
  "token",
  "stats",
  "done",
  "error",
]);

/**
 * One parsed frame of the ingest-status SSE protocol (spec_v2 §4.2):
 * a `status` snapshot first, `progress`/`log` frames while running, and a
 * terminal `status` carrying the summary.
 */
export type IngestEvent =
  | { type: "status"; data: IngestStatusEvent }
  | { type: "progress"; data: IngestProgressEvent }
  | { type: "log"; data: IngestLogEvent };

const INGEST_EVENT_NAMES = new Set(["status", "progress", "log"]);

/**
 * One parsed frame of the graph-build SSE protocol (spec_graphrag §5.2) —
 * the ingest-status protocol's twin, with a graph build's two clocks:
 * `scan`/`parse` walk the corpus in seconds, then `index`/`process` sample
 * the engine's own document statuses for hours.
 */
export type GraphBuildEvent =
  | { type: "status"; data: GraphBuildStatusEvent }
  | { type: "progress"; data: GraphBuildProgressEvent }
  | { type: "log"; data: GraphBuildLogEvent };

const GRAPH_BUILD_EVENT_NAMES = new Set(["status", "progress", "log"]);

/**
 * One parsed frame of the backup-status SSE protocol (ADR-019) — the ingest
 * protocol's shape again: a `status` snapshot, `progress` per stage, relayed
 * `log` lines, and a terminal `status` carrying the saved path and summary.
 */
export type BackupEvent =
  | { type: "status"; data: BackupStatusEvent }
  | { type: "progress"; data: BackupProgressEvent }
  | { type: "log"; data: BackupLogEvent };

const BACKUP_EVENT_NAMES = new Set(["status", "progress", "log"]);

/**
 * Parse a raw SSE byte stream into `{type, data}` events.
 *
 * `eventsource-parser` owns the framing (partial lines buffered across
 * chunks, multi-line `data:`, comments ignored); this layer keeps only the
 * named events in `names` and JSON-decodes their payloads. Unknown event
 * names are skipped so the protocols can grow without breaking old clients.
 */
async function* parseNamedSSE(
  body: ReadableStream<Uint8Array>,
  names: ReadonlySet<string>,
): AsyncGenerator<{ type: string; data: unknown }, void, undefined> {
  // TextDecoderStream's writable side is typed WritableStream<BufferSource>;
  // TS's invariant stream generics reject the (safe) Uint8Array pipe.
  const decoder = new TextDecoderStream() as unknown as ReadableWritablePair<
    string,
    Uint8Array
  >;
  const frames = body
    .pipeThrough(decoder)
    .pipeThrough(new EventSourceParserStream());
  const reader = frames.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      if (!value.event || !names.has(value.event)) continue;
      yield { type: value.event, data: JSON.parse(value.data) };
    }
  } finally {
    reader.releaseLock();
  }
}

/** Parse a raw SSE byte stream into typed chat {@link ChatEvent}s. */
export async function* parseSSE(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<ChatEvent, void, undefined> {
  yield* parseNamedSSE(body, CHAT_EVENT_NAMES) as AsyncGenerator<
    ChatEvent,
    void,
    undefined
  >;
}

/**
 * Follow the current (or last) ingest run over `GET /api/ingest/status`.
 *
 * The stream replays the run's events from the start, then follows live
 * until the terminal `status` frame — connecting mid-run or after
 * completion renders the same picture. With no run it is a single idle
 * `status` frame.
 */
export async function* streamIngestStatus(
  signal?: AbortSignal,
): AsyncGenerator<IngestEvent, void, undefined> {
  const response = await fetch(`${API_URL}/api/ingest/status`, { signal });
  if (!response.ok) throw await toApiError(response);
  if (!response.body) {
    throw new ApiError(response.status, "empty_body", "The status response carried no stream.");
  }
  yield* parseNamedSSE(response.body, INGEST_EVENT_NAMES) as AsyncGenerator<
    IngestEvent,
    void,
    undefined
  >;
}

/**
 * Follow the current (or last) graph build over `GET /api/graph/build/status`.
 *
 * Same replay contract as {@link streamIngestStatus}: the stream replays
 * the run from its first frame, so a browser opened six hours into a
 * backfill renders the same picture one opened at the start did — which is
 * what makes a multi-day build watchable from any tab at any time.
 */
export async function* streamGraphBuildStatus(
  signal?: AbortSignal,
): AsyncGenerator<GraphBuildEvent, void, undefined> {
  const response = await fetch(`${API_URL}/api/graph/build/status`, { signal });
  if (!response.ok) throw await toApiError(response);
  if (!response.body) {
    throw new ApiError(
      response.status,
      "empty_body",
      "The graph build status response carried no stream.",
    );
  }
  yield* parseNamedSSE(
    response.body,
    GRAPH_BUILD_EVENT_NAMES,
  ) as AsyncGenerator<GraphBuildEvent, void, undefined>;
}

/**
 * Follow a corpus's current (or last) backup run over
 * `GET /api/backups/{corpus}/status`.
 *
 * Same replay contract as {@link streamIngestStatus}: the run's events from
 * its first frame, then live until the terminal `status` — or a single idle
 * `status` frame when no backup has run since the API started.
 */
export async function* streamBackupStatus(
  corpus: TargetCorpus,
  signal?: AbortSignal,
): AsyncGenerator<BackupEvent, void, undefined> {
  const response = await fetch(`${API_URL}/api/backups/${corpus}/status`, { signal });
  if (!response.ok) throw await toApiError(response);
  if (!response.body) {
    throw new ApiError(
      response.status,
      "empty_body",
      "The backup status response carried no stream.",
    );
  }
  yield* parseNamedSSE(response.body, BACKUP_EVENT_NAMES) as AsyncGenerator<
    BackupEvent,
    void,
    undefined
  >;
}

/**
 * Ask one question over `POST /api/chat` and yield its SSE events.
 *
 * Failures *before* the stream opens (503 dependency down, 404 unknown
 * conversation, 422) throw an {@link ApiError}; failures after arrive as an
 * in-band `error` event. Abort the `signal` to stop generation server-side
 * (the flow notices between tokens and frees the GPU).
 */
export async function* streamChat(
  requestBody: ChatRequest,
  signal?: AbortSignal,
): AsyncGenerator<ChatEvent, void, undefined> {
  const response = await fetch(`${API_URL}/api/chat`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(requestBody),
    signal,
  });
  if (!response.ok) throw await toApiError(response);
  if (!response.body) {
    throw new ApiError(response.status, "empty_body", "The chat response carried no stream.");
  }
  yield* parseSSE(response.body);
}
