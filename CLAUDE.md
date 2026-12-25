# CLAUDE.md

Varagity is a self-hosted RAG app: Anthropic-style contextual retrieval (contextual embeddings and BM25, rank fusion, cross-encoder reranking) over a document corpus, plus a GraphRAG corpus extracted from iMessage history, answered with cited sources by models on local GPUs.

Stack: Python 3.12 (uv, FastAPI, Prefect 3, pydantic-settings) over pgvector Postgres 16, Elasticsearch 9, llama.cpp (the chat LLM) and infinity (e5 embeddings and the bge reranker), with LightRAG for the graph. The web app is Next.js 16 / React 19 with TanStack Query, Tailwind 4, Vitest and Playwright; bun is its package manager and Node its runtime.

## Project map

- `varagity/` — the Python package, imported from the repo root and never installed: `ingest/`, `chunking/`, `context/`, `retrieval/`, `chat/`, `generation/`, `graph/`, `backup/`, `preview/`, `api/`, `pipeline/` (the Prefect flows), `stores/`, `models/`, `eval/`, `observability/`, `debug/`, `cli/`; settings in `varagity/config.py`
- `main.py` — the CLI entry point (`ingest`, `chat`, `eval …`)
- `tests/` — `unit/` (the default run), `integration/` and `e2e/` (Docker), `bakeoff/` (live GPUs), `fixtures/`, and the SSE helpers in `tests/sse.py`
- `web/` — the Next.js app, its own bun project; `web/CLAUDE.md` loads its Next.js rules
- `golden-docs/` — the MkDocs site: as-built pages, ADRs, the Python reference, the `golden-docs/openapi.json` snapshot and the committed docs-map build in `golden-docs/assets/map/`
- `observability/` — the Prometheus config and Grafana's provisioning and dashboards
- `scripts/` — `scripts/export_openapi.py`, `scripts/smoke.sh`, `scripts/create_worktree.sh`
- `data/eval/` — golden sets, OCR ground truth and the vendored cookbook dataset; saved eval runs land in `data/eval/results/`
- Gitignored, so a clone lacks them: `docs/` (the ingest corpus, not documentation), `graph-docs/` (the message archives), `graph-data/` (host-mode graph storage), `thoughts/tasks/<feature>/` (specs and plans), `data/eval/cookbook/blurbs/` (the cookbook eval's blurb cache), `.env` (copied from `.env.example`)

<important if="you need to run commands to build, test, lint, or generate code">
Python goes through `uv` (`uv sync`; the `dev` group includes `eval`); the web app goes through `bun`, run from `web/`. Never `npm`, `yarn` or `pnpm`.

```bash
docker compose up -d --wait        # the eleven default services; app (the CLI) is the one without a healthcheck
bash scripts/smoke.sh              # 11 sequenced checks against the running stack
docker compose --profile prefect-exporter up -d   # optional profiles: prefect-exporter, gpu-metrics

uv run main.py ingest              # ingest DOCS_PATH into both stores
uv run main.py ingest --reingest   # re-process unchanged files (settings changes don't change content hashes)
uv run main.py chat                # ingest, then terminal Q&A (the default command; :quit exits)
uv run uvicorn varagity.api.main:create_app --factory --port 8000   # the API on the host
uv run --group eval main.py eval           # retrieval matrix + chunker sweep (Docker + live GPU services)
uv run --group eval main.py eval cookbook  # the same strategies on Anthropic's cookbook dataset; blurbs kept in data/eval/cookbook/blurbs/
uv run --group eval main.py eval ocr       # OCR engine benchmark
uv run --group eval main.py eval chat      # multi-turn chat-engine comparison
uv run main.py eval graph                  # graph-engine eval: live GPU services, no Docker stores (LightRAG is a main dependency)
uv run --group eval main.py eval phoenix [RUN] [--replace]   # upload a saved run to Phoenix (:6006)
curl -sX POST localhost:8000/api/graph/build -H 'content-type: application/json' -d '{}'   # graph builds are API-only

uv run pytest                      # unit suite, coverage floor 90% (pre-commit runs it without coverage, in parallel, when a commit touches what it reads)
uv run pytest -m integration       # real Postgres/ES via testcontainers (Docker)
uv run pytest -m e2e               # the full pipeline over tests/fixtures/corpus (Docker)
uv run pytest -m bakeoff           # the graph engine against the live GPU services
uv run ruff check . && uv run ruff format --check .
uv run mypy varagity
uv run pre-commit run --all-files
uv run mkdocs build --strict       # CI-gated; `uv run mkdocs serve` to preview
uv run python scripts/export_openapi.py   # refresh golden-docs/openapi.json after an API surface change

# from web/
bun run dev                        # dev server against NEXT_PUBLIC_API_URL
bun run test                       # Vitest; CI adds --coverage (floors on lib/)
bun run test -u                    # also rewrite the map's layout snapshot
bun run e2e                        # Playwright, opt-in: needs the live stack on :3000/:8000
bun run lint && bun run typecheck && bun run build
bun run gen:types                  # regenerate lib/types.ts from golden-docs/openapi.json
bun run check:types                # CI's check that lib/types.ts matches the snapshot
bun run build:docs-map             # rebuild golden-docs/assets/map/
```

`.env` holds the in-container values. Host-mode runs against the compose stack override `BASE_MODEL_API_URL`, `POSTGRES_HOST`, `ELASTICSEARCH_URL`, `PREFECT_API_URL` and `DOCS_PATH` with the host values `.env.example` notes beside each, and `EMBEDDING_API_URL`/`RERANK_API_URL` with the address `docker compose port infinity-embeddings 8081` prints; graph work also overrides `GRAPH_DOCS_PATH` and `GRAPH_STORAGE_PATH`. See "Host-vs-container `.env` usage" in `golden-docs/runbook.md`.

Torch comes from CPU-only wheels (`[tool.uv.sources]` in `pyproject.toml`): OCR runs on CPU, and the CUDA wheels would add several GB. Keep `pnpm-lock.yaml` out of `web/`: when `bun.lock` is missing, `bun install` converts it into one.
</important>

<important if="you are writing or editing comments or docstrings">
- A public object keeps its one-line summary; past that, write only a why: a constraint, a workaround, a measured number beside its constant, a hazard, or a decision the code can't show. Don't restate names, types or the body.
- `Args:` lists only the parameters that carry a why (D417 is off). A family's shared why is written once, at its home (`varagity/registry.py`, `varagity/retry_policy.py`, `varagity/api/__init__.py`, each flow module's docstring), not on every instance.
- Cite an ADR only for a decision the code can't explain. Route and wire-model docstrings are also the HTTP contract's prose, so editing one takes the API block's regeneration steps below.
</important>

<important if="you are adding a parser, chunking strategy, retriever, chat engine, graph engine or message source, or a new pluggable family">
- An implementation is one new file that registers itself with `@register("name")`, plus its import line in the package `__init__`; no caller changes (`varagity/registry.py`). A new retriever, chat engine or graph engine also adds its name to the vocabulary tuple in its `varagity/config.py` validator, which can't import the registry (that module's docstring says why). A new family gets a `Registry` in its package's `base.py`.
- OCR engines are not a registry: they are `OCR_ENGINE_FACTORIES` in `varagity/ingest/parsers/pdf.py`. Message sources are picked by sniffing the file (`matches()`), so no setting names them.
- `varagity/graph/engines/` stays import-light: an adapter imports its engine library inside `session()`, and a unit test fails if importing the package loads `lightrag`.
</important>

<important if="you are adding or changing an API route or a wire model in varagity/api/schemas.py">
- Async at the edge, sync underneath: keep the pipeline and the psycopg stores synchronous. Handlers over the stores are plain `def`, so FastAPI runs them in its threadpool (`varagity/api/__init__.py`).
- Route and wire-model docstrings become `golden-docs/openapi.json` and the JSDoc in `web/lib/types.ts`, and a route's `Raises:` is where its error codes are documented. After `scripts/export_openapi.py`, run `bun run gen:types`: only CI's `check:types` catches a stale `types.ts`, and `types.ts` is never hand-edited.
- Chat streams `retrieval → (reasoning | token | stats)* → done | error`, evidence before prose (`golden-docs/api.md`). Ingest, graph-build and backup status streams replay a run from its first frame.
</important>

<important if="you are writing React components or hooks in web/">
- Never call `useEffect` directly: `bun run lint` fails with the replacements, but pre-commit doesn't run it; CI does. The two sanctioned wrappers are `useMountEffect` and `useDebouncedValue` in `web/hooks/`.
</important>

<important if="you are fetching, caching or mutating server data in web/">
- Read server state through a `queryOptions` factory in `web/lib/queries.ts`, one per dataset; its header explains the keys and why the conversation list and transcript keys are disjoint.
- Mutations announce themselves on the window buses. `QueryBusBridge` (`web/components/query-bus-bridge.tsx`) is the only subscriber of the conversations, groups and settings buses and turns each event into `invalidateQueries`; components subscribe to `web/lib/ui-bus.ts` directly.
</important>

<important if="you are editing the codebase map: web/components/map/, web/lib/codebase-map*, web/lib/map-layout.ts, web/docs-map/ or web/app/globals.css">
- `golden-docs/assets/map/` is a committed build: run `bun run build:docs-map` after changing any input in `DOCS_MAP_INPUTS` (`web/docs-map/manifest.ts`). The Vitest guard that catches a stale bundle isn't in pre-commit; CI runs it.
- A change to the map data's visible text also needs `bun run test -u` (the layout snapshot `web/lib/codebase-map.layout.json`).
- Icon `src`s resolve through `useIconSrc` (`web/components/map/icon-base.ts`), never a literal `/map-icons/`, and the docs map's fonts stay a `url()` import in `web/docs-map/fonts.css`. Both files say why.
</important>

<important if="you move or rename a definition the codebase map pins: a flow, a registration, OCR_ENGINE_FACTORIES, situate_context or generate_answer_stream">
- The `path:line` pins in `web/lib/codebase-map.data.ts` are checked only against the file's length. Re-pin each to the first line of its definition (the decorator, where there is one), then `bun run test -u` and `bun run build:docs-map`.
</important>

<important if="you are adding or changing a Prefect flow or task in varagity/pipeline/">
- Only `varagity/pipeline/` imports `prefect`: its `__init__` exports `PREFECT_API_URL` first, because Prefect reads its environment at import time.
- Flows run in-process from the CLI and the API, with no workers or deployments. Every `@task` sets `cache_policy=NO_CACHE`.
- A task retries only where its flow module's docstring gives the reason: ingest's model and store tasks and eval's blurb fill do, and query-path tasks deliberately don't.
</important>

<important if="you are adding console output or logging in varagity/">
- Console output is the `verbose` level (0/1/2, validated by `check_verbose`) rendered by the `v_<name>` helpers in `varagity/debug/show.py`. Logging is configured once per process in `varagity/logging_setup.py`; a module only calls `logging.getLogger(__name__)`. The exceptions: the API's three runners attach a relay handler for a run, which copies its log lines into the status stream, and `varagity/graph/sources/imessage.py` configures its own when run as a script.
</important>

<important if="you are changing the Postgres schema">
- Add an ordered, `IF NOT EXISTS`-safe `varagity/stores/migrations/NNN_*.sql`. The API applies it at startup and tracks it by file name, so never edit an applied migration.
- `varagity/stores/schema.sql` defines only `documents` and `chunks`. It runs on a fresh Postgres volume and in the testcontainers stores, which apply no migrations, so a change to those two tables goes there too.
</important>

<important if="you are writing tests or deciding which suites to run">
- Unit tests mock HTTP with `respx`; route tests drive the app through `httpx.AsyncClient` (pytest-asyncio, auto mode) and parse SSE with `tests/sse.py`. The testcontainers setup for `-m integration` and `-m e2e` lives in `varagity/eval/containers.py`.
- CI's `checks` job runs ruff, mypy, the unit suite and `mkdocs build --strict`; its `web` job runs lint, `check:types`, Vitest with coverage and `next build`; a third job publishes the docs from `main`. Integration, e2e, bakeoff and Playwright run only locally.
- Vitest tests the logic in `web/lib/` (`web/lib/__tests__/`, under coverage floors); components are exercised only by Playwright against the live stack.
</important>

<important if="you are working on retrieval, chat engines, answer generation or the model clients">
- `RERANK_ENABLED`, `HYDE_ENABLED` and `CONDENSE_ENABLED` are kill switches, orthogonal to method and engine selection: off, `reranked` and `hyde` degrade to their base method and `condense_context` to `simple`, each logging it. A degraded condense turn still records its engine, with `condensed_query` NULL.
- New retrieval behaviour composes a base retriever, as `reranked` and `hyde` do, instead of forking fusion. Rerank may wrap HyDE (`RERANK_BASE_METHOD=hyde`), never the reverse: the cross-encoder must judge the real query.
- `LLMClient.generate()` returns `<think>` blocks unstripped. LLM output that feeds retrieval (the condensed query, the HyDE passage) must pass `clean_response()` and its label strip, or the reasoning becomes the search query.
- e5 is asymmetric: passages get no prefix, queries get `Instruct: …\nQuery: …`. Format through `varagity/models/embeddings.py`, never by hand.
- cl100k (`varagity/tokens.py`) undercounts the served model on digit-dense text (1.45× on a timestamp-and-coordinate export, 3× on bare digit runs). Content that must fit the llama.cpp window is counted with `LLMClient.count_served_tokens()`, as `fit_document_preamble` does.
</important>

<important if="you are working on ingestion, chunking or the ingest settings">
- Chunks live in both stores, joined by `(doc_id, original_index)`; `doc_id` hashes the path relative to `DOCS_PATH` with the file's content hash (`derive_doc_id`).
- Settings (`CONTEXTUALIZE`, `CHUNKING_STRATEGY`, chunk sizes) don't change content hashes, so unchanged files are skipped until a reingest. `CHUNK_SIZE` is in characters for `recursive_character` and `markdown_aware`, and in tokens for `token_based`, `docling_hybrid` and `semantic` (its ceiling; it splits where the topic shifts).
- The stale-corpus flag clears only when an API-driven `reingest=true` run completes: not after a CLI `--reingest`, a reverted setting, or an upload's auto-ingest.
- Docling and EasyOCR download their models on first use into `~/.cache`, which is the `model_cache` volume in the containers; tiktoken caches its file in the temp dir.
</important>

<important if="you are working on the graph corpus: varagity/graph/, the graph routes, runner or flows">
- The API process is the graph's only writer: the engine's storages are single-writer per workdir, so builds are API-only and no other process may open the workdir. Reads take no lock, so chat and `/graph` keep answering during a backfill (`varagity/graph/service.py`).
- Closing a LightRAG session resets the library's process-global shared dicts (`close()` in `varagity/graph/engines/lightrag.py`). Without that reset, the next build in the same process comes out silently empty.
- The engine drops a re-submitted `doc_id` in any status, so `varagity_manifest.json` (a content hash per `doc_key`) is what makes a build a diffing upsert. Never hand-write it or `varagity_graph_summary.json`, the size cache the status route and gauges read; `varagity/graph/manifest.py` owns both.
- `doc_key` is `{thread_id}::{day-span}`. `messages.target_corpus` records the corpus a turn asked for (NULL reads as `rag`), so a degraded graph turn keeps `'graph'` with `graph_evidence` NULL.
- `GRAPH_ENABLED=false` is a kill switch: graph uploads, builds and reads answer `403 graph_disabled`, and graph turns become document answers labelled `graph → documents`. The graph-stale flag is set by deleting a graph source file and cleared only by a completed API-driven rebuild (`reingest=true`).
</important>

<important if="you are working on corpus backups or restores: varagity/backup/, the backup routes or runner, or a varagity-exports/ folder">
- `varagity-exports/` at the top of `DOCS_PATH` and `GRAPH_DOCS_PATH` holds the bundles: discovery and the graph scan skip it, uploads refuse it (`reserved_path`), and the graph listing hides it. Never put corpus files there or edit a bundle by hand.
- `bundle.json` records each member's sha256. A restore checks every member as it loads it, and nothing takes effect until all of them matched (`varagity/backup/bundle.py`).
- A restore replaces, never merges, and calls no model. RAG reloads both tables in one transaction, then rebuilds BM25 from those rows; the graph swaps in its whole workdir, so `graphdata` needs room for two graphs. Never create `lightrag.{restore,previous,replaced}-*` folders by hand: the API heals an interrupted swap when it next builds its `GraphService`.
- Ingest, graph build, export and restore exclude each other through the in-process `CorpusGate` (`409 corpus_busy`). RAG adds a Postgres advisory lock (ingests take it shared, a restore exclusive) that keeps a CLI ingest and a restore apart (`varagity/api/corpus_gate.py`).
- While a restore runs, chat against that corpus answers `503 corpus_restoring`. The stale flag a restore leaves comes from the bundle, and a RAG restore also flags ingest-settings drift. A restore brings back neither chat history nor the settings drawer's overrides.
</important>

<important if="you are changing answer prompts, citation rendering, the evidence panel or page previews">
- `web/lib/citations.ts` turns `[SOURCE]` citations into chips before markdown parsing: a line-initial `[SOURCE]: …` is a CommonMark link-reference definition and would vanish. Graph turns cite transcript-day labels through the same `[SOURCE]` blocks, and the evidence decides where a cited token ends, in both marker forms.
- The CLI matches table, the evidence panel and the `message_sources.trace` snapshots all render one `RetrievalTrace` (`varagity/stores/records.py`). The snapshot keeps content, context and source, and `chunk_id` is a soft reference with no FK, so old conversations still explain themselves after a reingest.
- Preview endpoints degrade per document (`available: false` with a reason), never with a 500. `PREVIEW_*` settings are env-only.
</important>

<important if="you are working on metrics, Grafana dashboards or Prometheus">
- Metrics are per process: a CLI ingest records into its own registry, which nothing scrapes, so run ingests through the API or GUI to fill the Ingestion dashboard.
- The `varagity_corpus_*` gauges read pgvector at scrape time, so they see CLI ingests too; until the store is first reached they emit no samples, and an empty corpus reads 0. The `varagity_graph_*` gauges read the workdir's files, never the engine, and an unbuilt graph emits no samples.
- The optional prefect-exporter needs compose's `OFFSET_MINUTES: "1440"` (the image's default of 3 reads 0 between runs) and `PREFECT_API_URL` with its `/api` suffix (without it, the exporter crash-loops).
</important>

<important if="you are changing eval output: varagity/eval/, the CLI's _show_* renderers, or the /evals page">
- `web/lib/evals.ts` mirrors the `_show_*` renderers in `varagity/cli/app.py`: change them together.
</important>

<important if="a compose service is failing or misbehaving, or you are changing docker-compose.yml">
- Check the "Troubleshooting quick reference" table at the end of `golden-docs/runbook.md` first. Before changing a pinned setting, read its why: `docker-compose.yml`'s comments give llama.cpp's (`--parallel 1` above all), and the runbook's "The reranker rides the embedding container" gives infinity's `optimum` engine, GPU pinning and `'32;4'` batch cap.
- `pgdata` keeps the first-boot Postgres password: after a `.env` edit, host TCP auth fails while `docker compose exec postgres psql` still works (`ALTER USER`, or `down -v`).
- `NEXT_PUBLIC_API_URL` is baked in at build time, so changing it needs `docker compose build web`. A browser on another machine needs the host's LAN address there and in `API_CORS_ORIGINS`.
- Elasticsearch runs single-node, so `yellow` is healthy. With the host disk over 90% full, its default watermarks turn it `red` and writes hang; the testcontainers stores turn that check off.
- The api's read-only bind of `data/eval/results/` won't create the folder: if it is missing, `mkdir -p data/eval/results` before starting the api.
</important>

<important if="you want to know why something was designed the way it is">
- Docstrings and the `golden-docs/` pages describe the system as built. The ADRs in `golden-docs/adr/` are historical notes: read one only when the user asks (`.claude/settings.json` prompts first).
- Specs and plans live in the main checkout's untracked `thoughts/tasks/<feature>/`, which a fresh clone doesn't have.
</important>
