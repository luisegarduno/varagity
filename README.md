# Varagity

Full-stack RAG application with **Contextual Retrieval** — self-hosted and
GPU-accelerated, with a web GUI and a terminal client over the same pipeline.
Documents in `docs/` (PDF, Office, HTML, txt/md — with automatic OCR fallback
for scans) are parsed, chunked, situated with LLM-generated context blurbs,
and indexed into **both** pgvector (semantic) and Elasticsearch (contextual
BM25); questions are answered with grounded, cited answers via hybrid
rank-fusion retrieval, optionally re-ranked by a cross-encoder (the ≈67% tier
of the [Anthropic ladder](https://www.anthropic.com/news/contextual-retrieval)).
Every answer in the web app ships with a **"How this answer was built"**
evidence panel: per-chunk semantic/BM25/fusion/re-rank provenance, the
situating blurb, and inline `[SOURCE]` citation chips that link into it.
Every pipeline stage is a tracked Prefect task.

Alongside the document corpus there is a second one: drop an **iMessage
archive** in and Varagity extracts a knowledge graph from it, then answers
"who, with whom, and when" questions from that graph — same streaming, same
citations, evidence rendered as the conversation days it read. The whole
extracted graph is browsable at `/graph`. See
[the message graph](golden-docs/architecture.md#the-message-graph-graphrag).

-----------------------------

| Elegant Frontend | Codebase Map |
| ---------------- | ------------ |
| <img width="2542" height="1322" alt="image" src="https://github.com/user-attachments/assets/f864795d-f473-4af7-a1f6-23d958e01c54" /> | <img width="2292" height="1322" alt="image" src="https://github.com/user-attachments/assets/992c6a3c-25df-4035-9d73-26a7155edfa3" /> |

| Prefect Server | Grafana |
| -------------- | ------- |
| <img width="2531" height="1313" alt="image" src="https://github.com/user-attachments/assets/721d639d-c25b-484d-9985-d4e0be22c26c" /> | <img width="2243" height="931" alt="image" src="https://github.com/user-attachments/assets/771f73d9-601e-4bc2-82f1-df8618ecb5d8" /> |

-----------------------------

# Instructions

## Pre-Req's

*  \>=12GB's of disk space
* Two Nvidia GPUs (llama.cpp on GPU 0, infinity embeddings + reranker on
  GPU 1 — see the [runbook](golden-docs/runbook.md) to adapt the pinning)
* Model files on the host (bind-mounted, never copied into images):
  the llama.cpp `.gguf`, the `multilingual-e5-large-instruct` snapshot, and the
  `bge-reranker-v2-m3` snapshot with a pre-exported ONNX — paths & details in the
  [runbook](golden-docs/runbook.md#prerequisites)
* `Nvidia-Docker` must be setup
    <details><summary>Instructions (debian)</summary>

    1. Add the package repositories (modern method without apt-key)
        ```bash
        distribution=$(. /etc/os-release;echo $ID$VERSION_ID)

        curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

        curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
            sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
            sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
        ```

    2. Install nvidia-container-toolkit
        ```bash
        sudo apt-get update
        sudo apt-get install -y nvidia-container-toolkit
        ```

    3. Configure Docker to use the runtime
        ```bash
        sudo nvidia-ctk runtime configure --runtime=docker
        ```

    4. Lastly, restart docker daemon
        ```bash
        sudo systemctl restart docker
        ```
    </details>

## Running Varagity

1. Configure the environment (see the comments in the file — the checked-in
   values are the in-container ones):
    ```bash
    cp .env.example .env   # then set volumes, BASE_MODEL, keys/passwords
    ```

2. Put documents (`.pdf`; plain text `.txt`/`.md`/`.rst`; the Office
   families incl. OpenDocument and `.csv`; `.html`/`.xhtml`; or images
   `.png`/`.jpg`/… — OCR'd automatically) into `./docs/`, then bring up the
   stack — ten services with healthchecks;
   `--wait` returns once all are green:
    ```bash
    docker compose up -d --wait
    bash scripts/smoke.sh        # optional: sequenced checks across all ten services
    ```

3. Open **[http://localhost:3000](http://localhost:3000)** and ask a question.
   The answer streams token-by-token, and the evidence panel shows every
   retrieved chunk — its score, *why* it ranked there (semantic #, BM25 #,
   fused score, re-rank Δ), the situating context blurb, and the expandable
   full text; inline `[SOURCE]` chips scroll to the matching card.
   Conversations persist across restarts.

4. Optional — the message graph: copy an iMessage `chat.db` **and its
   `-wal`/`-shm` sidecars** onto the Corpus page's *Message graph* tab and
   press Build. Extraction is a background job that streams progress, is
   safe to kill, and **resumes by pressing Build again** (budget ~7 s per
   message — a 10k-message archive is about a day). Then flip the composer's
   source selector to *Messages* and ask; `/graph` draws what was extracted.
   Details in the
   [runbook](golden-docs/runbook.md#graph-corpus-operations).

5. Watch it work: Grafana at **[http://localhost:3001](http://localhost:3001)**
   renders the provisioned Query / Ingestion / Infra dashboards, no login
   needed (Prometheus itself: [http://localhost:9090](http://localhost:9090)).
   Metrics populate from API/GUI activity — CLI runs record into their own
   process, which is never scraped.

6. Prefer the terminal? The `app` container ingests on start; for an
   interactive session:
    ```bash
    docker compose run --rm app uv run main.py chat
    ```
    You get the matches table (with the same trace at `-v2`) and a grounded
    answer citing its `[SOURCE]`. Type `:quit` to exit.

To activate re-ranking, set `RETRIEVAL_METHOD=reranked` and
`RERANK_ENABLED=true` in `.env` — hybrid over-fetches `RERANK_CANDIDATES`,
the cross-encoder keeps the top `RERANK_TOP_N`.

### CLI

```bash
uv run main.py ingest              # ingest DOCS_PATH into both stores
uv run main.py ingest --reingest   # re-process after pipeline-setting changes
uv run main.py chat                # ingest, then Q&A loop (the default command)
uv run --group eval main.py eval       # retrieval matrix + chunker sweep
uv run --group eval main.py eval cookbook  # the same strategies on Anthropic's cookbook dataset
uv run --group eval main.py eval ocr   # OCR engine benchmark (CER/WER, pages/s)
uv run main.py eval graph              # GraphRAG regression harness (ADR-017)
uv run --group eval main.py eval phoenix   # a saved run into the optional Phoenix viewer
```

Every eval saves its run in `data/eval/results/`, and the web app's `/evals`
page opens each one as the tables the CLI printed for it, charting and
comparing the matrix and cookbook runs. For the per-question view, the
optional Phoenix profile
(`docker compose --profile phoenix up -d --wait phoenix`, then
[http://localhost:6006](http://localhost:6006)) takes a charted run through
`eval phoenix`, which re-runs nothing — see the
[runbook](golden-docs/runbook.md#the-phoenix-viewer-eval-phoenix).

Graph **builds** have no CLI command on purpose: the engine's storage is
single-writer and the API process owns it (`POST /api/graph/build`, or the
GUI's Build button).

Run on the host against the containerized services with localhost overrides —
see [host-vs-container `.env` usage](golden-docs/runbook.md#host-vs-container-env-usage).

### HTTP API

The web app is a pure client of the FastAPI service at
[http://localhost:8000](http://localhost:8000) (interactive OpenAPI docs at
`/docs`). `POST /api/chat` streams Server-Sent Events in a fixed order —
evidence before prose: `retrieval` (the provenance payload) → `reasoning`
(`<think>` tokens, when the model emits them) → `token` (answer deltas) →
`done` (ids, usage, per-stage latency). Conversations are exposed as REST
(`GET/POST/DELETE /api/conversations…`); `GET /api/health` reports per-service
reachability and `GET /api/config` lists the registered chunkers/retrievers/
OCR engines the UI builds its controls from. `POST /api/chat` with
`corpus: "graph"` answers from the message graph instead — same event order,
graph-shaped evidence — and `/api/graph/…` covers its corpus, its resumable
build (a second SSE protocol), its status, and the export the `/graph` view
draws.

The full as-built contract — corpus/settings routes included, plus both SSE
protocols and the error envelope — lives in
[`golden-docs/api.md`](golden-docs/api.md), rendered from an OpenAPI snapshot
(`golden-docs/openapi.json`) that a unit test guards against drift; regenerate
it with `uv run python scripts/export_openapi.py`.

Prefect UI (flow/task runs, logs, timings): [http://localhost:4200](http://localhost:4200).
Grafana (provisioned dashboards, anonymous viewing): [http://localhost:3001](http://localhost:3001);
Prometheus: [http://localhost:9090](http://localhost:9090).
Three more services are optional compose profiles, off by default:
`prefect-exporter` and `gpu-metrics` (dcgm-exporter) feed Prometheus, and
`phoenix` is the eval runs' per-question viewer at
[http://localhost:6006](http://localhost:6006).
Embeddings API docs (infinity): `http://<bound-interface>:8081/v1/docs` — the
binding is interface-specific; resolve it with
`docker compose port infinity-embeddings 8081`.

## Development

Python (this project uses [`uv`](https://github.com/astral-sh/uv)):

```bash
uv sync                            # install deps (incl. dev/eval groups)
uv run pytest                      # unit suite incl. async API tests (coverage floor: 90%)
uv run pytest -m integration       # real Postgres/ES via testcontainers (Docker)
uv run pytest -m e2e               # full ingest→query over the fixtures corpus (Docker)
uv run ruff check . && uv run ruff format --check .
uv run mypy varagity
uv run pre-commit run --all-files  # lint + format + types + unit tests
uv run mkdocs serve                # the golden-docs site, live-reloading
uv run uvicorn varagity.api.main:create_app --factory --port 8000   # API on the host
```

Frontend (`web/`, uses [`bun`](https://bun.sh) as its package manager — Node
stays the runtime for Next.js/Vitest/Playwright):

```bash
bun install                        # install dependencies (bun.lock)
bun run dev                        # dev server on :3000 (against NEXT_PUBLIC_API_URL)
bun run test                       # Vitest unit tests (coverage-gated in CI)
bun run e2e                        # opt-in Playwright e2e — bring the stack up first
bun run lint && bun run build
bun run gen:types                  # regenerate lib/types.ts from golden-docs/openapi.json
```

`NEXT_PUBLIC_API_URL` is baked in at **build** time — after changing it, rerun
`docker compose build web` (or restart `bun run dev`).

CI (GitHub Actions) runs two jobs on every push — **Python**: lint + format
check, mypy, the unit suite under the 90% coverage floor (API included), and
a strict docs build; **web**: `bun run lint`, the Vitest suite under a
coverage floor, and a production build. The integration/e2e suites and the Playwright
browser tests stay local — they need Docker and the live stack.
