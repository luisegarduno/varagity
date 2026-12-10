"""The HTTP API: FastAPI over the same flows the CLI runs.

The API lives inside the package so it imports the pipeline directly — no
network hop, and the "app is a client of every backing service" invariant
holds with a second front door. ``async`` at the edge, sync flows
underneath: endpoints run the synchronous pipeline in a threadpool while
the event loop streams SSE frames out. Handlers over the sync psycopg
stores are plain ``def`` for the same reason, so FastAPI runs them in its
threadpool.

Ingest, the graph build and the backups run as background jobs (the
``*_runner`` modules) that keep every event a run emits. A run's status
stream replays that backlog from the first frame, then follows the run live
until its terminal ``status`` frame, so a client that connects mid-run,
after the run ended, or on a reload folds the same frames into the same
view: the web panels keep no state of their own. With no run in this
process, the stream is a single idle ``status`` frame (``run: null``). A
run turns terminal and frees its corpus in one critical section, before
its terminal frame is published, so a client that starts the next run on
seeing that frame never meets a stale ``409 corpus_busy``.

Import ``create_app`` lazily from ``varagity.api.main`` (uvicorn's
``--factory`` target) — importing it pulls FastAPI and the whole pipeline.
"""
