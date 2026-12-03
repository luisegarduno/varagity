"""Typed application configuration.

Settings load from the process environment and the repo-root ``.env`` file
(see ``.env.example``). Modules read the :class:`Settings` object obtained via
:func:`get_settings` — never ``os.getenv`` — so configuration stays typed,
validated, and mockable in tests.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _parse_handle_name_pairs(text: str, *, source: str) -> dict[str, str]:
    """Parse ``handle=Name`` pairs from comma- and/or newline-separated text.

    The shared parser behind :attr:`Settings.graph_handle_name_map`: commas
    and newlines both separate entries, so the inline setting and a contacts
    file with one pair per line (with or without trailing commas) parse the
    same way. Blank entries are skipped; handle and name are stripped; a
    later duplicate handle wins.

    Args:
        text: The raw pairs text (the setting value or a file's content).
        source: Where ``text`` came from — the setting name or the file
            path — used in error messages.

    Returns:
        The parsed handle→display-name mapping.

    Raises:
        ValueError: If a non-empty entry lacks an ``=`` separator.
    """
    mapping: dict[str, str] = {}
    for raw in text.replace("\r", "").replace("\n", ",").split(","):
        entry = raw.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(
                f"{source} must contain handle=Name pairs, e.g. "
                f"'+15551234567=Bob,jane@x.com=Jane'; entry {entry!r} has no '='"
            )
        handle, _, name = entry.partition("=")
        mapping[handle.strip()] = name.strip()
    return mapping


class Settings(BaseSettings):
    """Application settings loaded from the environment and ``.env``.

    ``.env`` also carries lowercase Docker Compose interpolation variables
    (e.g. ``embeddings_volume``), so unknown keys are ignored rather than
    rejected.

    Defaults are the in-container values (see ``.env.example``); host runs
    override them via ``.env`` per the host-vs-container comment convention.

    Attributes:
        LOG_LEVEL: Root logging level name (e.g. ``"INFO"``, ``"DEBUG"``).
        DEFAULT_VERBOSE: Default console verbosity for public functions;
            ``0`` = off, ``1`` = low (names, counts), ``2`` = high (full
            metadata, panels).
        DOCS_PATH: Directory scanned for the ingest corpus.
        ALLOWED_EXTENSIONS: Comma-separated whitelist of ingestable file
            extensions. v2 widened the v1 ``.pdf``/``.txt``/``.md`` set with
            the office/web formats (spec_v2 §8.1); the post-v3 widening adds
            ``.rst``, ``.csv``, OpenDocument (``.odt``/``.ods``/``.odp``),
            the Office macro/template variants, ``.xhtml``, and bitmap
            images (``.png``/``.jpg``/… — OCR'd by the ``image`` parser).
        PDF_OCR_FALLBACK: Whether a PDF whose text-layer extraction comes
            up (near-)empty is automatically re-converted with OCR (plan
            decision #10). Off = pass 1's result stands and a textless PDF
            ends in the empty-extraction guard.
        PDF_OCR_MIN_CHARS: Below this many non-whitespace characters a
            pass-1 extraction counts as "no text layer" and triggers the
            OCR fallback.
        PDF_OCR_TEXTLESS_PAGE_RATIO: Textless-page share at or above which
            the OCR fallback triggers (catches mixed scanned/digital
            documents whose digital pages alone pass the length check).
        PDF_OCR_FORCE_FULL_PAGE: Escape hatch for corrupt-text-layer PDFs
            (garbage embedded text passes the content triggers): skip pass
            1 and OCR every page, ignoring embedded text. Off by default —
            digital pages of mixed documents keep their text layer.
        OCR_ENGINE: Registry name of the OCR engine used by the fallback
            (``easyocr`` | ``tesseract``; see
            ``varagity.ingest.parsers.pdf.OCR_ENGINE_FACTORIES``). EasyOCR
            is the benchmark-decided default (ADR-004): error-free on the
            fixture scans where Tesseract drops words; Tesseract trades
            that accuracy for ~5× throughput.
        OCR_LANGUAGES: Comma-separated ISO 639-1 language codes for OCR,
            primary language first (mapped per engine, e.g. ``en`` →
            Tesseract's ``eng``).
        PREVIEW_ENABLED: Kill switch for the evidence-panel page preview
            (ADR-010) — the ``RERANK_ENABLED`` pattern: off, the preview
            routes degrade (``available:false, reason:"preview_disabled"``)
            and the GUI falls back to the full-text view. Env-only by
            design (not runtime-overridable).
        PREVIEW_RENDER_WIDTH: Rendered page-image width in pixels for
            ``GET /api/documents/{doc_id}/preview/page/{page}`` (512–4096;
            height follows the page's aspect ratio).
        PREVIEW_MIN_COVERAGE: Word-trigram coverage floor in ``[0.0, 1.0]``
            below which a preview locate reports ``no_match`` instead of
            guessing a page.
        PREVIEW_CONVERT_TIMEOUT_S: Timeout in seconds for one LibreOffice
            PPTX→PDF conversion (the preview path's only subprocess).
        CHUNKING_STRATEGY: Registry name of the chunking strategy
            (``recursive_character`` | ``token_based`` | ``markdown_aware``
            | ``docling_hybrid`` | ``semantic`` — see ``varagity.chunking``;
            spec_v2 §7). Changing it doesn't change content hashes, so an
            unchanged corpus needs ``ingest --reingest`` to re-chunk.
        CHUNK_SIZE: Chunk size budget. The **unit is per strategy**
            (each module documents its own): characters for
            ``recursive_character`` and ``markdown_aware`` (spec §9.3);
            **tokens** for ``token_based``, ``docling_hybrid``, and
            ``semantic`` (aligned to e5's 512-token ceiling — spec_v2 §7).
        CHUNK_OVERLAP: Overlap between consecutive chunks, in the same
            unit as ``CHUNK_SIZE`` for that strategy (unused by
            ``docling_hybrid``, which merges instead of overlapping).
        CONTEXTUALIZE: Whether ingestion generates an LLM situating blurb per
            chunk (Contextual Retrieval, spec §9.4). ``False`` keeps the
            identity path (``contextualized_content = content``) — the
            non-contextual eval baseline and a throughput knob (plan
            decision #2). Toggling it does not change content hashes, so
            re-processing an unchanged corpus needs ``ingest --reingest``.
        EMBEDDING_MODEL: Served model name passed to the embeddings API (the
            infinity ``INFINITY_SERVED_MODEL_NAME`` string, verbatim).
        EMBEDDING_API_URL: OpenAI-compatible base URL of the infinity server.
        EMBEDDING_API_KEY: Bearer token for the infinity server.
        EMBEDDING_DIM: Embedding dimensionality (1024 for e5-large-instruct).
        EMBEDDING_BATCH_SIZE: Number of passages sent per embeddings request.
        BASE_MODEL: Filename of the llama.cpp ``.gguf`` model, relative to the
            bind-mounted ``${models_volume}`` directory.
        BASE_MODEL_API_URL: OpenAI-compatible base URL of the llama.cpp server.
        BASE_MODEL_API_KEY: Bearer token for the llama.cpp server (it runs
            unauthenticated in v1, but the OpenAI client requires a value).
        MAX_TOKENS: Generation cap per LLM response.
        LLM_TEMPERATURE: Sampling temperature for LLM responses.
        LLM_CONTEXT_TOKENS: The served model's context window, in tokens —
            must mirror the llama.cpp ``--ctx-size`` in
            ``docker-compose.yml``. llama.cpp (context shift disabled, its
            default) fails a request with a hard 500 once prompt + generated
            tokens reach the window, so generation caps are clamped against
            this value (:class:`varagity.models.llm.LLMClient`).
        CONTEXTUALIZE_MAX_TOKENS: Generation cap for the per-chunk situating
            blurbs (spec §9.4) — sized for a reasoning preamble plus a short
            blurb, deliberately far below the chat-sized ``MAX_TOKENS``: an
            8k reserve against a 16k window rejects any document over ~8k
            tokens. A blurb that overruns the cap degrades to "no context"
            via the empty-blurb path, never a failed ingest.
        CHAT_MODEL_TYPE: Model-registry type the chat surfaces (API + GUI)
            resolve their LLM with (``default`` | ``reasoning`` | ``tool``
            — the LLM aliases of :func:`varagity.models.registry.get_model`;
            spec_v2 §4.7's Generation "model type" knob). All three resolve
            to the single llama.cpp server in v2; the knob exists so the
            composer quick-toggle survives the aliases becoming separate
            servers post-v2.
        CHAT_ENGINE: Registry name of the chat engine preparing each turn's
            retrieval query (spec_v3 §4.2; see ``varagity.chat``). ``simple``
            searches with the user's words, verbatim (the stateless v2
            behavior); ``condense_context`` rewrites follow-ups into
            standalone search queries against the conversation history.
        CONDENSE_ENABLED: Kill switch for the condense stage, orthogonal to
            engine selection (spec_v3 §4.6 — the ``RERANK_ENABLED``
            pattern): with ``CHAT_ENGINE=condense_context`` and this off,
            the engine degrades to ``simple`` behavior (the identity split)
            and logs it.
        CONDENSE_MODEL_TYPE: Model-registry type the condense stage
            resolves its LLM with when the caller injects none (``default``
            | ``reasoning`` | ``tool`` — mirrors ``CHAT_MODEL_TYPE``). All
            three are one llama.cpp server today; the knob is the seam for
            pointing condensing at a smaller model without a code change.
        CONDENSE_HISTORY_TURNS: Maximum prior messages loaded for and fed
            to the condenser (6 = three user/assistant pairs). ``0``
            disables history — every turn then takes the no-history path
            and never condenses.
        CONDENSE_MAX_TOKENS: Generation cap for the condense call — sized
            for a reasoning preamble plus a one-sentence query, the
            ``CONTEXTUALIZE_MAX_TOKENS`` lesson over again: a reasoning
            model thinks before it answers, and a cap it can't finish
            under returns empty content, silently degrading every turn to
            the raw-query fallback (measured live in the chat-engine eval — 128
            starved the condenser on 11 of 11 follow-ups; a typical
            condense spends ~215 thinking tokens first).
        CONDENSE_MAX_CHARS: Length ceiling on the cleaned condense output;
            anything longer means the condenser misbehaved, and the raw
            query is searched instead (the spec_v3 §4.6 fallback).
        POSTGRES_HOST: PostgreSQL host (service name in-container).
        POSTGRES_PORT: PostgreSQL port.
        POSTGRES_DB: PostgreSQL database name.
        POSTGRES_USER: PostgreSQL user.
        POSTGRES_PASSWORD: PostgreSQL password (dev-only static credential).
        ELASTICSEARCH_URL: Base URL of the Elasticsearch server (BM25 store).
        BM25_INDEX_NAME: Name of the contextual BM25 index.
        PREFECT_API_URL: Base URL of the Prefect server's API. Exported to
            the process environment by ``varagity.pipeline`` **before**
            ``prefect`` is imported (Prefect captures its environment at
            import time), so flow/task runs are tracked by the compose
            ``prefect`` service.
        RETRIEVAL_METHOD: Registry name of the retrieval method (spec §10.1
            + spec_v2 §5 + ADR-016: ``semantic`` | ``bm25`` | ``hybrid`` |
            ``reranked`` | ``hyde``; the default is ``hybrid``).
        TOP_K: Number of chunks retrieved per query.
        SEMANTIC_WEIGHT: Hybrid rank-fusion weight of the semantic (pgvector)
            arm (spec §11.4). Must sum to 1.0 with ``BM25_WEIGHT``.
        BM25_WEIGHT: Hybrid rank-fusion weight of the BM25 (Elasticsearch)
            arm. Must sum to 1.0 with ``SEMANTIC_WEIGHT``.
        RERANK_ENABLED: Kill switch for the cross-encoder stage, orthogonal
            to method selection (spec_v2 §5.2): with
            ``RETRIEVAL_METHOD=reranked`` and this off, the ``reranked``
            retriever degrades to its base method's ranking and logs it.
        RERANK_MODEL: Served reranker name passed to the infinity
            ``/rerank`` endpoint, verbatim. Must be a cross-encoder
            (``bge-reranker-v2-m3``); infinity structurally rejects
            bi-encoders (e5, jina) at ``/rerank``. Also the Hugging Face
            repo the rerank length caps' tokenizer loads from, unless
            ``RERANK_TOKENIZER`` is set.
        RERANK_TOKENIZER: Where the tokenizer both rerank length caps count
            with comes from: the reranker's Hugging Face repo id, or the
            path of a ``tokenizer.json`` on disk, read without a network
            (an offline host's way around Hugging Face). Unset (``None``,
            the default, or empty) means ``RERANK_MODEL``, which works only
            while the served name is also the repo id: set this when
            infinity serves the reranker under an alias. Env-only by
            design, like the caps
            (:func:`varagity.models.rerank.truncate_rerank_tokens`).
        RERANK_API_URL: OpenAI-style base URL of the infinity server
            serving the reranker (``/rerank`` lives under the same ``/v1``
            prefix as embeddings).
        RERANK_API_KEY: Bearer token for the reranker (the same infinity
            key as embeddings).
        RERANK_TOP_N: Documents kept after re-ranking. Must be positive and
            ≤ ``RERANK_CANDIDATES``; with ``RETRIEVAL_METHOD=reranked``
            also ≤ ``TOP_K`` (rerank narrows; it can't invent candidates).
        RERANK_BASE_METHOD: Registry name of the retriever the ``reranked``
            method composes (``semantic`` | ``bm25`` | ``hybrid`` |
            ``hyde``; not ``reranked`` — no recursion). ``hyde`` here is
            the HyDE+rerank pairing (ADR-016): HyDE steers the candidate
            pool, the cross-encoder judges the user's real query.
        RERANK_CANDIDATES: Candidate-pool size over-fetched from the base
            retriever and cross-encoded per query (v2 plan decision #3 —
            the Anthropic cookbook's 150→20 over-fetch, scaled to this
            corpus).
        RERANK_MAX_DOC_TOKENS: Ceiling on each rerank document, counted in
            the reranker's own tokens — the blurb is trimmed before the
            chunk (:func:`varagity.retrieval.reranked.rerank_document`).
            With ``RERANK_MAX_QUERY_TOKENS`` it holds every pair inside the
            1,028 tokens infinity proves at startup (768 of document, 256
            of question, 4 special tokens); longer pairs can exhaust the
            reranker's GPU memory, after which it stops answering. Must be
            positive. Env-only by design (not runtime-overridable). If the
            tokenizer (``RERANK_TOKENIZER``) can't load, the cap counts
            characters instead: an approximation that usually trims more
            than it needs to, but no hard bound in tokens, since a
            character the tokenizer's normalizer expands becomes several
            tokens.
        RERANK_MAX_QUERY_TOKENS: Ceiling on the question the cross-encoder
            judges, counted in the reranker's own tokens: the other half of
            the pair budget ``RERANK_MAX_DOC_TOKENS`` describes. Only the
            cross-encoder sees the cut
            (:meth:`varagity.retrieval.reranked.RerankedRetriever.retrieve`);
            the base retriever, HyDE included, and the condenser get the
            whole question. The cut keeps the head, so when a question
            follows a long paste (a traceback, a log), the cross-encoder
            may not see the question's end, though retrieval used all of
            it. Must be positive. Env-only by design, like
            ``RERANK_MAX_DOC_TOKENS``. If the tokenizer can't load, the cap
            counts characters instead, the same approximation as
            ``RERANK_MAX_DOC_TOKENS``'s: usually a deeper cut than tokens,
            but no hard bound in tokens.
        HYDE_ENABLED: Kill switch for the hypothetical-passage stage,
            orthogonal to method selection (ADR-016 — the
            ``RERANK_ENABLED`` pattern): with ``RETRIEVAL_METHOD=hyde`` and
            this off, the ``hyde`` retriever degrades to its base method's
            raw-query retrieval and logs it.
        HYDE_BASE_METHOD: Registry name of the retriever the ``hyde``
            method composes (``semantic`` | ``hybrid``). Not ``bm25`` —
            it never consumes a query vector, so HyDE over it would be a
            paid LLM call with zero effect; not ``reranked`` — the
            cross-encoder must judge the user's real query, so rerank
            composes hyde (``RERANK_BASE_METHOD=hyde``), never the
            reverse; not ``hyde`` — no recursion.
        HYDE_MODEL_TYPE: Model-registry type the passage generator
            resolves its LLM with (``default`` | ``reasoning`` | ``tool``
            — mirrors ``CONDENSE_MODEL_TYPE``, and like it is the seam for
            pointing HyDE at a smaller model without a code change).
        HYDE_MAX_TOKENS: Generation cap for the hypothetical passage —
            sized for a reasoning preamble plus a 3–5 sentence passage
            (the ``CONDENSE_MAX_TOKENS`` lesson: a cap a reasoning model
            can't finish under returns empty content and silently degrades
            the query to the raw-query fallback; measured live, 512
            starved roughly a third of generations on this stack's
            reasoning model — a passage needs more room than a
            one-sentence condense).
        HYDE_MAX_CHARS: Length ceiling on the cleaned passage; anything
            longer means the generator misbehaved, and the raw query is
            searched instead (roughly a chunk's worth — e5 truncates the
            embedded probe at 512 tokens regardless).
        API_HOST: Bind address of the HTTP API server (spec_v2 §4.1).
        API_PORT: Port of the HTTP API server.
        API_CORS_ORIGINS: Comma-separated origins allowed CORS access to
            the API (the web app's origin; dev-only posture — spec_v2 §14).
        UPLOAD_MAX_MB: Per-file size cap for corpus uploads
            (``POST /api/documents``, spec_v2 §4.2).
        UPLOAD_MAX_FILES: Per-request file-count cap for corpus uploads
            (spec_v3 §5.2) — a dragged home directory gets a clean 422
            instead of a filled disk.
        UPLOAD_MAX_TOTAL_MB: Per-request size cap summed across every file
            of one upload (``UPLOAD_MAX_MB`` stays the per-file cap; this
            bounds the batch).
        UPLOAD_MAX_PATH_DEPTH: Maximum path segments (folders plus the file
            name) a relative upload path may carry (spec_v3 §5.2 — folder
            uploads preserve structure, bounded).
        METRICS_ENABLED: Whether the API serves ``GET /metrics`` (spec_v2
            §6). Gates the endpoint only — the in-app collectors always
            record (cheap in-memory counters).
        PROMETHEUS_PORT: Host port the compose ``prometheus`` service
            binds (compose interpolation; the app never dials it).
        GRAFANA_PORT: Host port the compose ``grafana`` service binds
            (compose interpolation; the container serves 3000 internally).
        GRAPH_ENABLED: Master kill switch for the graph subsystem (ADR-017's
            degrade semantics). Off, the graph corpus routes answer a
            structured ``403 graph_disabled`` and a graph-targeted chat turn
            degrades to a chunk-RAG answer — never a silent no-op. Selection
            and the toggle stay orthogonal, exactly as ``RERANK_ENABLED`` and
            ``CONDENSE_ENABLED`` do.
        GRAPH_DOCS_PATH: Directory holding the GraphRAG message corpus
            (copied iMessage ``chat.db`` files; spec_graphrag §10.2, Q4) — a
            separate root from ``DOCS_PATH``, gitignored like it, never mixed
            into the chunk-RAG corpus.
        GRAPH_UPLOAD_MAX_MB: Per-file size cap for graph corpus uploads
            (``POST /api/graph/documents``). Far above ``UPLOAD_MAX_MB``
            on purpose: that cap is document-sized, while a decade of
            iMessage history is one multi-gigabyte SQLite file.
        GRAPH_STORAGE_PATH: Root for the graph engine's self-stored working
            directory (``<root>/<engine>/``; ADR-017 pinned file storage). In
            compose this is the ``graphdata`` named volume, mounted into the
            **api** service only: the API process is the single writer, which
            is why there is deliberately no CLI graph build.
        GRAPH_ENGINE: Registry name of the graph engine
            (:data:`varagity.graph.base.GRAPH_ENGINE_REGISTRY`). Env-only —
            switching engines re-indexes the corpus from scratch, which is
            not a settings-drawer action. ADR-017 chose ``lightrag``.
        GRAPH_OWNER_ALIASES: Comma-separated names the owner is referred to
            by *in message text* (e.g. ``"John,John Doe"``); the first is
            the owner's display label (:attr:`graph_owner_label`). iMessage
            ego is structural (``is_from_me``); these only cover in-text
            mentions (spec_graphrag §10.1, Q6).
        GRAPH_HANDLE_NAMES: Comma-separated ``handle=Name`` pairs mapping raw
            iMessage handles (phone/email) to display names (e.g.
            ``"+15551234567=Bob,jane@x.com=Jane"``); unmapped handles fall
            back to the raw handle. Merged over the file's entries by
            :attr:`graph_handle_name_map` (an inline pair wins).
        GRAPH_HANDLE_NAMES_FILE: Optional path to a contacts file holding
            the same ``handle=Name`` pairs, one per line (trailing commas
            fine) — the bulk alternative to the inline setting (e.g.
            ``"./graph-docs/contacts.txt"``). Empty = no file.
        GRAPH_QUERY_MODE: Engine query mode a graph-targeted chat turn
            retrieves with (``local`` | ``global`` | ``hybrid`` | ``naive`` |
            ``mix``; :data:`varagity.graph.engines.lightrag.QUERY_MODES` is
            the vocabulary this validator mirrors). ``mix`` is the ADR-017
            acceptance gate's measured winner — it fuses the dual-level
            keyword retrieval with the chunk plane, which is what the
            transcript-grounded answers needed. Runtime-mutable (stage-2
            decision #2), unlike ``GRAPH_ENGINE``: re-reading the graph a
            different way costs a query, not a re-index.
        GRAPH_QUERY_PREFIX: Whether graph-engine *queries* are wrapped in
            e5's asymmetric instruction format (spec §9.5;
            :func:`varagity.models.embeddings.format_query` owns the format).
            Passages are never prefixed either way — which is what e5
            requires of documents — so this changes retrieval **without**
            re-embedding the graph. Off was the ADR-017 bake-off's recorded
            behavior; **on** is the shipped default, measured by the
            acceptance gate (2026-08-03: prefixed ``mix`` scored 0.4216 fact
            recall against the 0.37 bar).
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    LOG_LEVEL: str = "INFO"
    DEFAULT_VERBOSE: int = 1

    DOCS_PATH: str = "./docs"
    ALLOWED_EXTENSIONS: str = (
        ".pdf,.txt,.md,.rst,"
        ".docx,.docm,.dotx,.dotm,.pptx,.pptm,.potx,.potm,.ppsx,.ppsm,.xlsx,.xlsm,"
        ".csv,.odt,.ods,.odp,.html,.htm,.xhtml,"
        ".png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp"
    )

    PDF_OCR_FALLBACK: bool = True
    PDF_OCR_MIN_CHARS: int = 50
    PDF_OCR_TEXTLESS_PAGE_RATIO: float = 0.2
    PDF_OCR_FORCE_FULL_PAGE: bool = False
    OCR_ENGINE: str = "easyocr"  # benchmark-decided default (ADR-004)
    OCR_LANGUAGES: str = "en"

    PREVIEW_ENABLED: bool = True
    PREVIEW_RENDER_WIDTH: int = 1536
    PREVIEW_MIN_COVERAGE: float = 0.3
    PREVIEW_CONVERT_TIMEOUT_S: int = 120

    CHUNKING_STRATEGY: str = "recursive_character"
    CHUNK_SIZE: int = 400  # characters, not tokens (spec §9.3)
    CHUNK_OVERLAP: int = 50

    CONTEXTUALIZE: bool = True

    EMBEDDING_MODEL: str = "infloat/multilingual-e5-large-instruct"
    EMBEDDING_API_URL: str = "http://infinity-embeddings:8081/v1"
    EMBEDDING_API_KEY: str = "change-me"
    EMBEDDING_DIM: int = 1024
    EMBEDDING_BATCH_SIZE: int = 32

    BASE_MODEL: str = "Qwythos-9B-Claude-Mythos-5-1M-Q8_0.gguf"
    BASE_MODEL_API_URL: str = "http://llamacpp:8080/v1"
    BASE_MODEL_API_KEY: str = "none"
    MAX_TOKENS: int = 8192
    LLM_TEMPERATURE: float = 0.6
    LLM_CONTEXT_TOKENS: int = 16384
    CONTEXTUALIZE_MAX_TOKENS: int = 2048
    CHAT_MODEL_TYPE: str = "default"
    CHAT_ENGINE: str = "simple"
    CONDENSE_ENABLED: bool = True
    CONDENSE_MODEL_TYPE: str = "default"
    CONDENSE_HISTORY_TURNS: int = 6
    CONDENSE_MAX_TOKENS: int = 512
    CONDENSE_MAX_CHARS: int = 512

    POSTGRES_HOST: str = "postgres"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "varagity"
    POSTGRES_USER: str = "varagity"
    POSTGRES_PASSWORD: str = "change-me"

    ELASTICSEARCH_URL: str = "http://elasticsearch:9200"
    BM25_INDEX_NAME: str = "varagity_contextual_bm25"

    PREFECT_API_URL: str = "http://prefect:4200/api"

    RETRIEVAL_METHOD: str = "hybrid"
    TOP_K: int = 10
    SEMANTIC_WEIGHT: float = 0.8
    BM25_WEIGHT: float = 0.2

    RERANK_ENABLED: bool = False
    RERANK_MODEL: str = "BAAI/bge-reranker-v2-m3"
    RERANK_TOKENIZER: str | None = None  # repo id or tokenizer.json path; None: RERANK_MODEL
    RERANK_API_URL: str = "http://infinity-embeddings:8081/v1"
    RERANK_API_KEY: str = "change-me"
    RERANK_TOP_N: int = 5
    RERANK_BASE_METHOD: str = "hybrid"
    RERANK_CANDIDATES: int = 40
    # Both caps count the reranker's own tokens, and together they hold every
    # pair to the 1,028 that infinity proves at startup: 768 (document, cut by
    # rerank_document) + 256 (question, cut by RerankedRetriever.retrieve) + 4
    # (the pair's special tokens). While the tokenizer can't load they count
    # characters, which only approximates that bound.
    RERANK_MAX_DOC_TOKENS: int = 768
    RERANK_MAX_QUERY_TOKENS: int = 256

    HYDE_ENABLED: bool = True
    HYDE_BASE_METHOD: str = "hybrid"
    HYDE_MODEL_TYPE: str = "default"
    HYDE_MAX_TOKENS: int = 1024
    HYDE_MAX_CHARS: int = 2000

    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_CORS_ORIGINS: str = "http://localhost:3000"
    UPLOAD_MAX_MB: int = 50
    UPLOAD_MAX_FILES: int = 500
    UPLOAD_MAX_TOTAL_MB: int = 2048
    UPLOAD_MAX_PATH_DEPTH: int = 12

    METRICS_ENABLED: bool = True
    PROMETHEUS_PORT: int = 9090
    GRAFANA_PORT: int = 3001

    # Graph corpus (spec_graphrag §10) — the kill switch, the GraphRAG message
    # corpus root and its upload cap, the engine and its storage root, the
    # owner/handle identity the iMessage parser consumes, and the query-path
    # knobs (both gate-measured — ADR-017).
    GRAPH_ENABLED: bool = True
    GRAPH_DOCS_PATH: str = "./graph-docs"
    GRAPH_UPLOAD_MAX_MB: int = 4096
    GRAPH_STORAGE_PATH: str = "./graph-data"
    GRAPH_ENGINE: str = "lightrag"  # benchmark-decided default (ADR-017)
    GRAPH_OWNER_ALIASES: str = ""
    GRAPH_HANDLE_NAMES: str = ""
    GRAPH_HANDLE_NAMES_FILE: str = ""
    GRAPH_QUERY_MODE: str = "mix"  # gate-measured default (ADR-017)
    GRAPH_QUERY_PREFIX: bool = True  # gate-measured default (ADR-017)

    @property
    def allowed_extension_set(self) -> frozenset[str]:
        """Parsed ``ALLOWED_EXTENSIONS`` as a normalized set.

        Entries are lowercased, stripped, and guaranteed to start with a dot
        (``"md"`` and ``".md"`` are equivalent in the env value).

        Returns:
            The allowed extensions, e.g. ``frozenset({".pdf", ".txt", ".md"})``.
        """
        extensions = set()
        for raw in self.ALLOWED_EXTENSIONS.split(","):
            ext = raw.strip().lower()
            if not ext:
                continue
            extensions.add(ext if ext.startswith(".") else f".{ext}")
        return frozenset(extensions)

    @property
    def ocr_language_list(self) -> list[str]:
        """Parsed ``OCR_LANGUAGES`` as an ordered, deduplicated list.

        Order is preserved (OCR engines weight the primary language);
        entries are lowercased and stripped.

        Returns:
            The language codes, e.g. ``["en", "de"]``.
        """
        languages: list[str] = []
        for raw in self.OCR_LANGUAGES.split(","):
            code = raw.strip().lower()
            if code and code not in languages:
                languages.append(code)
        return languages

    @property
    def cors_origin_list(self) -> list[str]:
        """Parsed ``API_CORS_ORIGINS`` as an ordered, deduplicated list.

        Entries are stripped; trailing slashes are removed (an origin is
        scheme://host[:port], never a path).

        Returns:
            The allowed origins, e.g. ``["http://localhost:3000"]``.
        """
        origins: list[str] = []
        for raw in self.API_CORS_ORIGINS.split(","):
            origin = raw.strip().rstrip("/")
            if origin and origin not in origins:
                origins.append(origin)
        return origins

    @property
    def graph_owner_alias_list(self) -> list[str]:
        """Parsed ``GRAPH_OWNER_ALIASES`` as an ordered, deduplicated list.

        Order is preserved (the first alias is the owner's display label);
        entries are stripped.

        Returns:
            The owner's aliases, e.g. ``["John", "John Doe"]`` (empty
            when unset).
        """
        aliases: list[str] = []
        for raw in self.GRAPH_OWNER_ALIASES.split(","):
            alias = raw.strip()
            if alias and alias not in aliases:
                aliases.append(alias)
        return aliases

    @property
    def graph_owner_label(self) -> str:
        """The owner's display name for graph messages.

        The first configured alias, or ``"Me"`` when ``GRAPH_OWNER_ALIASES``
        is empty — the label the iMessage parser stamps on ``is_from_me``
        messages.

        Returns:
            The owner label.
        """
        aliases = self.graph_owner_alias_list
        return aliases[0] if aliases else "Me"

    @property
    def graph_handle_name_map(self) -> dict[str, str]:
        """The merged handle→display-name mapping for graph message sources.

        ``GRAPH_HANDLE_NAMES_FILE`` (when set) loads first, then the inline
        ``GRAPH_HANDLE_NAMES`` pairs overlay it — an inline pair overrides
        the file's for the same handle. Both accept ``handle=Name`` pairs
        separated by commas and/or newlines (see
        :func:`_parse_handle_name_pairs`). The file is read on access, not
        at load time, so it only needs to exist where graph parsing runs.

        Returns:
            The mapping, e.g. ``{"+15551234567": "Bob", "jane@x.com":
            "Jane"}`` (empty when neither setting is set).

        Raises:
            ValueError: If the configured file cannot be read, or an entry
                in it lacks an ``=`` separator.
        """
        mapping: dict[str, str] = {}
        if self.GRAPH_HANDLE_NAMES_FILE:
            path = Path(self.GRAPH_HANDLE_NAMES_FILE)
            try:
                content = path.read_text(encoding="utf-8-sig")
            except OSError as exc:
                raise ValueError(
                    f"GRAPH_HANDLE_NAMES_FILE {str(path)!r} cannot be read: {exc}"
                ) from exc
            mapping.update(_parse_handle_name_pairs(content, source=str(path)))
        mapping.update(
            _parse_handle_name_pairs(self.GRAPH_HANDLE_NAMES, source="GRAPH_HANDLE_NAMES")
        )
        return mapping

    @model_validator(mode="after")
    def _validate_api(self) -> "Settings":
        """Reject HTTP API/observability parameters outside their domains (spec_v2 §10).

        Returns:
            The validated settings instance.

        Raises:
            ValueError: If ``API_PORT``, ``PROMETHEUS_PORT``, or
                ``GRAFANA_PORT`` is not a valid TCP port, or
                ``UPLOAD_MAX_MB`` is not positive.
        """
        for name in ("API_PORT", "PROMETHEUS_PORT", "GRAFANA_PORT"):
            port = getattr(self, name)
            if not 0 < port < 65536:
                raise ValueError(f"{name} must be a valid TCP port (1–65535); got {port}")
        if self.UPLOAD_MAX_MB <= 0:
            raise ValueError(f"UPLOAD_MAX_MB must be positive; got {self.UPLOAD_MAX_MB}")
        return self

    @model_validator(mode="after")
    def _validate_upload_limits(self) -> "Settings":
        """Reject upload batch caps that cannot admit a valid batch (spec_v3 §5.2).

        ``UPLOAD_MAX_MB``'s own positivity lives in :meth:`_validate_api`;
        this validator owns the batch-level caps and their one cross
        constraint: a per-file cap above the whole batch's budget is a
        config bug, not a tighter limit.

        Returns:
            The validated settings instance.

        Raises:
            ValueError: If ``UPLOAD_MAX_FILES``, ``UPLOAD_MAX_TOTAL_MB``, or
                ``UPLOAD_MAX_PATH_DEPTH`` is not positive, or if
                ``UPLOAD_MAX_MB`` exceeds ``UPLOAD_MAX_TOTAL_MB``.
        """
        for name in ("UPLOAD_MAX_FILES", "UPLOAD_MAX_TOTAL_MB", "UPLOAD_MAX_PATH_DEPTH"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive; got {getattr(self, name)}")
        if self.UPLOAD_MAX_MB > self.UPLOAD_MAX_TOTAL_MB:
            raise ValueError(
                f"UPLOAD_MAX_MB ({self.UPLOAD_MAX_MB}) must not exceed "
                f"UPLOAD_MAX_TOTAL_MB ({self.UPLOAD_MAX_TOTAL_MB}) — a per-file cap "
                "above the whole batch's budget is a config bug"
            )
        return self

    @field_validator("OCR_LANGUAGES")
    @classmethod
    def _validate_ocr_languages(cls, value: str) -> str:
        """Reject an OCR language list with no usable entries.

        Args:
            value: The configured ``OCR_LANGUAGES`` value.

        Returns:
            The validated value, unchanged.

        Raises:
            ValueError: If no non-empty code remains after splitting.
        """
        if not any(part.strip() for part in value.split(",")):
            raise ValueError("OCR_LANGUAGES must list at least one language code, e.g. 'en'")
        return value

    @model_validator(mode="after")
    def _validate_pdf_ocr(self) -> "Settings":
        """Reject OCR-fallback trigger parameters outside their domains.

        Returns:
            The validated settings instance.

        Raises:
            ValueError: If ``PDF_OCR_MIN_CHARS`` is negative or
                ``PDF_OCR_TEXTLESS_PAGE_RATIO`` is not within ``[0.0, 1.0]``.
        """
        if self.PDF_OCR_MIN_CHARS < 0:
            raise ValueError(
                f"PDF_OCR_MIN_CHARS must be non-negative; got {self.PDF_OCR_MIN_CHARS}"
            )
        if not 0.0 <= self.PDF_OCR_TEXTLESS_PAGE_RATIO <= 1.0:
            raise ValueError(
                "PDF_OCR_TEXTLESS_PAGE_RATIO must be between 0.0 and 1.0; "
                f"got {self.PDF_OCR_TEXTLESS_PAGE_RATIO}"
            )
        return self

    @model_validator(mode="after")
    def _validate_preview(self) -> "Settings":
        """Reject page-preview parameters outside their domains (ADR-010).

        Returns:
            The validated settings instance.

        Raises:
            ValueError: If ``PREVIEW_RENDER_WIDTH`` is outside 512–4096,
                ``PREVIEW_MIN_COVERAGE`` is outside ``[0.0, 1.0]``, or
                ``PREVIEW_CONVERT_TIMEOUT_S`` is not positive.
        """
        if not 512 <= self.PREVIEW_RENDER_WIDTH <= 4096:
            raise ValueError(
                "PREVIEW_RENDER_WIDTH must be between 512 and 4096 pixels; "
                f"got {self.PREVIEW_RENDER_WIDTH}"
            )
        if not 0.0 <= self.PREVIEW_MIN_COVERAGE <= 1.0:
            raise ValueError(
                f"PREVIEW_MIN_COVERAGE must be between 0.0 and 1.0; got {self.PREVIEW_MIN_COVERAGE}"
            )
        if self.PREVIEW_CONVERT_TIMEOUT_S <= 0:
            raise ValueError(
                f"PREVIEW_CONVERT_TIMEOUT_S must be positive; got {self.PREVIEW_CONVERT_TIMEOUT_S}"
            )
        return self

    @field_validator("ALLOWED_EXTENSIONS")
    @classmethod
    def _validate_allowed_extensions(cls, value: str) -> str:
        """Reject an extension whitelist with no usable entries.

        Args:
            value: The configured ``ALLOWED_EXTENSIONS`` value.

        Returns:
            The validated value, unchanged.

        Raises:
            ValueError: If no non-empty extension remains after splitting.
        """
        if not any(part.strip() for part in value.split(",")):
            raise ValueError("ALLOWED_EXTENSIONS must list at least one extension, e.g. '.txt,.md'")
        return value

    @model_validator(mode="after")
    def _validate_sizes(self) -> "Settings":
        """Reject size parameters that cannot produce a valid pipeline run.

        Returns:
            The validated settings instance.

        Raises:
            ValueError: If ``CHUNK_SIZE``, ``EMBEDDING_DIM``,
                ``EMBEDDING_BATCH_SIZE``, ``MAX_TOKENS``, ``TOP_K``,
                ``LLM_CONTEXT_TOKENS``, or ``CONTEXTUALIZE_MAX_TOKENS`` is
                not positive, if ``CHUNK_OVERLAP`` is negative, if
                ``CHUNK_OVERLAP`` is not smaller than ``CHUNK_SIZE``, or if
                ``MAX_TOKENS``/``CONTEXTUALIZE_MAX_TOKENS`` is not smaller
                than ``LLM_CONTEXT_TOKENS`` (a generation cap that fills the
                whole window leaves no room for any prompt).
        """
        positives = (
            "CHUNK_SIZE",
            "EMBEDDING_DIM",
            "EMBEDDING_BATCH_SIZE",
            "MAX_TOKENS",
            "TOP_K",
            "LLM_CONTEXT_TOKENS",
            "CONTEXTUALIZE_MAX_TOKENS",
        )
        for name in positives:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive; got {getattr(self, name)}")
        if self.CHUNK_OVERLAP < 0:
            raise ValueError(f"CHUNK_OVERLAP must be non-negative; got {self.CHUNK_OVERLAP}")
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.CHUNK_OVERLAP}) must be smaller than "
                f"CHUNK_SIZE ({self.CHUNK_SIZE})"
            )
        for name in ("MAX_TOKENS", "CONTEXTUALIZE_MAX_TOKENS"):
            if getattr(self, name) >= self.LLM_CONTEXT_TOKENS:
                raise ValueError(
                    f"{name} ({getattr(self, name)}) must be smaller than "
                    f"LLM_CONTEXT_TOKENS ({self.LLM_CONTEXT_TOKENS}) — a generation "
                    "cap that fills the whole context window leaves no room for "
                    "any prompt"
                )
        return self

    @field_validator("RETRIEVAL_METHOD")
    @classmethod
    def _validate_retrieval_method(cls, value: str) -> str:
        """Reject retrieval methods outside the spec §10.1 / spec_v2 §5 / ADR-016 vocabulary.

        Membership in the vocabulary is validated here; registry membership
        is enforced by :func:`varagity.retrieval.get_retriever` at lookup
        time. The vocabulary is hard-coded (importing the retriever
        registry here would be circular — the retrievers read this module
        through their model/store clients); the tuple is regression-tested
        to equal ``varagity.retrieval.RETRIEVER_REGISTRY`` and grows in
        lockstep with it.

        Args:
            value: The configured ``RETRIEVAL_METHOD`` value.

        Returns:
            The validated value, unchanged.

        Raises:
            ValueError: If ``value`` is not ``semantic``, ``bm25``,
                ``hybrid``, ``reranked``, or ``hyde``.
        """
        allowed = ("semantic", "bm25", "hybrid", "reranked", "hyde")
        if value not in allowed:
            raise ValueError(f"RETRIEVAL_METHOD must be one of {allowed}; got {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_rerank(self) -> "Settings":
        """Reject rerank parameters that cannot produce a valid rerank stage.

        The cross-method constraints (spec_v2 §5.3): re-ranking *narrows* a
        wider candidate pool, so ``RERANK_TOP_N`` can never exceed the pool,
        and when the ``reranked`` method is selected it can't promise more
        results than ``TOP_K`` nor rerank a pool smaller than ``TOP_K``.
        The two length caps are checked here too: a non-positive
        ``RERANK_MAX_DOC_TOKENS`` would leave the cross-encoder no document
        to judge, and a non-positive ``RERANK_MAX_QUERY_TOKENS`` no
        question.

        Returns:
            The validated settings instance.

        Raises:
            ValueError: If ``RERANK_TOP_N`` is not in
                ``(0, RERANK_CANDIDATES]``, if ``RERANK_MAX_DOC_TOKENS`` or
                ``RERANK_MAX_QUERY_TOKENS`` is not positive, if
                ``RERANK_BASE_METHOD`` is not
                ``semantic``/``bm25``/``hybrid``/``hyde`` (``reranked``
                would recurse), or if ``RETRIEVAL_METHOD == "reranked"``
                with ``RERANK_TOP_N > TOP_K`` or
                ``RERANK_CANDIDATES < TOP_K``.
        """
        if not 0 < self.RERANK_TOP_N <= self.RERANK_CANDIDATES:
            raise ValueError(
                f"RERANK_TOP_N ({self.RERANK_TOP_N}) must be positive and at most "
                f"RERANK_CANDIDATES ({self.RERANK_CANDIDATES})"
            )
        if self.RERANK_MAX_DOC_TOKENS <= 0:
            raise ValueError(
                f"RERANK_MAX_DOC_TOKENS must be positive; got {self.RERANK_MAX_DOC_TOKENS}"
            )
        if self.RERANK_MAX_QUERY_TOKENS <= 0:
            raise ValueError(
                f"RERANK_MAX_QUERY_TOKENS must be positive; got {self.RERANK_MAX_QUERY_TOKENS}"
            )
        # `hyde` is a valid rerank base (ADR-016 — that composition *is*
        # the HyDE+rerank pairing); the reverse nesting is rejected by
        # `_validate_hyde`.
        allowed_bases = ("semantic", "bm25", "hybrid", "hyde")
        if self.RERANK_BASE_METHOD not in allowed_bases:
            raise ValueError(
                f"RERANK_BASE_METHOD must be one of {allowed_bases} (not 'reranked' — "
                f"no recursion); got {self.RERANK_BASE_METHOD!r}"
            )
        if self.RETRIEVAL_METHOD == "reranked":
            if self.RERANK_TOP_N > self.TOP_K:
                raise ValueError(
                    f"RERANK_TOP_N ({self.RERANK_TOP_N}) must not exceed TOP_K "
                    f"({self.TOP_K}) when RETRIEVAL_METHOD is 'reranked' — rerank "
                    "narrows; it can't invent candidates"
                )
            if self.RERANK_CANDIDATES < self.TOP_K:
                raise ValueError(
                    f"RERANK_CANDIDATES ({self.RERANK_CANDIDATES}) must be at least "
                    f"TOP_K ({self.TOP_K}) when RETRIEVAL_METHOD is 'reranked'"
                )
        return self

    @model_validator(mode="after")
    def _validate_hyde(self) -> "Settings":
        """Reject HyDE parameters outside their domains (ADR-016).

        ``HYDE_BASE_METHOD`` is deliberately narrower than the retriever
        registry: ``bm25`` never consumes a query vector (HyDE over it
        would be a paid LLM call with zero effect), ``reranked`` would
        invert the stacking (the cross-encoder must judge the user's real
        query — compose the pair as ``RERANK_BASE_METHOD=hyde`` instead),
        and ``hyde`` would recurse. ``HYDE_MODEL_TYPE``'s vocabulary is
        hard-coded for the same circular-import reason as
        :meth:`_validate_chat_model_type`.

        Returns:
            The validated settings instance.

        Raises:
            ValueError: If ``HYDE_BASE_METHOD`` is not ``semantic`` or
                ``hybrid``, if ``HYDE_MAX_TOKENS`` or ``HYDE_MAX_CHARS`` is
                not positive, or if ``HYDE_MODEL_TYPE`` is not ``default``,
                ``reasoning``, or ``tool``.
        """
        allowed_bases = ("semantic", "hybrid")
        if self.HYDE_BASE_METHOD not in allowed_bases:
            raise ValueError(
                f"HYDE_BASE_METHOD must be one of {allowed_bases} ('bm25' ignores query "
                "vectors; 'reranked' must compose hyde via RERANK_BASE_METHOD=hyde, not "
                f"the reverse); got {self.HYDE_BASE_METHOD!r}"
            )
        for name in ("HYDE_MAX_TOKENS", "HYDE_MAX_CHARS"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive; got {getattr(self, name)}")
        allowed_model_types = ("default", "reasoning", "tool")
        if self.HYDE_MODEL_TYPE not in allowed_model_types:
            raise ValueError(
                f"HYDE_MODEL_TYPE must be one of {allowed_model_types}; "
                f"got {self.HYDE_MODEL_TYPE!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_fusion_weights(self) -> "Settings":
        """Reject hybrid rank-fusion weights that don't form a convex blend.

        Returns:
            The validated settings instance.

        Raises:
            ValueError: If either weight is negative, or if
                ``SEMANTIC_WEIGHT + BM25_WEIGHT`` is not 1.0 (spec §6; checked
                with a small tolerance because the values arrive as decimal
                strings, e.g. ``0.7 + 0.3`` is not exactly ``1.0`` in binary
                floating point).
        """
        for name in ("SEMANTIC_WEIGHT", "BM25_WEIGHT"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative; got {getattr(self, name)}")
        total = self.SEMANTIC_WEIGHT + self.BM25_WEIGHT
        if abs(total - 1.0) > 1e-9:
            raise ValueError(
                f"SEMANTIC_WEIGHT ({self.SEMANTIC_WEIGHT}) + BM25_WEIGHT ({self.BM25_WEIGHT}) "
                f"must sum to 1.0; got {total}"
            )
        return self

    @field_validator("CHAT_MODEL_TYPE")
    @classmethod
    def _validate_chat_model_type(cls, value: str) -> str:
        """Reject chat model types outside the LLM aliases.

        The vocabulary is hard-coded (mirroring ``RETRIEVAL_METHOD``) because
        importing the model registry here would be circular — the registry's
        clients read this module. ``varagity.models.registry.LLM_MODEL_TYPES``
        is the same tuple, regression-tested to match.

        Args:
            value: The configured ``CHAT_MODEL_TYPE`` value.

        Returns:
            The validated value, unchanged.

        Raises:
            ValueError: If ``value`` is not ``default``, ``reasoning``, or
                ``tool`` (``embedding``/``rerank`` are not chat models).
        """
        allowed = ("default", "reasoning", "tool")
        if value not in allowed:
            raise ValueError(f"CHAT_MODEL_TYPE must be one of {allowed}; got {value!r}")
        return value

    @field_validator("CHAT_ENGINE")
    @classmethod
    def _validate_chat_engine(cls, value: str) -> str:
        """Reject chat engines outside the spec_v3 §4.2 vocabulary.

        The vocabulary is hard-coded (mirroring ``CHAT_MODEL_TYPE``) because
        importing the engine registry here would be circular —
        ``varagity/chat/`` reads this module through its model clients. The
        tuple is regression-tested to equal
        ``varagity.chat.CHAT_ENGINE_REGISTRY`` and grows in lockstep with
        it.

        Args:
            value: The configured ``CHAT_ENGINE`` value.

        Returns:
            The validated value, unchanged.

        Raises:
            ValueError: If ``value`` is not a registered engine name.
        """
        allowed = ("simple", "condense_context")
        if value not in allowed:
            raise ValueError(f"CHAT_ENGINE must be one of {allowed}; got {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_condense(self) -> "Settings":
        """Reject condense-stage parameters outside their domains (spec_v3 §4.6).

        ``CONDENSE_MODEL_TYPE``'s vocabulary is hard-coded for the same
        circular-import reason as :meth:`_validate_chat_model_type` — the
        model registry's clients read this module.

        Returns:
            The validated settings instance.

        Raises:
            ValueError: If ``CONDENSE_HISTORY_TURNS`` is negative, if
                ``CONDENSE_MAX_TOKENS`` or ``CONDENSE_MAX_CHARS`` is not
                positive, or if ``CONDENSE_MODEL_TYPE`` is not ``default``,
                ``reasoning``, or ``tool``.
        """
        if self.CONDENSE_HISTORY_TURNS < 0:
            raise ValueError(
                f"CONDENSE_HISTORY_TURNS must be non-negative (0 disables history); "
                f"got {self.CONDENSE_HISTORY_TURNS}"
            )
        for name in ("CONDENSE_MAX_TOKENS", "CONDENSE_MAX_CHARS"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive; got {getattr(self, name)}")
        allowed = ("default", "reasoning", "tool")
        if self.CONDENSE_MODEL_TYPE not in allowed:
            raise ValueError(
                f"CONDENSE_MODEL_TYPE must be one of {allowed}; got {self.CONDENSE_MODEL_TYPE!r}"
            )
        return self

    @field_validator("LLM_TEMPERATURE")
    @classmethod
    def _validate_llm_temperature(cls, value: float) -> float:
        """Reject sampling temperatures outside the OpenAI-compatible range.

        Args:
            value: The configured ``LLM_TEMPERATURE`` value.

        Returns:
            The validated value, unchanged.

        Raises:
            ValueError: If ``value`` is not within ``[0.0, 2.0]``.
        """
        if not 0.0 <= value <= 2.0:
            raise ValueError(f"LLM_TEMPERATURE must be between 0.0 and 2.0; got {value}")
        return value

    @field_validator("DEFAULT_VERBOSE")
    @classmethod
    def _validate_default_verbose(cls, value: int) -> int:
        """Reject verbosity defaults outside the supported levels.

        Args:
            value: The configured ``DEFAULT_VERBOSE`` value.

        Returns:
            The validated value, unchanged.

        Raises:
            ValueError: If ``value`` is not 0, 1, or 2.
        """
        if value not in (0, 1, 2):
            raise ValueError(f"DEFAULT_VERBOSE must be 0 (off), 1 (low), or 2 (high); got {value}")
        return value

    @field_validator("GRAPH_ENGINE")
    @classmethod
    def _validate_graph_engine(cls, value: str) -> str:
        """Reject graph engines outside the spec_graphrag §5.2 vocabulary.

        The vocabulary is hard-coded (mirroring :meth:`_validate_chat_engine`)
        because importing the engine registry here would be circular —
        ``varagity/graph/`` reads this module through its model clients and
        its own adapter. The tuple is regression-tested to equal
        ``varagity.graph.engines.GRAPH_ENGINE_REGISTRY`` and grows in lockstep
        with it.

        Args:
            value: The configured ``GRAPH_ENGINE`` value.

        Returns:
            The validated value, unchanged.

        Raises:
            ValueError: If ``value`` is not a registered engine name.
        """
        allowed = ("lightrag",)
        if value not in allowed:
            raise ValueError(f"GRAPH_ENGINE must be one of {allowed}; got {value!r}")
        return value

    @field_validator("GRAPH_QUERY_MODE")
    @classmethod
    def _validate_graph_query_mode(cls, value: str) -> str:
        """Reject graph query modes the engine would not accept.

        Hard-coded for the same circular-import reason as
        :meth:`_validate_graph_engine` — the adapter reads this module — and
        pinned by a regression test to
        :data:`varagity.graph.engines.lightrag.QUERY_MODES`, which is the
        engine's own vocabulary. Catching a typo here matters more than
        usual: the engine treats an unknown mode as its own default and
        answers anyway, so a misconfigured mode would be invisible.

        Args:
            value: The configured ``GRAPH_QUERY_MODE`` value.

        Returns:
            The validated value, unchanged.

        Raises:
            ValueError: If ``value`` is not one of the engine's modes.
        """
        allowed = ("local", "global", "hybrid", "naive", "mix")
        if value not in allowed:
            raise ValueError(f"GRAPH_QUERY_MODE must be one of {allowed}; got {value!r}")
        return value

    @field_validator("GRAPH_HANDLE_NAMES")
    @classmethod
    def _validate_graph_handle_names(cls, value: str) -> str:
        """Reject ``GRAPH_HANDLE_NAMES`` entries that are not ``handle=Name`` pairs.

        Delegates to :func:`_parse_handle_name_pairs` so a typo surfaces at
        load time, not as a silently mis-parsed handle. The file variant
        (``GRAPH_HANDLE_NAMES_FILE``) is deliberately *not* validated here —
        the file may not exist where settings load (e.g. in a container);
        :attr:`graph_handle_name_map` validates it on access instead.

        Args:
            value: The configured ``GRAPH_HANDLE_NAMES`` value.

        Returns:
            The validated value, unchanged.

        Raises:
            ValueError: If any non-empty entry lacks a ``=`` separator.
        """
        _parse_handle_name_pairs(value, source="GRAPH_HANDLE_NAMES")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide :class:`Settings` instance.

    The instance is created on first call and cached. Tests that need a
    fresh load (e.g. after patching the environment) call
    ``get_settings.cache_clear()`` or construct :class:`Settings` directly.

    Returns:
        The cached application settings.
    """
    return Settings()
