"""Typed application configuration.

Settings load from the process environment and the repo-root ``.env`` file
(see ``.env.example``). Modules read the ``Settings`` object obtained via
``get_settings`` — never ``os.getenv`` — so configuration stays typed,
validated, and mockable in tests.

The validators hard-code each vocabulary a registry owns: the retrieval
methods, the chat engines, the graph engines, the graph query modes and the
LLM model types. Importing a registry here would be circular, because each
of those packages reads this module, directly or through its clients. The
tuple↔registry tests in ``tests/unit/test_config.py`` hold every tuple equal
to its registry, so a new implementation fails there until its name is added
to the tuple here.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _parse_handle_name_pairs(text: str, *, source: str) -> dict[str, str]:
    """Parse ``handle=Name`` pairs separated by commas and/or newlines.

    Both separators work, so the inline setting and a contacts file with one
    pair per line (trailing commas or not) parse the same way. A later
    duplicate handle wins; ``source`` names the text in error messages.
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
        DOCS_PATH: Root of the ingest corpus (RAG input, not documentation).
        PDF_OCR_FALLBACK: Whether a PDF whose text-layer extraction comes
            up (near-)empty is re-converted with OCR. Off, pass 1's result
            stands and a textless PDF ends in the empty-extraction guard.
        PDF_OCR_MIN_CHARS: Below this many non-whitespace characters a
            pass-1 extraction counts as "no text layer" and triggers the
            OCR fallback.
        PDF_OCR_TEXTLESS_PAGE_RATIO: Textless-page share at or above which
            the OCR fallback triggers (catches mixed scanned/digital
            documents whose digital pages alone pass the length check).
        PDF_OCR_FORCE_FULL_PAGE: Escape hatch for corrupt-text-layer PDFs
            (garbage embedded text passes the content triggers): skip pass
            1 and OCR every page, ignoring embedded text. Off by default, so
            the digital pages of mixed documents keep their text layer.
        OCR_ENGINE: EasyOCR is the benchmark-decided default (ADR-004):
            error-free on the fixture scans where Tesseract drops words;
            Tesseract trades that accuracy for ~5× throughput.
        OCR_LANGUAGES: Comma-separated ISO 639-1 codes, primary language
            first; each engine maps them to its own (``en`` → Tesseract's
            ``eng``).
        PREVIEW_ENABLED: Kill switch for the evidence-panel page preview:
            off, the preview routes degrade (``available:false,
            reason:"preview_disabled"``) and the GUI falls back to the
            full-text view. Env-only by design.
        PREVIEW_MIN_COVERAGE: Word-trigram coverage below which a preview
            locate reports ``no_match`` instead of guessing a page.
        PREVIEW_CONVERT_TIMEOUT_S: Timeout for one LibreOffice PPTX→PDF
            conversion, the preview path's only subprocess.
        CHUNKING_STRATEGY: Changing it doesn't change content hashes, so an
            unchanged corpus needs ``ingest --reingest`` to re-chunk.
        CHUNK_SIZE: The unit is per strategy: characters for
            ``recursive_character`` and ``markdown_aware``; tokens for
            ``token_based``, ``docling_hybrid`` and ``semantic`` (aligned
            to e5's 512-token ceiling).
        CHUNK_OVERLAP: In ``CHUNK_SIZE``'s unit for the strategy; unused by
            ``docling_hybrid``, which merges instead of overlapping.
        CONTEXTUALIZE: Whether ingestion generates an LLM situating blurb per
            chunk. Off keeps ``contextualized_content = content``: the
            non-contextual eval baseline and a throughput knob. Toggling it
            does not change content hashes, so re-processing an unchanged
            corpus needs ``ingest --reingest``.
        EMBEDDING_MODEL: The infinity ``INFINITY_SERVED_MODEL_NAME`` string,
            verbatim.
        BASE_MODEL: Filename of the llama.cpp ``.gguf`` model, relative to the
            bind-mounted ``${models_volume}`` directory.
        BASE_MODEL_API_KEY: llama.cpp runs unauthenticated, but the OpenAI
            client requires a value.
        LLM_CONTEXT_TOKENS: The served model's context window, in tokens —
            must mirror the llama.cpp ``--kv-unified-per-slot`` in
            ``docker-compose.yml``. llama.cpp (context shift disabled, its
            default) fails a request with a hard 500 once prompt + generated
            tokens reach the window, so generation caps are clamped against
            this value (``varagity.models.llm.LLMClient``).
        LLM_SLOTS: How many requests llama.cpp decodes at once — must mirror
            its ``--parallel`` in ``docker-compose.yml``. A graph build
            keeps all but one busy; the last stays free for a chat turn.
        CONTEXTUALIZE_MAX_TOKENS: Generation cap for the per-chunk situating
            blurbs — sized for a reasoning preamble plus a short blurb,
            deliberately far below the chat-sized ``MAX_TOKENS``: an 8k
            reserve against a 16k window rejects any document over ~8k
            tokens. A blurb that overruns the cap degrades to "no context"
            via the empty-blurb path, never a failed ingest.
        CHAT_MODEL_TYPE: The LLM alias the chat surfaces (API + GUI) resolve
            their model with. All three aliases are the one llama.cpp server
            today; the knob exists so the composer quick-toggle survives the
            aliases becoming separate servers.
        CHAT_ENGINE: ``simple`` searches with the user's words, verbatim;
            ``condense_context`` rewrites follow-ups into standalone search
            queries against the conversation history.
        CONDENSE_ENABLED: Kill switch for the condense stage, orthogonal to
            engine selection (the ``RERANK_ENABLED`` pattern): with
            ``CHAT_ENGINE=condense_context`` and this off, the engine
            degrades to ``simple`` behavior and logs it.
        CONDENSE_MODEL_TYPE: The LLM alias the condense stage resolves when
            the caller injects none: the seam for pointing condensing at a
            smaller model without a code change.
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
            query is searched instead.
        PREFECT_API_URL: Exported to the process environment by
            ``varagity.pipeline`` **before** ``prefect`` is imported
            (Prefect captures its environment at import time), so flow and
            task runs reach the compose ``prefect`` service.
        RERANK_ENABLED: Kill switch for the cross-encoder stage, orthogonal
            to method selection: with ``RETRIEVAL_METHOD=reranked`` and this
            off, the ``reranked`` retriever degrades to its base method's
            ranking and logs it.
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
            design, like the caps.
        RERANK_API_URL: The infinity server's ``/v1`` base: ``/rerank`` lives
            under the same prefix as the embeddings.
        RERANK_BASE_METHOD: ``hyde`` here is the HyDE+rerank pairing
            (ADR-016): HyDE steers the candidate pool, the cross-encoder
            judges the user's real query. Not ``reranked``: no recursion.
        RERANK_CANDIDATES: Candidate pool over-fetched from the base
            retriever and cross-encoded per query: the Anthropic cookbook's
            150→20 over-fetch, scaled to this corpus.
        RERANK_MAX_DOC_TOKENS: Ceiling on each rerank document, in the
            reranker's own tokens; the blurb is trimmed before the chunk.
            With ``RERANK_MAX_QUERY_TOKENS`` it holds every pair inside the
            1,028 tokens infinity proves at startup: a longer pair can
            exhaust the reranker's GPU memory, after which it stops
            answering.
            Env-only by design. If the tokenizer can't load, both caps
            count characters instead, which usually trims more than it
            needs to but bounds nothing in tokens: a character the
            tokenizer's normalizer expands becomes several tokens.
        RERANK_MAX_QUERY_TOKENS: Only the cross-encoder sees this cut; the
            base retriever, HyDE included, and the condenser get the whole
            question. The cut keeps the head, so when a question follows a
            long paste (a traceback, a log), the cross-encoder may not see
            the question's end, though retrieval used all of it. Env-only
            by design.
        HYDE_ENABLED: Kill switch for the hypothetical-passage stage,
            orthogonal to method selection (the ``RERANK_ENABLED``
            pattern): with ``RETRIEVAL_METHOD=hyde`` and this off, the
            ``hyde`` retriever degrades to its base method's raw-query
            retrieval and logs it.
        HYDE_BASE_METHOD: ``semantic`` or ``hybrid``. Not ``bm25`` — it
            never consumes a query vector, so HyDE over it would be a
            paid LLM call with zero effect; not ``reranked`` — the
            cross-encoder must judge the user's real query, so rerank
            composes hyde (``RERANK_BASE_METHOD=hyde``), never the
            reverse; not ``hyde`` — no recursion.
        HYDE_MODEL_TYPE: The LLM alias the passage generator resolves: like
            ``CONDENSE_MODEL_TYPE``, the seam for pointing HyDE at a
            smaller model without a code change.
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
        API_CORS_ORIGINS: Comma-separated origins allowed CORS access to
            the API: the web app's origin, a dev-only posture.
        UPLOAD_MAX_FILES: Per-request file-count cap for corpus uploads, so
            a dragged home directory gets a clean 422 instead of a filled
            disk.
        UPLOAD_MAX_TOTAL_MB: Size cap summed across every file of one
            upload; ``UPLOAD_MAX_MB`` stays the per-file cap.
        UPLOAD_MAX_PATH_DEPTH: Folder uploads keep their structure, bounded
            to this many path segments (folders plus the file name).
        PROMETHEUS_PORT: Host port the compose ``prometheus`` service
            binds (compose interpolation; the app never dials it).
        GRAFANA_PORT: Host port the compose ``grafana`` service binds
            (compose interpolation; the container serves 3000 internally).
        GRAPH_ENABLED: Kill switch for the graph subsystem: off, the graph
            corpus routes answer a structured ``403 graph_disabled`` and a
            graph-targeted chat turn degrades to a chunk-RAG answer, never a
            silent no-op.
        GRAPH_DOCS_PATH: Root of the message corpus (copied iMessage
            ``chat.db`` files), separate from ``DOCS_PATH`` and never mixed
            into the chunk-RAG corpus.
        GRAPH_UPLOAD_MAX_MB: Far above ``UPLOAD_MAX_MB`` on purpose: that
            cap is document-sized, while a decade of iMessage history is
            one multi-gigabyte SQLite file.
        GRAPH_STORAGE_PATH: Root for the graph engine's working directory
            (``<root>/<engine>/``). In compose this is the ``graphdata``
            named volume, mounted into the **api** service only: the API
            process is the single writer, which is why there is
            deliberately no CLI graph build.
        GRAPH_ENGINE: Env-only — switching engines re-indexes the corpus
            from scratch, which is not a settings-drawer action. ADR-017
            chose ``lightrag``.
        GRAPH_OWNER_ALIASES: Comma-separated names the owner is referred to
            by *in message text*; the first is the owner's display label.
            iMessage marks the owner's own messages structurally
            (``is_from_me``), so these only cover in-text mentions.
        GRAPH_HANDLE_NAMES: Comma-separated ``handle=Name`` pairs mapping raw
            iMessage handles (phone/email) to display names (e.g.
            ``"+15551234567=Bob,jane@x.com=Jane"``); unmapped handles fall
            back to the raw handle. An inline pair wins over the file's.
        GRAPH_HANDLE_NAMES_FILE: A contacts file of the same pairs, one per
            line (trailing commas fine): the bulk alternative to the inline
            setting. Empty = no file.
        GRAPH_QUERY_MODE: ``mix`` is the ADR-017 acceptance gate's measured
            winner — it fuses the dual-level keyword retrieval with the
            chunk plane, which is what the transcript-grounded answers
            needed. Runtime-mutable, unlike ``GRAPH_ENGINE``: re-reading
            the graph a different way costs a query, not a re-index.
        GRAPH_QUERY_PREFIX: Whether graph-engine *queries* take e5's
            asymmetric instruction format
            (``varagity.models.embeddings.format_query``). Passages are
            never prefixed either way, which is what e5 requires of
            documents, so this changes retrieval **without** re-embedding
            the graph. On is the shipped default: prefixed ``mix`` scored
            0.4216 fact recall against the acceptance gate's 0.37 bar
            (ADR-017).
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
    OCR_ENGINE: str = "easyocr"
    OCR_LANGUAGES: str = "en"

    PREVIEW_ENABLED: bool = True
    PREVIEW_RENDER_WIDTH: int = 1536
    PREVIEW_MIN_COVERAGE: float = 0.3
    PREVIEW_CONVERT_TIMEOUT_S: int = 120

    CHUNKING_STRATEGY: str = "recursive_character"
    CHUNK_SIZE: int = 400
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
    LLM_SLOTS: int = 4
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
    RERANK_TOKENIZER: str | None = None
    RERANK_API_URL: str = "http://infinity-embeddings:8081/v1"
    RERANK_API_KEY: str = "change-me"
    RERANK_TOP_N: int = 5
    RERANK_BASE_METHOD: str = "hybrid"
    RERANK_CANDIDATES: int = 40
    # 768 (document, cut by rerank_document) + 256 (question, cut by
    # RerankedRetriever.retrieve) + 4 (the pair's special tokens) = the 1,028
    # tokens infinity proves at startup.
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

    GRAPH_ENABLED: bool = True
    GRAPH_DOCS_PATH: str = "./graph-docs"
    GRAPH_UPLOAD_MAX_MB: int = 4096
    GRAPH_STORAGE_PATH: str = "./graph-data"
    GRAPH_ENGINE: str = "lightrag"
    GRAPH_OWNER_ALIASES: str = ""
    GRAPH_HANDLE_NAMES: str = ""
    GRAPH_HANDLE_NAMES_FILE: str = ""
    GRAPH_QUERY_MODE: str = "mix"
    GRAPH_QUERY_PREFIX: bool = True

    @property
    def allowed_extension_set(self) -> frozenset[str]:
        """Parsed ``ALLOWED_EXTENSIONS``: lowercased, stripped, each with its leading dot.

        ``"md"`` and ``".md"`` are equivalent in the env value.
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
        """Parsed ``OCR_LANGUAGES``, deduplicated in order: engines weight the first."""
        languages: list[str] = []
        for raw in self.OCR_LANGUAGES.split(","):
            code = raw.strip().lower()
            if code and code not in languages:
                languages.append(code)
        return languages

    @property
    def cors_origin_list(self) -> list[str]:
        """Parsed ``API_CORS_ORIGINS``, deduplicated in order.

        Trailing slashes are removed: an origin is scheme://host[:port], never a path.
        """
        origins: list[str] = []
        for raw in self.API_CORS_ORIGINS.split(","):
            origin = raw.strip().rstrip("/")
            if origin and origin not in origins:
                origins.append(origin)
        return origins

    @property
    def graph_owner_alias_list(self) -> list[str]:
        """Parsed ``GRAPH_OWNER_ALIASES``, deduplicated in order: the first is the label."""
        aliases: list[str] = []
        for raw in self.GRAPH_OWNER_ALIASES.split(","):
            alias = raw.strip()
            if alias and alias not in aliases:
                aliases.append(alias)
        return aliases

    @property
    def graph_owner_label(self) -> str:
        """The owner's display name: the first alias, or ``"Me"``.

        The iMessage parser stamps it on ``is_from_me`` messages.
        """
        aliases = self.graph_owner_alias_list
        return aliases[0] if aliases else "Me"

    @property
    def graph_handle_name_map(self) -> dict[str, str]:
        """The merged handle→display-name mapping for graph message sources.

        ``GRAPH_HANDLE_NAMES_FILE`` (when set) loads first, then the inline
        ``GRAPH_HANDLE_NAMES`` pairs overlay it. The file is read on access,
        not at load time, so it only needs to exist where graph parsing runs.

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
        for name in ("API_PORT", "PROMETHEUS_PORT", "GRAFANA_PORT"):
            port = getattr(self, name)
            if not 0 < port < 65536:
                raise ValueError(f"{name} must be a valid TCP port (1–65535); got {port}")
        if self.UPLOAD_MAX_MB <= 0:
            raise ValueError(f"UPLOAD_MAX_MB must be positive; got {self.UPLOAD_MAX_MB}")
        return self

    @model_validator(mode="after")
    def _validate_upload_limits(self) -> "Settings":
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
        if not any(part.strip() for part in value.split(",")):
            raise ValueError("OCR_LANGUAGES must list at least one language code, e.g. 'en'")
        return value

    @model_validator(mode="after")
    def _validate_pdf_ocr(self) -> "Settings":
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
        if not any(part.strip() for part in value.split(",")):
            raise ValueError("ALLOWED_EXTENSIONS must list at least one extension, e.g. '.txt,.md'")
        return value

    @model_validator(mode="after")
    def _validate_sizes(self) -> "Settings":
        positives = (
            "CHUNK_SIZE",
            "EMBEDDING_DIM",
            "EMBEDDING_BATCH_SIZE",
            "MAX_TOKENS",
            "TOP_K",
            "LLM_CONTEXT_TOKENS",
            "LLM_SLOTS",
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
        allowed = ("semantic", "bm25", "hybrid", "reranked", "hyde")
        if value not in allowed:
            raise ValueError(f"RETRIEVAL_METHOD must be one of {allowed}; got {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_rerank(self) -> "Settings":
        """Re-ranking narrows a wider pool, so it can't keep more than the pool holds.

        And when ``reranked`` is the method, it can't promise more than
        ``TOP_K`` results nor rerank a pool smaller than ``TOP_K``.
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
        # `hyde` is a valid base: that composition *is* the HyDE+rerank
        # pairing. `_validate_hyde` rejects the reverse nesting.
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
        for name in ("SEMANTIC_WEIGHT", "BM25_WEIGHT"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative; got {getattr(self, name)}")
        total = self.SEMANTIC_WEIGHT + self.BM25_WEIGHT
        # A tolerance: the weights arrive as decimal strings, and 0.7 + 0.3
        # is not exactly 1.0 in binary floating point.
        if abs(total - 1.0) > 1e-9:
            raise ValueError(
                f"SEMANTIC_WEIGHT ({self.SEMANTIC_WEIGHT}) + BM25_WEIGHT ({self.BM25_WEIGHT}) "
                f"must sum to 1.0; got {total}"
            )
        return self

    @field_validator("CHAT_MODEL_TYPE")
    @classmethod
    def _validate_chat_model_type(cls, value: str) -> str:
        allowed = ("default", "reasoning", "tool")
        if value not in allowed:
            raise ValueError(f"CHAT_MODEL_TYPE must be one of {allowed}; got {value!r}")
        return value

    @field_validator("CHAT_ENGINE")
    @classmethod
    def _validate_chat_engine(cls, value: str) -> str:
        allowed = ("simple", "condense_context")
        if value not in allowed:
            raise ValueError(f"CHAT_ENGINE must be one of {allowed}; got {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_condense(self) -> "Settings":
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
        if not 0.0 <= value <= 2.0:
            raise ValueError(f"LLM_TEMPERATURE must be between 0.0 and 2.0; got {value}")
        return value

    @field_validator("DEFAULT_VERBOSE")
    @classmethod
    def _validate_default_verbose(cls, value: int) -> int:
        if value not in (0, 1, 2):
            raise ValueError(f"DEFAULT_VERBOSE must be 0 (off), 1 (low), or 2 (high); got {value}")
        return value

    @field_validator("GRAPH_ENGINE")
    @classmethod
    def _validate_graph_engine(cls, value: str) -> str:
        allowed = ("lightrag",)
        if value not in allowed:
            raise ValueError(f"GRAPH_ENGINE must be one of {allowed}; got {value!r}")
        return value

    @field_validator("GRAPH_QUERY_MODE")
    @classmethod
    def _validate_graph_query_mode(cls, value: str) -> str:
        """Reject a typo at load: the engine would quietly answer in its default mode instead."""
        allowed = ("local", "global", "hybrid", "naive", "mix")
        if value not in allowed:
            raise ValueError(f"GRAPH_QUERY_MODE must be one of {allowed}; got {value!r}")
        return value

    @field_validator("GRAPH_HANDLE_NAMES")
    @classmethod
    def _validate_graph_handle_names(cls, value: str) -> str:
        """Surface a malformed pair at load time, not as a silently mis-parsed handle.

        ``GRAPH_HANDLE_NAMES_FILE`` is deliberately not validated here: the
        file may not exist where settings load (e.g. in a container), so
        ``graph_handle_name_map`` validates it on access instead.
        """
        _parse_handle_name_pairs(value, source="GRAPH_HANDLE_NAMES")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide ``Settings`` instance, created on first call and cached.

    Tests that need a fresh load (e.g. after patching the environment) call
    ``get_settings.cache_clear()`` or construct ``Settings`` directly.
    """
    return Settings()
