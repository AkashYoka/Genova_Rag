"""
Application configuration via pydantic-settings.
All config is loaded from environment variables with sensible defaults.
A .env file is optional — local Ollama defaults work without one.

Critical STE / Textract / AI-trace ingest flags are hardcoded below and
re-applied in ``force_ingest_pipeline_flags`` so server Docker/.env cannot
silently disable STE+Bedrock or weaken table extraction.
"""
import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache
from pydantic import model_validator, field_validator

# Locked ingest/table-pipeline values (ignore conflicting OS / Docker env).
# Do not put machine-local paths (e.g. Scoop tessdata) here.
_FORCED_INGEST_PIPELINE_FLAGS: dict = {
    "PDF_LAYOUT_AWARE_ENABLED": True,
    "PDF_OCR_ENABLED": True,
    "PDF_OCR_BACKEND": "tesseract",
    "PDF_TEXTRACT_FALLBACK_ENABLED": True,
    "PDF_TEXTRACT_TABLES_ENABLED": True,
    "PDF_TEXTRACT_ASYNC_MULTIPAGE": False,
    "PDF_STE_TABLES_ENABLED": True,
    "PDF_STE_BEDROCK_ENABLED": True,
    "PDF_STE_BACKEND": "textract",
    "PDF_STE_USE_CACHE": True,
    "PDF_STE_OUTPUT_DIR": "./data/ste_runs",
    "PDF_STE_IOU_DEDUPE": 0.55,
    "PDF_STE_PAGES": "",
    "PDF_STE_SKIP_DETECT_WHEN_STE": True,
    "PDF_STE_MAX_WORKERS": 4,
    "PDF_STE_BEDROCK_MAX_WORKERS": 3,
    "PDF_STE_DPI": 150,
    "PDF_STE_BEDROCK_SKIP_SIMPLE": False,
    "PDF_INGEST_PROGRESS_MIN_INTERVAL_MS": 750,
    "AI_TRACE_ENABLED": True,
    "AI_TRACE_CAPTURE_PAYLOADS": True,
    "AI_TRACE_REDACT_PII": False,
    "AI_TRACE_CHUNK_PREVIEW_CHARS": 4000,
    "AI_TRACE_RETENTION_DAYS": 30,
    "AI_TRACE_AUDIT_ACCESS": True,
}


class Settings(BaseSettings):
    # ── App ──────────────────────────────────────────────
    APP_NAME: str = "Genova_Document_Assistant"
    SECRET_KEY: str = "change-me-in-production-please"
    DEBUG: bool = False
    ENVIRONMENT: str = "development"
    ALLOWED_ORIGINS: str = "http://localhost:3000,http://localhost:7860"
    # Comma-separated Host header allowlist for TrustedHostMiddleware.
    # Empty → localhost defaults in development; must be set in production.
    ALLOWED_HOSTS: str = ""

    # ── Logging ──────────────────────────────────────────
    # LOG_LEVEL: INFO (default) or DEBUG. Empty → INFO.
    LOG_LEVEL: str | None = None
    # LOG_FORMAT: text (local default) | json (production default). Empty → auto.
    LOG_FORMAT: str | None = None
    LOG_FILE: str = "./data/logs/app.log"


    # ── Database ─────────────────────────────────────────
    DATABASE_URL: str = "sqlite:///./data/app.db"
    DATABASE_POOL_SIZE: int = 10
    DATABASE_MAX_OVERFLOW: int = 20
    DATABASE_POOL_PRE_PING: bool = True

    # ── Auth ─────────────────────────────────────────────
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_EXPIRY_MINUTES: int = 15
    JWT_REFRESH_EXPIRY_DAYS: int = 7
    # Auth bypass disabled for security
    DEV_AUTH_BYPASS: bool = False
    # Optional bearer token required to scrape /metrics in production
    METRICS_ACCESS_TOKEN: str = ""
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""
    GOOGLE_DRIVE_REDIRECT_URI: str = "http://127.0.0.1:7860/api/v1/auth/google-drive/callback"
    # Dropbox document source (OAuth + public shared links). Credentials live in
    # the backend .env and are never exposed to the browser.
    DROPBOX_APP_KEY: str = ""
    DROPBOX_APP_SECRET: str = ""
    DROPBOX_REDIRECT_URI: str = "http://127.0.0.1:7860/api/v1/auth/dropbox/callback"
    # Microsoft OneDrive (Graph delegated OAuth). Secrets stay in backend .env.
    # Use tenant "common" + Entra signInAudience AzureADandPersonalMicrosoftAccount
    # for personal + work accounts. Redirect URI must match Entra exactly.
    MICROSOFT_CLIENT_ID: str = ""
    MICROSOFT_CLIENT_SECRET: str = ""
    MICROSOFT_TENANT_ID: str = "common"
    MICROSOFT_REDIRECT_URI: str = (
        "http://127.0.0.1:7860/api/v1/auth/onedrive/callback"
    )
    # Preconfigured shared folder shown in Settings → Integrations for testing.
    DROPBOX_TEST_SHARED_LINK: str = (
        "https://www.dropbox.com/scl/fo/bc9imczz3bxl5ya8l7cil/"
        "AN5l1yDnWejG9jYIR_fD6A0?rlkey=rp14xvckn7zin1bw4axe50bjt"
        "&st=tzxfo2y1&e=1&dl=0"
    )
    FRONTEND_URL: str = "http://localhost:3000"
    EMAIL_VERIFICATION_TOKEN_EXPIRE_HOURS: int = 24
    # POC / early deploy: allow login immediately after register (no email link).
    # Set true once SMTP is configured and verification emails are required.
    REQUIRE_EMAIL_VERIFICATION: bool = False

    # ── Email verification ───────────────────────────────
    MAIL_USERNAME: str = ""
    MAIL_PASSWORD: str = ""
    MAIL_FROM: str = ""
    MAIL_SERVER: str = ""
    MAIL_PORT: int = 587
    MAIL_STARTTLS: bool = True
    MAIL_SSL_TLS: bool = False

    # Google Drive background sync
    DRIVE_SYNC_ENABLED: bool = False
    DRIVE_SYNC_INTERVAL_MINUTES: int = 60
    # Dropbox autosync (new/updated files, remote deletions)
    DROPBOX_SYNC_ENABLED: bool = True
    DROPBOX_SYNC_INTERVAL_MINUTES: int = 60
    GOOGLE_SERVICE_ACCOUNT_FILE: str = ""

    # Celery / Redis background processing
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/1"
    CELERY_TASK_TRACK_STARTED: bool = True
    # Response/embedding cache (optional). Read via Settings so .env is honored.
    REDIS_URL: str | None = None
    # When set, injected into redis:// URLs that lack a password (compose/local).
    REDIS_PASSWORD: str = ""
    CACHE_TTL: int = 3600
    CACHE_LRU_MAX_SIZE: int = 128

    # ── Auth cookies (HttpOnly session; static-export compatible) ──
    # Cookies are always set on login/refresh. Frontends should prefer cookies
    # over localStorage. Body tokens remain for API clients / tests when enabled.
    AUTH_RETURN_BODY_TOKENS: bool = True
    COOKIE_SECURE: bool = False
    COOKIE_SAMESITE: str = "lax"  # lax | strict | none
    COOKIE_DOMAIN: str = ""
    AUTH_COOKIE_CSRF: bool = True

    # ── Document Processing ──────────────────────────────
    DOC_PROCESSING_TIMEOUT_MINUTES: int = 30
    DOC_PROCESSING_MAX_RETRIES: int = 3
    DOC_PROCESSING_RETRY_DELAY_SECONDS: int = 30
    DOC_CLEANUP_MAX_AGE_DAYS: int = 90
    # Max documents concurrently ``processing`` per user (others stay queued).
    INGEST_MAX_ACTIVE_PER_USER: int = 2
    INGEST_EMBED_BATCH_SIZE: int = 50
    # Bounded Titan/Ollama embed concurrency during indexing. 1 = serial.
    INGEST_EMBED_MAX_WORKERS: int = 8

    # ── File Upload ──────────────────────────────────────
    UPLOAD_DIR: str = "./data/uploads"
    MAX_UPLOAD_SIZE_MB: int = 50
    ALLOWED_EXTENSIONS: set = {"pdf", "docx", "txt", "md"}
    ALLOWED_MIME_TYPES: dict = {
        ".pdf": ["application/pdf"],
        ".docx": [
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/zip",
        ],
        ".txt": ["text/plain"],
        ".md": ["text/markdown"],

    }

    # ── PDF / document security gate ─────────────────────
    PDF_SECURITY_ENABLED: bool = True
    PDF_SECURITY_MAX_PAGES: int = 400
    PDF_SECURITY_MAX_OBJECTS: int = 20000
    PDF_SECURITY_MAX_DECOMPRESSED_MB: int = 200
    PDF_SECURITY_SCAN_TIMEOUT_SECONDS: int = 30
    PDF_SECURITY_INSPECT_TIMEOUT_SECONDS: int = 20
    PDF_SECURITY_QUARANTINE_DIR: str = "./data/quarantine"
    PDF_SECURITY_QUARANTINE_BUCKET: str = ""
    PDF_SECURITY_QUARANTINE_RETENTION_DAYS: int = 30
    # When true, a missing ClamAV daemon fails closed and the document is not approved.
    # Development defaults to false and still runs the local signature scan.
    PDF_SECURITY_REQUIRE_CLAMAV: bool = False
    CLAMAV_HOST: str = ""
    CLAMAV_PORT: int = 3310
    GUARDDUTY_MALWARE_ENABLED: bool = False
    GUARDDUTY_WEBHOOK_SECRET: str = ""
    PDF_SECURITY_QUARANTINE_PREFIX: str = "quarantine"
    PDF_SECURITY_APPROVED_PREFIX: str = "approved"

    # ── AWS S3 (per-user documents + sticky notes) ──────
    # Layout: s3://<bucket>/{user_id}/pdfs/<file>
    #     and s3://<bucket>/{user_id}/sticky_notes/notes.json
    # Optional S3_BASE_PREFIX inserts a root folder before {user_id}/.
    # Leave S3_BUCKET / AWS_S3_BUCKET empty to keep everything on local disk only.
    # Credentials come from the AWS provider chain (env vars, shared credentials
    # file, IAM role) — never from this file.
    S3_BUCKET: str = ""
    AWS_S3_BUCKET: str = ""          # preferred alias; copied into S3_BUCKET when set
    S3_BASE_PREFIX: str = "NoteBase"  # s3://bucket/NoteBase/{user_id}/…
    S3_REGION: str = ""              # falls back to AWS_REGION/AWS_DEFAULT_REGION
    S3_ENDPOINT_URL: str = ""        # optional: MinIO / LocalStack endpoint
    S3_PDFS_PREFIX: str = "pdfs"
    S3_NOTES_PREFIX: str = "sticky_notes"
    S3_SERVER_SIDE_ENCRYPTION: str = ""  # set to "AES256" to enable SSE (KMS)

    # ── RAG Pipeline ─────────────────────────────────────
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    # Stage-1 pool for hybrid RRF before cross-encoder. 40 improves whole-corpus
    # recall (~15k–30k chunks) without changing final TOP_K_RERANK context size.
    TOP_K_RETRIEVAL: int = 40
    TOP_K_RERANK: int = 8 # Final number of chunks to return after reranking

    # ── Hierarchical semantic chunking ───────────────────
    # The chunk-generation strategy is versioned so reindexing can supersede
    # old vectors without deleting the original uploaded PDF.
    #   semantic_llm  → LLM structure analysis with deterministic fallback
    #   deterministic → heading/paragraph based hierarchy, no LLM call
    #   legacy        → previous layout/recursive splitter (compatibility)
    CHUNK_STRATEGY: str = "semantic_llm"
    SEMANTIC_CHUNKING_ENABLED: bool = True
    SEMANTIC_CHUNKING_PROVIDER: str = "bedrock"  # bedrock (Nova 2 Lite) | ollama
    # Blank → BEDROCK_MODEL_ID (us.amazon.nova-2-lite-v1:0).
    SEMANTIC_CHUNKING_MODEL_ID: str = ""
    SEMANTIC_CHUNKING_MAX_INPUT_TOKENS: int = 6000
    SEMANTIC_CHUNKING_MAX_OUTPUT_TOKENS: int = 4096
    # Titan Text Embeddings V2 accepts 8192 tokens; stay conservative so a
    # chunk plus metadata is always safely embeddable.
    SEMANTIC_CHUNKING_MAX_CHUNK_TOKENS: int = 1800
    SEMANTIC_CHUNKING_MIN_CHUNK_TOKENS: int = 80
    SEMANTIC_CHUNKING_RETRIES: int = 2
    SEMANTIC_CHUNKING_TIMEOUT_SECONDS: int = 120
    SEMANTIC_CHUNKING_MAX_BLOCKS_PER_CALL: int = 120
    SEMANTIC_CHUNKING_BLOCK_PREVIEW_CHARS: int = 220
    # v2: TOC demotion + compact hierarchy (fewer false CONTENTS sections).
    SEMANTIC_CHUNKING_VERSION: str = "semantic-llm-v2"
    SEMANTIC_FALLBACK_VERSION: str = "semantic-fallback-v1"

    # ── Layout-aware PDF / OCR ───────────────────────────
    # Native text is kept when its extraction quality is good; scanned or
    # corrupt pages are OCR'd page-by-page. Diagnostics contain no secrets
    # and are safe to retain for reprocessing/audit.
    PDF_LAYOUT_AWARE_ENABLED: bool = True
    PDF_LAYOUT_WRITE_DIAGNOSTICS: bool = True
    PDF_LAYOUT_REPORT_DIR: str = "./data/layout_reports"
    PDF_OCR_ENABLED: bool = True
    PDF_OCR_BACKEND: str = "tesseract"  # auto | tesseract | rapidocr | easyocr
    PDF_OCR_DPI: int = 300
    PDF_OCR_PSM: int = 3
    PDF_OCR_LANG: str = "eng"
    PDF_OCR_TIMEOUT_SECONDS: int = 120
    PDF_OCR_MIN_CONFIDENCE: float = 20.0
    PDF_OCR_MIN_CHARS: int = 80
    PDF_OCR_MIN_ALNUM_RATIO: float = 0.55
    PDF_OCR_MAX_GARBAGE_RATIO: float = 0.15
    PDF_OCR_IMAGE_COVERAGE_THRESHOLD: float = 0.30
    PDF_OCR_TESSDATA_DIR: str = ""  # blank → TESSDATA_PREFIX / system tessdata
    PDF_TABLE_MAX_CHARS: int = 4000
    PDF_TABLE_SPLIT_ROWS: int = 40
    # Active PDF table extractor: render each PDF page to an image, then call
    # AWS Textract DetectDocumentText on that image (never send the PDF itself).
    # IAM: textract:DetectDocumentText only.
    PDF_TABLE_QUALITY_MIN_COLS: int = 2
    PDF_TABLE_QUALITY_MIN_ROWS: int = 1
    PDF_TABLE_QUALITY_MAX_EMPTY_CELL_RATIO: float = 0.65
    PDF_TABLE_QUALITY_MIN_STRUCTURE_CONFIDENCE: float = 0.35
    # Master switch for DetectDocumentText (name kept for env compatibility).
    PDF_TEXTRACT_FALLBACK_ENABLED: bool = True
    # Legacy alias; both FALLBACK_ENABLED and TABLES_ENABLED must be true to run.
    PDF_TEXTRACT_TABLES_ENABLED: bool = True
    PDF_TEXTRACT_TABULAR_ONLY: bool = True
    # Deprecated: whole-PDF StartDocumentTextDetection is disabled. Kept for env
    # compatibility; ignored by the image-only DetectDocumentText path.
    PDF_TEXTRACT_ASYNC_MULTIPAGE: bool = False
    PDF_TEXTRACT_ASYNC_POLL_SECONDS: float = 2.0
    PDF_TEXTRACT_ASYNC_TIMEOUT_SECONDS: int = 900
    PDF_TEXTRACT_REGION: str = ""  # blank → BEDROCK_REGION / AWS_REGION
    # 0 → reuse PDF_OCR_DPI (default 300, matching pdf_text_v6_stable RENDER_DPI).
    PDF_TEXTRACT_DPI: int = 0
    PDF_TEXTRACT_TIMEOUT_SECONDS: int = 60
    # Controlled concurrency for per-page DetectDocumentText (capped at 10 like v6).
    PDF_TEXTRACT_MAX_WORKERS: int = 10
    PDF_TEXTRACT_MIN_CONFIDENCE: float = 50.0
    # Optional debug dump of page images under PDF_LAYOUT_REPORT_DIR/textract_pages/.
    PDF_TEXTRACT_SAVE_PAGE_IMAGES: bool = False
    # After DetectDocumentText geometry, optionally ask Bedrock to rewrite weak
    # grids into the required fully-cellular format (domain-agnostic prompt).
    PDF_TABLE_LLM_NORMALIZE_ENABLED: bool = True
    PDF_TABLE_LLM_NORMALIZE_MAX_TOKENS: int = 8192
    # STE Textract AnalyzeDocument + Bedrock Nova 2 Lite (default on).
    # When enabled, STE tables are primary; overlapping DetectDocumentText
    # tables are deduped. Prose still uses the semantic chunker.
    # Engine: app/ste/ (AnalyzeDocument TABLES on page images).
    # Override with env PDF_STE_TABLES_ENABLED=false if needed.
    PDF_STE_TABLES_ENABLED: bool = True
    PDF_STE_BEDROCK_ENABLED: bool = True
    # Blank → BEDROCK_MODEL_ID (us.amazon.nova-2-lite-v1:0).
    PDF_STE_BEDROCK_MODEL_ID: str = ""
    PDF_STE_BACKEND: str = "textract"  # textract | pymupdf | auto
    # Deprecated (Docling removed); kept so old .env keys do not crash Settings.
    PDF_STE_TABLEFORMER_MODE: str = "accurate"
    PDF_STE_OUTPUT_DIR: str = "./data/ste_runs"
    PDF_STE_USE_CACHE: bool = True
    PDF_STE_AWS_REGION: str = ""  # blank → PDF_TEXTRACT_REGION / BEDROCK_REGION
    # Page+bbox IoU threshold for preferring STE over DetectDocumentText duplicates.
    PDF_STE_IOU_DEDUPE: float = 0.55
    # Optional 1-based page subset for STE only (comma-separated), e.g. "5,6,19".
    # Blank → all pages (tables_only gate still applies). Prose path unchanged.
    PDF_STE_PAGES: str = ""
    # Performance: when STE is primary, skip DetectDocumentText (largest win).
    # Prose uses native/OCR text; STE owns tables. Set false to keep Detect merge.
    PDF_STE_SKIP_DETECT_WHEN_STE: bool = True
    # Parallel AnalyzeDocument page workers (I/O bound; capped).
    PDF_STE_MAX_WORKERS: int = 4
    # Parallel Bedrock reconstruction workers (I/O bound; capped).
    PDF_STE_BEDROCK_MAX_WORKERS: int = 3
    # STE page-render DPI (150 is usually enough for AnalyzeDocument TABLES).
    PDF_STE_DPI: int = 150
    # Skip Bedrock when Textract grid already looks simple/high-confidence.
    # Always run Bedrock on STE tables by default. Skipping "simple" grids
    # left Textract false header bands as ``Header / first-row`` paths.
    PDF_STE_BEDROCK_SKIP_SIMPLE: bool = False
    # Debounce Document.processing_progress DB writes (ms).
    PDF_INGEST_PROGRESS_MIN_INTERVAL_MS: int = 750
    # RAGAS evaluation (scripts/evaluate_ragas.py)
    RAGAS_ENABLED: bool = True
    RAGAS_REPORT_DIR: str = "data/evals/ragas/reports"
    RAGAS_DATASET_DIR: str = "data/evals/ragas/datasets"

    # ── Hybrid Search / RRF ───────────────────────────────
    USE_HYBRID_SEARCH: bool = True   # set to False to fall back to vector-only
    RRF_K: int = 60                  # RRF rank constant; 60 is the standard default
    # Process-local LRU for HMAC-verified BM25 pickles (mtime+size keyed).
    # 0 disables caching (reload from disk every query — useful for A/B benches).
    BM25_CACHE_MAX_ENTRIES: int = 512
    # Parallel pickle load+score for multi-doc / whole-corpus BM25. 1 = serial.
    BM25_QUERY_WORKERS: int = 8
    # Overlap Chroma dense query with BM25 in stage-1 (ThreadPool, 2 workers).
    RETRIEVAL_PARALLEL_HYBRID: bool = True
    # Cap Bedrock rerank inputs by RRF score without lowering TOP_K_RETRIEVAL.
    # Preserves recall of the stage-1 pool while bounding network payload.
    RERANK_MAX_CANDIDATES: int = 80
    # When True, shrink the Bedrock pool for strong/scoped hits (never below
    # RERANK_ADAPTIVE_MIN / TOP_K_RETRIEVAL floor applied in retriever).
    RERANK_ADAPTIVE_CANDIDATES: bool = True
    RERANK_ADAPTIVE_MIN: int = 40
    RERANK_ADAPTIVE_SCOPED: int = 60
    # Process/Redis cache of Bedrock rerank score vectors (auth-scoped keys).
    RERANK_RESULT_CACHE_ENABLED: bool = True
    RERANK_RESULT_CACHE_TTL: int = 1800
    # HyDE: embed a hypothetical document for dense search only (BM25 stays on
    # the original question). Default off (always-on adds an LLM call per ask).
    HYDE_ENABLED: bool = False
    # When stage-1 top RRF is weak, run one HyDE dense pass (vocab mismatch aid)
    # without requiring HYDE_ENABLED for every query.
    HYDE_ON_LOW_CONFIDENCE: bool = True
    # Skip low-confidence HyDE when a single document is already attached
    # (scoped dense+BM25 is usually enough; saves an LLM call).
    HYDE_SKIP_WHEN_SCOPED: bool = True
    HYDE_MAX_TOKENS: int = 256
    HYDE_TEMPERATURE: float = 0.3
    # Cross-doc diversity after rerank (boilerplate / near-dup labels).
    RAG_CROSS_DOC_DEDUP_ENABLED: bool = True
    RAG_CROSS_DOC_DEDUP_CHARS: int = 160
    RAG_MAX_CHUNKS_PER_DOCUMENT: int = 3
    # Multi-attach fair-merge is O(N retrieves). Above this, one $in pass is used.
    MULTI_ATTACH_FAIR_MERGE_MAX_DOCS: int = 20
    # Pull neighboring chunks when a hit is a table or references Table N.
    RAG_EXPAND_ADJACENT_CHUNKS: bool = True
    RAG_ADJACENT_CHUNK_WINDOW: int = 1
    # Adjacent expand is expensive for table-heavy dosing questions; off by default.
    RAG_EXPAND_ADJACENT_FOR_TABLES: bool = False
    # Hard cap on assembled Document Context chars (~7–10k tokens for dense tables).
    # Raised so one scoped full grid + pruned facts fit without truncating mid-table.
    RAG_CONTEXT_MAX_CHARS: int = 36000
    # TableRAG: structured SQL storage + layout ``table`` vector chunks only.
    TABLE_RAG_ENABLED: bool = True
    TABLE_RAG_MAX_ROWS_PER_TABLE: int = 200
    TABLE_RAG_HYDRATE_ON_RETRIEVE: bool = True
    # Skip SQL hydrate when top chunks have no table signals (paragraph-only).
    TABLE_RAG_SKIP_HYDRATE_WITHOUT_TABLE_HITS: bool = True
    # Process-local LRU for hydrated table SQL rows (user+doc+table+version).
    TABLE_RAG_SQL_CACHE_MAX_ENTRIES: int = 256
    TABLE_RAG_INDEX_VERSION: str = "v3_layout_table"
    # Final chunk count for table-modality answers (token control).
    # Keep ≥ TOP_K_RERANK so sibling dosing matrices are not sliced off before
    # caption boost can promote the matching table (was 5 → T1 lost at rank 7).
    TABLE_RAG_ANSWER_TOP_K: int = 8
    # Slim markdown grids in prompts (vs per-cell [r,c|header]=value).
    TABLE_RAG_PROMPT_SLIM: bool = True
    # Max body rows in the LLM table appendix (structured lookups pass all rows).
    TABLE_RAG_PROMPT_MAX_ROWS: int = 8
    # Fully expand top-N caption-overlapping tables into cell facts + full grid;
    # remaining retrieved tables get a caption stub (budget + focus).
    TABLE_RAG_FULL_FACT_TABLES: int = 4
    # Prefer hydrated table_prompt_block over duplicating chunk text.
    TABLE_RAG_SKIP_CHUNK_TEXT_WHEN_HYDRATED: bool = True
    # LLM table understanding during semantic chunking (interpretation only).
    TABLE_RAG_LLM_UNDERSTANDING_ENABLED: bool = True
    TABLE_RAG_LLM_BATCH_SIZE: int = 2
    TABLE_RAG_LLM_MAX_TABLES: int = 20
    # Sample rows passed to understanding LLM (full grid is covered by profiles).
    TABLE_RAG_LLM_PROMPT_ROWS: int = 5
    TABLE_RAG_LLM_MAX_OUTPUT_TOKENS: int = 2048
    # Deprecated: interpretation is folded into table_card (kept for env compat).
    TABLE_RAG_SEPARATE_INTERPRETATION_EMBEDDING: bool = False
    # Deprecated: table_card / table_row_window indexing removed (env compat only).
    TABLE_RAG_ROW_WINDOW_THRESHOLD: int = 10
    TABLE_RAG_ROW_WINDOW_SIZE: int = 8
    TABLE_RAG_MAX_ROW_WINDOWS: int = 40
    # LLM query rewrite is OFF by default; only used as low-confidence fallback.
    TABLE_RAG_QUERY_REWRITE_ENABLED: bool = False
    # RRF scale with k=60 → scores ≈ 1/(60+rank) ∈ ~0.0125–0.033 (not cosine 0–1).
    # Single-list rank-1 ≈ 1/61 ≈ 0.0164. Threshold must sit *below* that so a
    # good one-retriever hit does not fire an extra LLM rewrite. ~rank-12 single
    # list: 1/(60+12) ≈ 0.0139 → use 0.014.
    TABLE_RAG_REWRITE_FALLBACK_THRESHOLD: float = 0.014
    # Coordinate selector: top-K hydrated tables sent to the LLM.
    # 4 was too aggressive: sibling dosing/spec matrices often ranked 5–10 and
    # never reached the selector, causing abstentions or wrong-table answers.
    TABLE_RAG_SELECTOR_TOP_K: int = 8
    # Pull other tables that share a section with a retrieved hit so sibling
    # matrices (same section, different applicability) are comparable.
    TABLE_RAG_SIBLING_EXPAND: bool = True
    # LLM table selector / iterative evidence removed — flags kept for env compat.
    TABLE_RAG_SELECTOR_ENABLED: bool = False
    TABLE_RAG_ITERATIVE_ENABLED: bool = False
    TABLE_RAG_MAX_ITERATIONS: int = 0
    TABLE_RAG_ITERATIVE_TOP_K: int = 6
    # Per-query RAG debug payload (redacted by default).
    RAG_DEBUG_ENABLED: bool = False
    RAG_DEBUG_REDACT: bool = True

    # ── AI Processing Traces (admin observability) ────────
    # Durable per-question traces for the admin Trace Dashboard.
    # Persistence failures never break chat responses.
    AI_TRACE_ENABLED: bool = True
    # When False, store metadata/scores/durations only (no full prompts/context).
    AI_TRACE_CAPTURE_PAYLOADS: bool = True
    # Optional emails/phones/SSN mask in stored traces. Off so admins can read
    # real RAG chunks (including numeric tables). Never strips quantity/unit text.
    AI_TRACE_REDACT_PII: bool = False
    AI_TRACE_CHUNK_PREVIEW_CHARS: int = 4000
    AI_TRACE_RETENTION_DAYS: int = 30
    AI_TRACE_AUDIT_ACCESS: bool = True

    # ── Embeddings ───────────────────────────────────────
    # Localhost default: Ollama nomic-embed-text (768-d).
    # Production (ENVIRONMENT=production): forced to Bedrock Titan V2 (1024-d).
    EMBEDDING_PROVIDER: str = "ollama"
    EMBEDDING_MODEL: str = "nomic-embed-text"
    EMBEDDING_DIMENSION: int = 768
    # Titan V2 hard-caps at 8192 tokens. Char budget must stay below that for
    # dense medical tables (~2–3 chars/token). Override per env if needed.
    EMBEDDING_MAX_INPUT_CHARS: int = 16000

    # ── ChromaDB ─────────────────────────────────────────
    # Separate persist dirs per embedding family so indexes are never mixed.
    CHROMA_PERSIST_DIR: str = "./data/chroma_db_ollama_nomic"
    # auto | true | false. Auto detects NFS/EFS from the persist-dir mount.
    # SQLite WAL is unsafe on network filesystems and surfaces as
    # "disk I/O error (code: 522)" during ingest.
    CHROMA_SQLITE_NETWORK_FS: str = "auto"

    # ── LLM ──────────────────────────────────────────────
    # Localhost default: Ollama qwen2.5. Per-request ChatRequest.llm_provider
    # can override to bedrock in non-production. Production forces Bedrock Nova.
    LLM_PROVIDER: str = "ollama"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "mistral:7b"
    LLM_MAX_NEW_TOKENS: int = 1024
    LLM_TEMPERATURE: float = 0.3
    SUMMARY_MAX_TOKENS: int = 512

    # Amazon Bedrock Nova 2 Lite (US inference profile).
    # Auth: AWS_BEARER_TOKEN_BEDROCK when set, else IAM / default AWS credentials.
    BEDROCK_MODEL_ID: str = "us.amazon.nova-2-lite-v1:0"
    BEDROCK_REGION: str = "us-east-1"
    # Model context windows (tokens). Override per env — never hardcode only one size.
    BEDROCK_CONTEXT_WINDOW_TOKENS: int = 128000
    OLLAMA_CONTEXT_WINDOW_TOKENS: int = 8192

    # ── Conversation context compaction ───────────────────
    # When prompt history approaches this fraction of the usable input budget,
    # older turns are summarized into ChatSession.context_summary.
    CONTEXT_COMPACTION_ENABLED: bool = True
    CONTEXT_COMPACTION_THRESHOLD: float = 0.80
    CONTEXT_RECENT_MESSAGES: int = 12
    # Structured JSON memory needs more headroom than free-text digests.
    CONTEXT_SUMMARY_MAX_TOKENS: int = 1024
    CONTEXT_RESERVED_OUTPUT_TOKENS: int = 1024
    # Reserves for system/runtime prompts and RAG document context in the same call.
    CONTEXT_SYSTEM_PROMPT_RESERVE_TOKENS: int = 2000
    CONTEXT_RAG_RESERVE_TOKENS: int = 8000
    # Optional cheaper model for compaction only (blank → same as answer model).
    CONTEXT_COMPACTION_MODEL_ID: str = ""

    # ── Field-level Encryption ────────────────────────
    # Dedicated key for encrypting sensitive user fields (tokens, secrets).
    # Must be overridden in production — validate_production() enforces this.
    # Generate a strong key: python -c "import secrets; print(secrets.token_urlsafe(32))"
    FIELD_ENCRYPTION_KEY: str = "change-me-in-production-field-encryption-key"
    # Previous key kept during rotation so existing ciphertext remains readable.
    FIELD_ENCRYPTION_KEY_PREVIOUS: str = ""
    FIELD_ENCRYPTION_KEY_VERSION: int = 1

    # ── Document Cleanup ─────────────────────────────
    DOC_CLEANUP_ENABLED: bool = True
    DOC_CLEANUP_INACTIVE_DAYS: int = 30

    # ── LangSmith Tracing (optional) ─────────────────────
    LANGSMITH_TRACING: bool = False
    LANGSMITH_API_KEY: str = ""
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"
    LANGSMITH_PROJECT: str = "pdf-assistant-rag"

    # ── Reranker (Amazon Bedrock) ─────────────────────────
    # Cohere Rerank 3.5 via bedrock-agent-runtime.rerank.
    # Default on so deploys without .env still use Bedrock Cohere Rerank.
    # Override with RERANKER_ENABLED=false if IAM lacks bedrock:Rerank.
    RERANKER_ENABLED: bool = True
    RERANKER_MODEL: str = "cohere.rerank-v3-5:0"
    # ── Vision / Image captioning ─────────────────────
    VISION_PROVIDER: str | None = None  # e.g. 'openai'
    VISION_MODEL: str | None = None
    OPENAI_API_KEY: str = ""

    # ── Workspace Invitation ─────────────────────────
    APP_URL: str = "http://localhost:3000"
    INVITE_TOKEN_EXPIRY_HOURS: int = 72
    EMAIL_FROM: str = "no-reply@example.com"
    SMTP_HOST: str = ""
    SMTP_PORT: int = 0
    SMTP_USER: str = ""
    SMTP_PASSWORD: str = ""

    # ── Database Tuning ─────────────────────────────────
    DATABASE_POOL_RECYCLE: int = 3600
    DATABASE_SLOW_QUERY_THRESHOLD: float = 1.0

    # ── Request Limits ───────────────────────────────────
    MAX_REQUEST_BODY_SIZE_MB: int = 50

    @property
    def cors_origins(self) -> list[str]:
        # Local dev defaults only. Production origins MUST come from ALLOWED_ORIGINS
        # — never hardcode abandoned deploy hosts (subdomain takeover risk).
        origins = [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
        if self.ALLOWED_ORIGINS:
            for o in self.ALLOWED_ORIGINS.split(","):
                o_strip = o.strip()
                if o_strip and o_strip not in origins:
                    origins.append(o_strip)
        return origins

    @property
    def trusted_hosts(self) -> list[str]:
        """Hostnames accepted by TrustedHostMiddleware (FASTAPI-DEPLOY baseline)."""
        configured = [
            h.strip() for h in (self.ALLOWED_HOSTS or "").split(",") if h.strip()
        ]
        if configured:
            return configured
        if self.ENVIRONMENT == "production":
            # Fail closed-ish: only the configured frontend host + localhost probes.
            hosts = {"localhost", "127.0.0.1"}
            try:
                from urllib.parse import urlparse

                front = urlparse(self.FRONTEND_URL or "").hostname
                if front:
                    hosts.add(front)
            except Exception:
                pass
            return sorted(hosts)
        return ["localhost", "127.0.0.1", "testserver"]

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def _normalize_database_url(cls, value: str) -> str:
        """Upgrade bare MySQL URLs to the bundled PyMySQL driver.

        ``mysql://`` and ``mariadb://`` are not usable by SQLAlchemy on their
        own; both are rewritten to ``mysql+pymysql://`` unless an explicit
        driver (e.g. ``mysql+mysqldb://``) was already supplied.
        """
        if not value:
            return value
        url = str(value).strip()
        if url.startswith("mysql://"):
            return "mysql+pymysql://" + url[len("mysql://"):]
        if url.startswith("mariadb://"):
            return "mysql+pymysql://" + url[len("mariadb://"):]
        return url

    @field_validator("LLM_PROVIDER", "EMBEDDING_PROVIDER", mode="before")
    @classmethod
    def _normalize_provider(cls, value: str) -> str:
        if value is None:
            return value
        normalized = str(value).strip().lower()
        if normalized in {"bedrock_nova", "nova", "nova2", "nova_2_lite"}:
            return "bedrock"
        return normalized

    @model_validator(mode="after")
    def force_ingest_pipeline_flags(self) -> "Settings":
        """Hardcode STE+Bedrock / layout / AI-trace ingest flags.

        Server Docker Compose and remote .env often still pin older values
        (e.g. PDF_STE_BEDROCK_SKIP_SIMPLE=true). Those env vars win over field
        defaults in pydantic-settings — so we overwrite after load.
        """
        for key, value in _FORCED_INGEST_PIPELINE_FLAGS.items():
            object.__setattr__(self, key, value)
        return self

    @model_validator(mode="after")
    def validate_vision_provider_keys(self) -> "Settings":
        provider = self.VISION_PROVIDER.lower() if self.VISION_PROVIDER else None
        if provider == "openai" and not self.OPENAI_API_KEY:
            raise ValueError(
                "ValidationError: OPENAI_API_KEY is required when VISION_PROVIDER is set to 'openai'."
            )
        return self

    @model_validator(mode="after")
    def resolve_s3_settings(self) -> "Settings":
        """Prefer AWS_S3_BUCKET when S3_BUCKET is empty; normalize optional base prefix."""
        bucket = (self.S3_BUCKET or self.AWS_S3_BUCKET or "").strip()
        if bucket:
            object.__setattr__(self, "S3_BUCKET", bucket)
            object.__setattr__(self, "AWS_S3_BUCKET", bucket)

        # Default layout: NoteBase/{user_id}/pdfs/... and .../sticky_notes/...
        prefix = (self.S3_BASE_PREFIX or "NoteBase").strip().strip("/")
        object.__setattr__(self, "S3_BASE_PREFIX", prefix or "NoteBase")
        return self

    @model_validator(mode="after")
    def apply_provider_defaults(self) -> "Settings":
        """Align providers with deployment environment and embedding family.

        - Localhost / development: Ollama LLM + nomic-embed-text
        - Production: Bedrock Nova LLM + Bedrock Titan embeddings
        Does not rewrite values the user explicitly set via environment variables,
        except that production never keeps Ollama as the active provider.
        """
        import os

        is_prod = (self.ENVIRONMENT or "").strip().lower() == "production"

        # Production is Bedrock-only for generation and embeddings.
        if is_prod:
            if self.LLM_PROVIDER == "ollama":
                object.__setattr__(self, "LLM_PROVIDER", "bedrock")
            if self.EMBEDDING_PROVIDER == "ollama":
                object.__setattr__(self, "EMBEDDING_PROVIDER", "bedrock")
            if "LLM_PROVIDER" not in os.environ and self.LLM_PROVIDER not in {
                "bedrock",
                "huggingface",
            }:
                object.__setattr__(self, "LLM_PROVIDER", "bedrock")
            if "EMBEDDING_PROVIDER" not in os.environ:
                object.__setattr__(self, "EMBEDDING_PROVIDER", "bedrock")

        if self.EMBEDDING_PROVIDER == "ollama":
            if "EMBEDDING_MODEL" not in os.environ and (
                not self.EMBEDDING_MODEL
                or self.EMBEDDING_MODEL.startswith("sentence-transformers/")
                or self.EMBEDDING_MODEL.startswith("amazon.")
            ):
                object.__setattr__(self, "EMBEDDING_MODEL", "nomic-embed-text")
            if "EMBEDDING_DIMENSION" not in os.environ and self.EMBEDDING_DIMENSION in {
                384,
                1024,
            }:
                object.__setattr__(self, "EMBEDDING_DIMENSION", 768)
            if (
                "CHROMA_PERSIST_DIR" not in os.environ
                and self.CHROMA_PERSIST_DIR
                in {
                    "./data/chroma_db",
                    "data/chroma_db",
                    "./data/chroma_db_bedrock_titan_v2",
                    "data/chroma_db_bedrock_titan_v2",
                }
            ):
                object.__setattr__(
                    self, "CHROMA_PERSIST_DIR", "./data/chroma_db_ollama_nomic"
                )

        if self.EMBEDDING_PROVIDER == "bedrock":
            if "EMBEDDING_MODEL" not in os.environ and (
                not self.EMBEDDING_MODEL
                or self.EMBEDDING_MODEL.startswith("sentence-transformers/")
                or self.EMBEDDING_MODEL == "nomic-embed-text"
            ):
                object.__setattr__(
                    self, "EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"
                )
            if "EMBEDDING_DIMENSION" not in os.environ and self.EMBEDDING_DIMENSION in {
                384,
                768,
            }:
                object.__setattr__(self, "EMBEDDING_DIMENSION", 1024)
            if (
                "CHROMA_PERSIST_DIR" not in os.environ
                and self.CHROMA_PERSIST_DIR
                in {
                    "./data/chroma_db",
                    "data/chroma_db",
                    "./data/chroma_db_ollama_nomic",
                    "data/chroma_db_ollama_nomic",
                }
            ):
                object.__setattr__(
                    self, "CHROMA_PERSIST_DIR", "./data/chroma_db_bedrock_titan_v2"
                )

        # LLM_MODEL is always the Ollama chat model (default mistral:7b).
        # Bedrock uses BEDROCK_MODEL_ID via llm_model_for_provider() so the
        # frontend can switch Ollama <-> Nova without poisoning Ollama's model id.
        if "LLM_MODEL" not in os.environ:
            model = (self.LLM_MODEL or "").strip()
            looks_like_bedrock = (
                model == (self.BEDROCK_MODEL_ID or "").strip()
                or model.startswith("us.")
                or model.startswith("amazon.")
                or "nova" in model.lower()
                or ("/" in model and not model.startswith("qwen"))
            )
            if not model or looks_like_bedrock:
                object.__setattr__(self, "LLM_MODEL", "mistral:7b")

        return self

    @property
    def is_production(self) -> bool:
        return (self.ENVIRONMENT or "").strip().lower() == "production"

    def available_llm_providers(self) -> list[str]:
        """Providers selectable in the UI / per-request overrides."""
        if self.is_production:
            return ["bedrock"]
        return ["ollama", "bedrock"]

    @property
    def default_llm_provider(self) -> str:
        available = self.available_llm_providers()
        if self.LLM_PROVIDER in available:
            return self.LLM_PROVIDER
        return available[0]

    @property
    def uses_ollama_llm(self) -> bool:
        return self.LLM_PROVIDER == "ollama"

    @property
    def uses_bedrock_llm(self) -> bool:
        return self.LLM_PROVIDER == "bedrock"

    @property
    def uses_direct_rag_llm(self) -> bool:
        """Retrieve-then-generate path (Ollama or Bedrock)."""
        return self.LLM_PROVIDER in {"ollama", "bedrock"}

    @property
    def uses_ollama_embeddings(self) -> bool:
        return self.EMBEDDING_PROVIDER == "ollama"

    @property
    def uses_bedrock_embeddings(self) -> bool:
        return self.EMBEDDING_PROVIDER == "bedrock"

    def validate_production(self) -> None:
        """Validate that critical secrets are overridden in production.

        Called during application startup (see ``main.py`` lifespan). In
        non-production environments it only logs warnings; in production it
        raises ``ValueError`` to prevent the app from starting with insecure
        defaults.
        """
        import logging
        _logger = logging.getLogger(__name__)

        _INSECURE_DEFAULTS = {
            "SECRET_KEY": "change-me-in-production-please",
            "FIELD_ENCRYPTION_KEY": "change-me-in-production-field-encryption-key",
        }

        issues: list[str] = []
        for field, default_value in _INSECURE_DEFAULTS.items():
            current = getattr(self, field, None)
            if current == default_value:
                issues.append(
                    f"{field} is set to the insecure default. "
                    f"Override it via environment variable or .env file."
                )

        # Minimum key length check
        if len(self.SECRET_KEY) < 32:
            issues.append(
                "SECRET_KEY is too short — use at least 32 characters. "
                "Generate one with: python -c \"import secrets; print(secrets.token_urlsafe(32))\""
            )
        if len(self.FIELD_ENCRYPTION_KEY or "") < 32:
            issues.append(
                "FIELD_ENCRYPTION_KEY is too short — use at least 32 characters."
            )

        if self.DEV_AUTH_BYPASS:
            issues.append("DEV_AUTH_BYPASS must be false in production.")

        origins = [o.strip() for o in (self.ALLOWED_ORIGINS or "").split(",") if o.strip()]
        if not origins:
            issues.append(
                "ALLOWED_ORIGINS must list at least one explicit frontend origin in production."
            )
        if any(o == "*" for o in origins):
            issues.append(
                "ALLOWED_ORIGINS must not use '*' when credentials are enabled."
            )

        hosts = [h.strip() for h in (self.ALLOWED_HOSTS or "").split(",") if h.strip()]
        if not hosts:
            issues.append(
                "ALLOWED_HOSTS must be set explicitly in production "
                "(comma-separated API hostnames)."
            )
        if any(h == "*" for h in hosts):
            issues.append("ALLOWED_HOSTS must not contain '*'.")

        if (self.COOKIE_SAMESITE or "").lower() == "none" and not self.COOKIE_SECURE:
            # cookies.py forces Secure when SameSite=None; still flag misconfig.
            if self.ENVIRONMENT == "production":
                issues.append(
                    "COOKIE_SAMESITE=none requires COOKIE_SECURE=true in production."
                )

        if self.ENVIRONMENT == "production" and issues:
            raise ValueError(
                "Production configuration errors:\n  • " + "\n  • ".join(issues)
            )
        elif issues and self.ENVIRONMENT == "production":
            # unreachable; kept for clarity
            pass
        elif issues:
            # In non-production, only warn about insecure defaults / short keys —
            # do not require ALLOWED_HOSTS / ORIGINS for local DX.
            soft = [
                i
                for i in issues
                if "ALLOWED_ORIGINS" not in i
                and "ALLOWED_HOSTS" not in i
                and "DEV_AUTH_BYPASS" not in i
            ]
            for issue in soft:
                _logger.warning("Non-production config warning: %s", issue)

    # .env is optional — missing file is ignored; OS env vars still work.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance — loaded once on startup."""
    return Settings()
