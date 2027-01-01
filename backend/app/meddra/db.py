"""SQLite terminology store. Official MedDRA rows stay separate from coding decisions."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from app.meddra.config import get_settings

_LOCK = threading.RLock()
_CONN: sqlite3.Connection | None = None

SCHEMA = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS releases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version TEXT NOT NULL,
    language TEXT NOT NULL,
    source_path TEXT NOT NULL,
    imported_at TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    record_counts TEXT NOT NULL,
    report_path TEXT,
    UNIQUE(version, language)
);

CREATE TABLE IF NOT EXISTS soc (
    release_id INTEGER NOT NULL,
    soc_code TEXT NOT NULL,
    soc_name TEXT NOT NULL,
    soc_abbrev TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (release_id, soc_code)
);
CREATE TABLE IF NOT EXISTS hlgt (
    release_id INTEGER NOT NULL,
    hlgt_code TEXT NOT NULL,
    hlgt_name TEXT NOT NULL,
    PRIMARY KEY (release_id, hlgt_code)
);
CREATE TABLE IF NOT EXISTS hlt (
    release_id INTEGER NOT NULL,
    hlt_code TEXT NOT NULL,
    hlt_name TEXT NOT NULL,
    PRIMARY KEY (release_id, hlt_code)
);
CREATE TABLE IF NOT EXISTS pt (
    release_id INTEGER NOT NULL,
    pt_code TEXT NOT NULL,
    pt_name TEXT NOT NULL,
    primary_soc_code TEXT NOT NULL,
    PRIMARY KEY (release_id, pt_code)
);
CREATE TABLE IF NOT EXISTS llt (
    release_id INTEGER NOT NULL,
    llt_code TEXT NOT NULL,
    llt_name TEXT NOT NULL,
    pt_code TEXT NOT NULL,
    llt_currency TEXT NOT NULL,
    PRIMARY KEY (release_id, llt_code)
);
CREATE TABLE IF NOT EXISTS soc_hlgt (
    release_id INTEGER NOT NULL,
    soc_code TEXT NOT NULL,
    hlgt_code TEXT NOT NULL,
    PRIMARY KEY (release_id, soc_code, hlgt_code)
);
CREATE TABLE IF NOT EXISTS hlgt_hlt (
    release_id INTEGER NOT NULL,
    hlgt_code TEXT NOT NULL,
    hlt_code TEXT NOT NULL,
    PRIMARY KEY (release_id, hlgt_code, hlt_code)
);
CREATE TABLE IF NOT EXISTS hlt_pt (
    release_id INTEGER NOT NULL,
    hlt_code TEXT NOT NULL,
    pt_code TEXT NOT NULL,
    PRIMARY KEY (release_id, hlt_code, pt_code)
);
CREATE TABLE IF NOT EXISTS mdhier (
    release_id INTEGER NOT NULL,
    pt_code TEXT NOT NULL,
    hlt_code TEXT NOT NULL,
    hlgt_code TEXT NOT NULL,
    soc_code TEXT NOT NULL,
    pt_name TEXT NOT NULL,
    hlt_name TEXT NOT NULL,
    hlgt_name TEXT NOT NULL,
    soc_name TEXT NOT NULL,
    soc_abbrev TEXT NOT NULL,
    primary_soc_code TEXT NOT NULL,
    primary_soc_fg TEXT NOT NULL,
    PRIMARY KEY (release_id, pt_code, hlt_code, hlgt_code, soc_code)
);
CREATE TABLE IF NOT EXISTS intl_ord (
    release_id INTEGER NOT NULL,
    intl_ord INTEGER NOT NULL,
    soc_code TEXT NOT NULL,
    PRIMARY KEY (release_id, soc_code)
);
CREATE TABLE IF NOT EXISTS term_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    release_id INTEGER NOT NULL,
    term_code TEXT NOT NULL,
    term_name TEXT NOT NULL,
    term_version TEXT NOT NULL,
    term_type TEXT NOT NULL,
    action_flag TEXT,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS smq_list (
    release_id INTEGER NOT NULL,
    smq_code TEXT NOT NULL,
    smq_name TEXT NOT NULL,
    smq_level TEXT,
    smq_description TEXT,
    smq_source TEXT,
    smq_note TEXT,
    meddra_version TEXT,
    status TEXT,
    algorithm TEXT,
    PRIMARY KEY (release_id, smq_code)
);
CREATE TABLE IF NOT EXISTS smq_content (
    release_id INTEGER NOT NULL,
    smq_code TEXT NOT NULL,
    term_code TEXT NOT NULL,
    term_level TEXT,
    scope TEXT,
    category TEXT,
    weight TEXT,
    status TEXT,
    added_version TEXT,
    last_modified TEXT,
    PRIMARY KEY (release_id, smq_code, term_code)
);
CREATE TABLE IF NOT EXISTS term_index (
    release_id INTEGER NOT NULL,
    term_code TEXT NOT NULL,
    term_name TEXT NOT NULL,
    name_lower TEXT NOT NULL,
    term_level TEXT NOT NULL,
    current_flag TEXT NOT NULL DEFAULT 'Y',
    pt_code TEXT,
    PRIMARY KEY (release_id, term_level, term_code)
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    release_id INTEGER NOT NULL,
    term_code TEXT NOT NULL,
    term_level TEXT NOT NULL,
    source_file TEXT NOT NULL,
    embedding_text TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id TEXT PRIMARY KEY,
    release_id INTEGER NOT NULL,
    provider TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'coder',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS coding_sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT,
    release_id INTEGER NOT NULL,
    narrative TEXT NOT NULL,
    intent TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS coding_candidates (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    concept_text TEXT NOT NULL,
    term_code TEXT NOT NULL,
    term_name TEXT NOT NULL,
    term_level TEXT NOT NULL,
    match_method TEXT NOT NULL,
    score REAL NOT NULL,
    rank INTEGER NOT NULL,
    hierarchy_json TEXT NOT NULL,
    rationale TEXT NOT NULL,
    warnings_json TEXT NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'suggested'
);
CREATE TABLE IF NOT EXISTS coding_decisions (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    candidate_id TEXT,
    action TEXT NOT NULL,
    selected_code TEXT,
    selected_name TEXT,
    correction_code TEXT,
    notes TEXT,
    reviewer TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS review_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    decision_id TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT,
    actor TEXT,
    action TEXT NOT NULL,
    detail TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS mapping_jobs (
    id TEXT PRIMARY KEY,
    user_id TEXT,
    request_id TEXT NOT NULL,
    source TEXT NOT NULL,
    status TEXT NOT NULL,
    input_json TEXT NOT NULL,
    stages_json TEXT NOT NULL,
    result_json TEXT,
    error_json TEXT,
    debug_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mapping_jobs_user ON mapping_jobs(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_smq_content_term ON smq_content(release_id, term_code);
CREATE INDEX IF NOT EXISTS idx_mdhier_soc_hlgt ON mdhier(release_id, soc_code, hlgt_code, hlt_code);
CREATE INDEX IF NOT EXISTS idx_mdhier_hlt ON mdhier(release_id, hlt_code, pt_code);
CREATE INDEX IF NOT EXISTS idx_coding_candidates_session ON coding_candidates(session_id);

CREATE INDEX IF NOT EXISTS idx_term_code ON term_index(release_id, term_code);
CREATE INDEX IF NOT EXISTS idx_term_name ON term_index(release_id, name_lower);
CREATE INDEX IF NOT EXISTS idx_term_level ON term_index(release_id, term_level);
CREATE INDEX IF NOT EXISTS idx_llt_pt ON llt(release_id, pt_code);
CREATE INDEX IF NOT EXISTS idx_pt_soc ON pt(release_id, primary_soc_code);
CREATE INDEX IF NOT EXISTS idx_mdhier_pt ON mdhier(release_id, pt_code);
CREATE INDEX IF NOT EXISTS idx_mdhier_soc ON mdhier(release_id, soc_code);
CREATE INDEX IF NOT EXISTS idx_chunks_term ON chunks(release_id, term_level, term_code);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON coding_sessions(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_history_code ON term_history(release_id, term_code);

CREATE VIRTUAL TABLE IF NOT EXISTS term_fts USING fts5(
    term_name,
    term_code,
    term_level,
    release_id UNINDEXED,
    tokenize = 'porter'
);

CREATE TABLE IF NOT EXISTS knowledge_documents (
    id TEXT PRIMARY KEY,
    document_key TEXT NOT NULL,
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    category TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    company TEXT NOT NULL,
    drug TEXT NOT NULL,
    scope TEXT NOT NULL,
    version_label TEXT NOT NULL,
    version_number INTEGER NOT NULL,
    status TEXT NOT NULL,
    indexed_status TEXT NOT NULL DEFAULT 'not_indexed',
    active INTEGER NOT NULL DEFAULT 1,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    chunk_card_count INTEGER NOT NULL DEFAULT 0,
    link_count INTEGER NOT NULL DEFAULT 0,
    page_count INTEGER NOT NULL DEFAULT 0,
    batch_request_id TEXT,
    error_text TEXT,
    change_summary TEXT,
    uploaded_by TEXT,
    corpus_kind TEXT NOT NULL DEFAULT 'document',
    content_type TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_knowledge_key ON knowledge_documents(document_key, version_number);

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    page INTEGER,
    page_end INTEGER,
    section_title TEXT,
    part_type TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_doc ON knowledge_chunks(document_id, chunk_index);

CREATE TABLE IF NOT EXISTS knowledge_parts (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    part_number INTEGER NOT NULL,
    title TEXT NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    part_type TEXT NOT NULL DEFAULT 'text',
    in_short TEXT,
    text TEXT NOT NULL,
    refers_to_json TEXT NOT NULL DEFAULT '[]',
    referred_from_json TEXT NOT NULL DEFAULT '[]',
    tables_json TEXT NOT NULL DEFAULT '[]',
    meddra_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_knowledge_parts_doc ON knowledge_parts(document_id, part_number);

CREATE TABLE IF NOT EXISTS knowledge_tables (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    part_number INTEGER,
    table_index INTEGER NOT NULL,
    title TEXT,
    page INTEGER,
    headers_json TEXT NOT NULL DEFAULT '[]',
    rows_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS knowledge_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT,
    actor TEXT,
    action TEXT NOT NULL,
    detail TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_by TEXT
);

CREATE TABLE IF NOT EXISTS document_access_grants (
    id TEXT PRIMARY KEY,
    scope_type TEXT NOT NULL,
    scope_value TEXT NOT NULL DEFAULT '',
    roles_json TEXT NOT NULL,
    operations_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    created_by TEXT
);

CREATE TABLE IF NOT EXISTS medical_cases (
    id TEXT PRIMARY KEY,
    user_id TEXT,
    title TEXT NOT NULL,
    narrative TEXT NOT NULL,
    fields_json TEXT NOT NULL DEFAULT '{}',
    result_json TEXT,
    status TEXT NOT NULL,
    trace_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cases_user ON medical_cases(user_id, created_at);

CREATE TABLE IF NOT EXISTS coding_traces (
    id TEXT PRIMARY KEY,
    trace_type TEXT NOT NULL,
    user_id TEXT,
    case_id TEXT,
    job_id TEXT,
    summary_json TEXT NOT NULL,
    steps_json TEXT NOT NULL,
    debug_json TEXT,
    created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
    text,
    document_id UNINDEXED,
    chunk_id UNINDEXED,
    tokenize = 'porter'
);
"""

_KNOWLEDGE_COLUMNS = {
    "knowledge_documents": {
        "indexed_status": "TEXT NOT NULL DEFAULT 'not_indexed'",
        "chunk_card_count": "INTEGER NOT NULL DEFAULT 0",
        "link_count": "INTEGER NOT NULL DEFAULT 0",
        "batch_request_id": "TEXT",
        "corpus_kind": "TEXT NOT NULL DEFAULT 'document'",
        "content_type": "TEXT",
    },
    "knowledge_chunks": {
        "page_end": "INTEGER",
    },
    "document_access_grants": {
        "operations_json": "TEXT NOT NULL DEFAULT '[]'",
    },
    "medical_cases": {
        "result_json": "TEXT",
        "trace_id": "TEXT",
    },
}


def _connect() -> sqlite3.Connection:
    settings = get_settings()
    path = settings.sqlite_path
    if path is None:
        raise RuntimeError("This build uses a SQLite terminology database.")
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def _migrate_columns(conn: sqlite3.Connection) -> None:
    for table, columns in _KNOWLEDGE_COLUMNS.items():
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if not existing:
            continue
        for name, ddl in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")


def get_conn() -> sqlite3.Connection:
    global _CONN
    with _LOCK:
        if _CONN is None:
            _CONN = _connect()
            _CONN.executescript(SCHEMA)
            _migrate_columns(_CONN)
            _CONN.commit()
        return _CONN


def reset_conn() -> None:
    global _CONN
    with _LOCK:
        if _CONN is not None:
            _CONN.close()
            _CONN = None


def execute(sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
    with _LOCK:
        cur = get_conn().execute(sql, tuple(params))
        get_conn().commit()
        return cur


def executemany(sql: str, rows: Iterable[Iterable[Any]]) -> None:
    with _LOCK:
        get_conn().executemany(sql, list(rows))
        get_conn().commit()


def query(sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
    with _LOCK:
        return list(get_conn().execute(sql, tuple(params)).fetchall())


def query_one(sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
    with _LOCK:
        return get_conn().execute(sql, tuple(params)).fetchone()


def init_db() -> Path:
    settings = get_settings()
    Path(settings.DATA_DIR).mkdir(parents=True, exist_ok=True)
    get_conn()
    path = settings.sqlite_path
    assert path is not None
    return path
