"""Idempotent MedDRA ingestion with validation, reports, and release isolation."""

from __future__ import annotations

import json
import logging
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.meddra import db
from app.meddra.chunking import generate_chunks
from app.meddra.config import get_settings
from app.meddra.meddra_parser import (
    MedDRAParseError,
    read_records,
    resolve_source,
    validate_source_files,
)

logger = logging.getLogger(__name__)

RELEASE_TABLES = [
    "embeddings",
    "chunks",
    "term_index",
    "smq_content",
    "smq_list",
    "term_history",
    "intl_ord",
    "mdhier",
    "hlt_pt",
    "hlgt_hlt",
    "soc_hlgt",
    "llt",
    "pt",
    "hlt",
    "hlgt",
    "soc",
]


class IngestError(RuntimeError):
    pass


def _clear_release(release_id: int) -> None:
    conn = db.get_conn()
    for table in RELEASE_TABLES:
        if table == "embeddings":
            conn.execute(
                "DELETE FROM embeddings WHERE release_id = ?",
                (release_id,),
            )
        else:
            conn.execute(f"DELETE FROM {table} WHERE release_id = ?", (release_id,))
    conn.execute("DELETE FROM term_fts WHERE release_id = ?", (str(release_id),))
    conn.commit()


def _upsert_release(version: str, language: str, source_path: str) -> int:
    existing = db.query_one(
        "SELECT id FROM releases WHERE version = ? AND language = ?",
        (version, language),
    )
    now = datetime.now(timezone.utc).isoformat()
    if existing:
        db.execute(
            """
            UPDATE releases
            SET source_path = ?, imported_at = ?, status = 'ingesting', is_active = 0
            WHERE id = ?
            """,
            (source_path, now, existing["id"]),
        )
        _clear_release(existing["id"])
        return int(existing["id"])
    cur = db.execute(
        """
        INSERT INTO releases(version, language, source_path, imported_at, is_active, status, record_counts)
        VALUES (?, ?, ?, ?, 0, 'ingesting', '{}')
        """,
        (version, language, source_path, now),
    )
    return int(cur.lastrowid)


def _insert_many(sql: str, rows: list[tuple[Any, ...]]) -> None:
    if rows:
        db.executemany(sql, rows)


def _load_files(directory: Path, release_id: int) -> dict[str, int]:
    counts: dict[str, int] = {}

    soc_rows = [
        (release_id, rec[0], rec[1], rec[2] if len(rec) > 2 else "")
        for rec in read_records(directory / "soc.asc")
    ]
    _insert_many("INSERT INTO soc(release_id, soc_code, soc_name, soc_abbrev) VALUES (?, ?, ?, ?)", soc_rows)
    counts["soc"] = len(soc_rows)

    hlgt_rows = [(release_id, rec[0], rec[1]) for rec in read_records(directory / "hlgt.asc")]
    _insert_many("INSERT INTO hlgt(release_id, hlgt_code, hlgt_name) VALUES (?, ?, ?)", hlgt_rows)
    counts["hlgt"] = len(hlgt_rows)

    hlt_rows = [(release_id, rec[0], rec[1]) for rec in read_records(directory / "hlt.asc")]
    _insert_many("INSERT INTO hlt(release_id, hlt_code, hlt_name) VALUES (?, ?, ?)", hlt_rows)
    counts["hlt"] = len(hlt_rows)

    pt_rows = [(release_id, rec[0], rec[1], rec[3]) for rec in read_records(directory / "pt.asc")]
    _insert_many(
        "INSERT INTO pt(release_id, pt_code, pt_name, primary_soc_code) VALUES (?, ?, ?, ?)",
        pt_rows,
    )
    counts["pt"] = len(pt_rows)

    llt_rows = [
        (release_id, rec[0], rec[1], rec[2], rec[9] if rec[9] in {"Y", "N"} else "Y")
        for rec in read_records(directory / "llt.asc")
    ]
    _insert_many(
        "INSERT INTO llt(release_id, llt_code, llt_name, pt_code, llt_currency) VALUES (?, ?, ?, ?, ?)",
        llt_rows,
    )
    counts["llt"] = len(llt_rows)

    rel_specs = [
        ("soc_hlgt.asc", "INSERT INTO soc_hlgt(release_id, soc_code, hlgt_code) VALUES (?, ?, ?)", "soc_hlgt"),
        ("hlgt_hlt.asc", "INSERT INTO hlgt_hlt(release_id, hlgt_code, hlt_code) VALUES (?, ?, ?)", "hlgt_hlt"),
        ("hlt_pt.asc", "INSERT INTO hlt_pt(release_id, hlt_code, pt_code) VALUES (?, ?, ?)", "hlt_pt"),
    ]
    for filename, sql, key in rel_specs:
        rows = [(release_id, rec[0], rec[1]) for rec in read_records(directory / filename)]
        _insert_many(sql, rows)
        counts[key] = len(rows)

    mdhier_rows = []
    for rec in read_records(directory / "mdhier.asc"):
        mdhier_rows.append(
            (
                release_id,
                rec[0],
                rec[1],
                rec[2],
                rec[3],
                rec[4],
                rec[5],
                rec[6],
                rec[7],
                rec[8],
                rec[10],
                rec[11],
            )
        )
    _insert_many(
        """
        INSERT INTO mdhier(
            release_id, pt_code, hlt_code, hlgt_code, soc_code,
            pt_name, hlt_name, hlgt_name, soc_name, soc_abbrev,
            primary_soc_code, primary_soc_fg
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        mdhier_rows,
    )
    counts["mdhier"] = len(mdhier_rows)

    intl_rows = [(release_id, int(rec[0]), rec[1]) for rec in read_records(directory / "intl_ord.asc")]
    _insert_many("INSERT INTO intl_ord(release_id, intl_ord, soc_code) VALUES (?, ?, ?)", intl_rows)
    counts["intl_ord"] = len(intl_rows)

    history_rows = [
        (release_id, rec[0], rec[1], rec[2], rec[3], rec[4] if len(rec) > 4 else "", rec[5])
        for rec in read_records(directory / "meddra_history_english.asc")
    ]
    _insert_many(
        """
        INSERT INTO term_history(
            release_id, term_code, term_name, term_version, term_type, action_flag, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        history_rows,
    )
    counts["history"] = len(history_rows)

    smq_rows = []
    for rec in read_records(directory / "smq_list.asc"):
        smq_rows.append(
            (
                release_id,
                rec[0],
                rec[1],
                rec[2] if len(rec) > 2 else "",
                rec[3] if len(rec) > 3 else "",
                rec[4] if len(rec) > 4 else "",
                rec[5] if len(rec) > 5 else "",
                rec[6] if len(rec) > 6 else "",
                rec[7] if len(rec) > 7 else "",
                rec[8] if len(rec) > 8 else "",
            )
        )
    _insert_many(
        """
        INSERT INTO smq_list(
            release_id, smq_code, smq_name, smq_level, smq_description, smq_source,
            smq_note, meddra_version, status, algorithm
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        smq_rows,
    )
    counts["smq_list"] = len(smq_rows)

    smq_content_rows = [
        (
            release_id,
            rec[0],
            rec[1],
            rec[2] if len(rec) > 2 else "",
            rec[3] if len(rec) > 3 else "",
            rec[4] if len(rec) > 4 else "",
            rec[5] if len(rec) > 5 else "",
            rec[6] if len(rec) > 6 else "",
            rec[7] if len(rec) > 7 else "",
            rec[8] if len(rec) > 8 else "",
        )
        for rec in read_records(directory / "smq_content.asc")
    ]
    _insert_many(
        """
        INSERT INTO smq_content(
            release_id, smq_code, term_code, term_level, scope, category, weight,
            status, added_version, last_modified
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        smq_content_rows,
    )
    counts["smq_content"] = len(smq_content_rows)
    return counts


def _build_term_index(release_id: int) -> int:
    db.execute("DELETE FROM term_index WHERE release_id = ?", (release_id,))
    db.execute("DELETE FROM term_fts WHERE release_id = ?", (str(release_id),))
    statements = [
        (
            "SOC",
            "SELECT soc_code AS code, soc_name AS name, 'Y' AS current_flag, NULL AS pt_code FROM soc WHERE release_id = ?",
        ),
        (
            "HLGT",
            "SELECT hlgt_code AS code, hlgt_name AS name, 'Y' AS current_flag, NULL AS pt_code FROM hlgt WHERE release_id = ?",
        ),
        (
            "HLT",
            "SELECT hlt_code AS code, hlt_name AS name, 'Y' AS current_flag, NULL AS pt_code FROM hlt WHERE release_id = ?",
        ),
        (
            "PT",
            "SELECT pt_code AS code, pt_name AS name, 'Y' AS current_flag, pt_code AS pt_code FROM pt WHERE release_id = ?",
        ),
        (
            "LLT",
            "SELECT llt_code AS code, llt_name AS name, llt_currency AS current_flag, pt_code FROM llt WHERE release_id = ?",
        ),
    ]
    rows: list[tuple[Any, ...]] = []
    fts_rows: list[tuple[Any, ...]] = []
    for level, sql in statements:
        for item in db.query(sql, (release_id,)):
            rows.append(
                (
                    release_id,
                    item["code"],
                    item["name"],
                    item["name"].lower(),
                    level,
                    item["current_flag"],
                    item["pt_code"],
                )
            )
            fts_rows.append((item["name"], item["code"], level, str(release_id)))
    db.executemany(
        """
        INSERT INTO term_index(
            release_id, term_code, term_name, name_lower, term_level, current_flag, pt_code
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    db.executemany(
        "INSERT INTO term_fts(term_name, term_code, term_level, release_id) VALUES (?, ?, ?, ?)",
        fts_rows,
    )
    return len(rows)


def validate_release(release_id: int, counts: dict[str, int]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    def scalar(sql: str) -> int:
        row = db.query_one(sql, (release_id,))
        return int(row[0]) if row else 0

    expected = {
        "soc": counts.get("soc", 0),
        "hlgt": counts.get("hlgt", 0),
        "hlt": counts.get("hlt", 0),
        "pt": counts.get("pt", 0),
        "llt": counts.get("llt", 0),
        "mdhier": counts.get("mdhier", 0),
    }
    actual = {
        "soc": scalar("SELECT COUNT(*) FROM soc WHERE release_id = ?"),
        "hlgt": scalar("SELECT COUNT(*) FROM hlgt WHERE release_id = ?"),
        "hlt": scalar("SELECT COUNT(*) FROM hlt WHERE release_id = ?"),
        "pt": scalar("SELECT COUNT(*) FROM pt WHERE release_id = ?"),
        "llt": scalar("SELECT COUNT(*) FROM llt WHERE release_id = ?"),
        "mdhier": scalar("SELECT COUNT(*) FROM mdhier WHERE release_id = ?"),
    }
    for key, value in expected.items():
        if actual[key] != value:
            errors.append(f"{key} count mismatch: parsed {value}, stored {actual[key]}")

    orphan_llt = scalar(
        """
        SELECT COUNT(*) FROM llt l
        LEFT JOIN pt p ON p.release_id = l.release_id AND p.pt_code = l.pt_code
        WHERE l.release_id = ? AND p.pt_code IS NULL
        """
    )
    if orphan_llt:
        errors.append(f"{orphan_llt} LLTs reference a missing PT")

    bad_primary = scalar(
        """
        SELECT COUNT(*) FROM pt p
        LEFT JOIN soc s ON s.release_id = p.release_id AND s.soc_code = p.primary_soc_code
        WHERE p.release_id = ? AND s.soc_code IS NULL
        """
    )
    if bad_primary:
        errors.append(f"{bad_primary} PTs have an unknown primary SOC")

    missing_primary_path = scalar(
        """
        SELECT COUNT(*) FROM pt p
        WHERE p.release_id = ?
          AND NOT EXISTS (
            SELECT 1 FROM mdhier m
            WHERE m.release_id = p.release_id AND m.pt_code = p.pt_code AND m.primary_soc_fg = 'Y'
          )
        """
    )
    if missing_primary_path:
        errors.append(f"{missing_primary_path} PTs lack a primary mdhier path")

    multi_primary = scalar(
        """
        SELECT COUNT(*) FROM (
            SELECT pt_code FROM mdhier
            WHERE release_id = ? AND primary_soc_fg = 'Y'
            GROUP BY pt_code HAVING COUNT(*) > 1
        )
        """
    )
    if multi_primary:
        errors.append(f"{multi_primary} PTs have more than one primary SOC path")

    bad_soc_hlgt = scalar(
        """
        SELECT COUNT(*) FROM soc_hlgt r
        LEFT JOIN soc s ON s.release_id = r.release_id AND s.soc_code = r.soc_code
        LEFT JOIN hlgt h ON h.release_id = r.release_id AND h.hlgt_code = r.hlgt_code
        WHERE r.release_id = ? AND (s.soc_code IS NULL OR h.hlgt_code IS NULL)
        """
    )
    if bad_soc_hlgt:
        errors.append(f"{bad_soc_hlgt} SOC-HLGT links are broken")

    bad_paths = scalar(
        """
        SELECT COUNT(*) FROM mdhier m
        WHERE m.release_id = ?
          AND (
            NOT EXISTS (SELECT 1 FROM hlt_pt r WHERE r.release_id = m.release_id AND r.hlt_code = m.hlt_code AND r.pt_code = m.pt_code)
            OR NOT EXISTS (SELECT 1 FROM hlgt_hlt r WHERE r.release_id = m.release_id AND r.hlgt_code = m.hlgt_code AND r.hlt_code = m.hlt_code)
            OR NOT EXISTS (SELECT 1 FROM soc_hlgt r WHERE r.release_id = m.release_id AND r.soc_code = m.soc_code AND r.hlgt_code = m.hlgt_code)
          )
        """
    )
    if bad_paths:
        errors.append(f"{bad_paths} mdhier paths are missing relationship rows")

    primary_mismatch = scalar(
        """
        SELECT COUNT(*) FROM mdhier m
        JOIN pt p ON p.release_id = m.release_id AND p.pt_code = m.pt_code
        WHERE m.release_id = ? AND m.primary_soc_fg = 'Y' AND m.soc_code != p.primary_soc_code
        """
    )
    if primary_mismatch:
        errors.append(f"{primary_mismatch} primary mdhier rows disagree with pt.primary_soc_code")

    multi_axial = scalar(
        """
        SELECT COUNT(*) FROM (
            SELECT pt_code FROM mdhier WHERE release_id = ? GROUP BY pt_code HAVING COUNT(DISTINCT soc_code) > 1
        )
        """
    )
    if multi_axial:
        warnings.append(f"{multi_axial} PTs are multi-axial (more than one SOC)")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "counts": actual,
        "multi_axial_pts": multi_axial,
    }


def ingest_meddra(source: str | Path | None = None, activate: bool = True) -> dict[str, Any]:
    settings = get_settings()
    db.init_db()
    source_path = Path(source or settings.MEDDRA_SOURCE_PATH)
    work_dir = Path(settings.DATA_DIR) / "ingest_work"
    directory = resolve_source(source_path, work_dir)
    validate_source_files(directory)

    release_rec = read_records(directory / "meddra_release.asc")
    if not release_rec:
        raise IngestError("meddra_release.asc is empty")
    version = release_rec[0][0].strip()
    language = release_rec[0][1].strip() or "English"
    release_id = _upsert_release(version, language, str(directory))

    try:
        counts = _load_files(directory, release_id)
        counts["term_index"] = _build_term_index(release_id)
        validation = validate_release(release_id, counts)
        if not validation["ok"]:
            db.execute(
                "UPDATE releases SET status = 'failed', record_counts = ? WHERE id = ?",
                (json.dumps(counts), release_id),
            )
            raise IngestError("; ".join(validation["errors"]))
        counts["chunks"] = generate_chunks(release_id, version)
        report = {
            "release_id": release_id,
            "version": version,
            "language": language,
            "source": str(directory),
            "imported_at": datetime.now(timezone.utc).isoformat(),
            "counts": counts,
            "validation": validation,
        }
        report_dir = Path(settings.DATA_DIR) / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"ingest_{version}_{language}.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if activate:
            db.execute("UPDATE releases SET is_active = 0")
            db.execute(
                """
                UPDATE releases
                SET status = 'ready', is_active = 1, record_counts = ?, report_path = ?
                WHERE id = ?
                """,
                (json.dumps(counts), str(report_path), release_id),
            )
        else:
            db.execute(
                "UPDATE releases SET status = 'ready', record_counts = ?, report_path = ? WHERE id = ?",
                (json.dumps(counts), str(report_path), release_id),
            )
        report["report_path"] = str(report_path)
        logger.info("Ingested MedDRA %s %s from %s", version, language, directory)
        return report
    except (MedDRAParseError, IngestError):
        db.execute("UPDATE releases SET status = 'failed' WHERE id = ?", (release_id,))
        raise
    except Exception as exc:
        db.execute("UPDATE releases SET status = 'failed' WHERE id = ?", (release_id,))
        raise IngestError(str(exc)) from exc


def repair_smq_metadata() -> None:
    """Repair SMQ metadata saved by the earlier parser with shifted field offsets."""
    rows = db.query(
        """SELECT DISTINCT release_id FROM smq_list
           WHERE meddra_version IN ('A','I')"""
    )
    for row in rows:
        release_id = row["release_id"]
        release = db.query_one("SELECT source_path FROM releases WHERE id=?", (release_id,))
        records = {}
        if release and release["source_path"]:
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    directory = resolve_source(Path(release["source_path"]), Path(tmp))
                    records = {
                        rec[0]: (rec[6], rec[7], rec[8])
                        for rec in read_records(directory / "smq_list.asc")
                    }
            except (OSError, MedDRAParseError, zipfile.BadZipFile):
                records = {}
        shifted = db.query(
            """SELECT smq_code, meddra_version, status, algorithm FROM smq_list
               WHERE release_id=? AND meddra_version IN ('A','I')""",
            (release_id,),
        )
        updates = []
        for item in shifted:
            values = records.get(item["smq_code"])
            if values is None:
                # The original version was not retained; preserve the remaining fields.
                values = ("", item["meddra_version"], item["status"])
            updates.append((*values, release_id, item["smq_code"]))
        db.executemany(
            """UPDATE smq_list SET meddra_version=?, status=?, algorithm=?
               WHERE release_id=? AND smq_code=?""",
            updates,
        )
