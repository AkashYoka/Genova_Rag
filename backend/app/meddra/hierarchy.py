"""Authoritative MedDRA hierarchy traversal. Vector search never validates links."""

from __future__ import annotations

from typing import Any

from app.meddra import db

LEVELS = ("SOC", "HLGT", "HLT", "PT", "LLT")
CHILD_LEVEL = {"SOC": "HLGT", "HLGT": "HLT", "HLT": "PT", "PT": "LLT"}


def active_release(version: str | None = None) -> dict[str, Any]:
    if version:
        row = db.query_one(
            "SELECT * FROM releases WHERE version = ? AND status = 'ready' ORDER BY id DESC",
            (version,),
        )
    else:
        row = db.query_one(
            "SELECT * FROM releases WHERE is_active = 1 AND status = 'ready' ORDER BY id DESC"
        )
    if not row:
        raise LookupError("No ingested MedDRA release is available")
    return dict(row)


def list_releases() -> list[dict[str, Any]]:
    return [dict(row) for row in db.query("SELECT * FROM releases ORDER BY imported_at DESC")]


def lookup_term(code: str, release_id: int) -> dict[str, Any] | None:
    row = db.query_one(
        """
        SELECT term_code, term_name, term_level, current_flag, pt_code
        FROM term_index WHERE release_id = ? AND term_code = ?
        """,
        (release_id, code),
    )
    return dict(row) if row else None


def _pt_paths(pt_code: str, release_id: int) -> list[dict[str, Any]]:
    rows = db.query(
        """
        SELECT * FROM mdhier
        WHERE release_id = ? AND pt_code = ?
        ORDER BY CASE WHEN primary_soc_fg = 'Y' THEN 0 ELSE 1 END, soc_name, hlt_name
        """,
        (release_id, pt_code),
    )
    return [dict(row) for row in rows]


def hierarchy_for_code(code: str, release_id: int) -> dict[str, Any]:
    term = lookup_term(code, release_id)
    if not term:
        raise LookupError(f"Unknown code {code}")
    level = term["term_level"]
    paths: list[dict[str, Any]] = []
    primary = None
    if level == "LLT":
        llt = db.query_one(
            "SELECT * FROM llt WHERE release_id = ? AND llt_code = ?",
            (release_id, code),
        )
        paths = _pt_paths(llt["pt_code"], release_id)
        primary = next((p for p in paths if p["primary_soc_fg"] == "Y"), paths[0] if paths else None)
        return {
            "term": term,
            "llt": dict(llt),
            "paths": paths,
            "primary_path": primary,
            "parent_pt": llt["pt_code"],
        }
    if level == "PT":
        paths = _pt_paths(code, release_id)
        primary = next((p for p in paths if p["primary_soc_fg"] == "Y"), paths[0] if paths else None)
        return {"term": term, "paths": paths, "primary_path": primary}
    if level == "HLT":
        rows = db.query(
            """
            SELECT DISTINCT h.hlt_code, h.hlt_name, g.hlgt_code, g.hlgt_name,
                   s.soc_code, s.soc_name, s.soc_abbrev
            FROM hlt h
            JOIN hlgt_hlt r ON r.release_id = h.release_id AND r.hlt_code = h.hlt_code
            JOIN hlgt g ON g.release_id = h.release_id AND g.hlgt_code = r.hlgt_code
            JOIN soc_hlgt sh ON sh.release_id = h.release_id AND sh.hlgt_code = g.hlgt_code
            JOIN soc s ON s.release_id = h.release_id AND s.soc_code = sh.soc_code
            WHERE h.release_id = ? AND h.hlt_code = ?
            ORDER BY s.soc_name, g.hlgt_name
            """,
            (release_id, code),
        )
        paths = [dict(row) for row in rows]
        return {"term": term, "paths": paths, "primary_path": paths[0] if paths else None}
    if level == "HLGT":
        rows = db.query(
            """
            SELECT g.hlgt_code, g.hlgt_name, s.soc_code, s.soc_name, s.soc_abbrev
            FROM hlgt g
            JOIN soc_hlgt sh ON sh.release_id = g.release_id AND sh.hlgt_code = g.hlgt_code
            JOIN soc s ON s.release_id = g.release_id AND s.soc_code = sh.soc_code
            WHERE g.release_id = ? AND g.hlgt_code = ?
            ORDER BY s.soc_name
            """,
            (release_id, code),
        )
        paths = [dict(row) for row in rows]
        return {"term": term, "paths": paths, "primary_path": paths[0] if paths else None}
    soc = db.query_one(
        "SELECT * FROM soc WHERE release_id = ? AND soc_code = ?",
        (release_id, code),
    )
    return {"term": term, "paths": [dict(soc)] if soc else [], "primary_path": dict(soc) if soc else None}


def children(code: str, release_id: int, limit: int = 200, offset: int = 0) -> dict[str, Any]:
    term = lookup_term(code, release_id)
    if not term:
        raise LookupError(f"Unknown code {code}")
    level = term["term_level"]
    if level == "LLT":
        return {"parent": term, "child_level": None, "total": 0, "results": []}
    if level == "SOC":
        sql = """
            SELECT g.hlgt_code AS code, g.hlgt_name AS name, 'HLGT' AS level,
                   (SELECT COUNT(*) FROM hlgt_hlt x WHERE x.release_id = g.release_id AND x.hlgt_code = g.hlgt_code) AS child_count
            FROM soc_hlgt r
            JOIN hlgt g ON g.release_id = r.release_id AND g.hlgt_code = r.hlgt_code
            WHERE r.release_id = ? AND r.soc_code = ?
            ORDER BY g.hlgt_name
        """
        params = (release_id, code)
    elif level == "HLGT":
        sql = """
            SELECT h.hlt_code AS code, h.hlt_name AS name, 'HLT' AS level,
                   (SELECT COUNT(*) FROM hlt_pt x WHERE x.release_id = h.release_id AND x.hlt_code = h.hlt_code) AS child_count
            FROM hlgt_hlt r
            JOIN hlt h ON h.release_id = r.release_id AND h.hlt_code = r.hlt_code
            WHERE r.release_id = ? AND r.hlgt_code = ?
            ORDER BY h.hlt_name
        """
        params = (release_id, code)
    elif level == "HLT":
        sql = """
            SELECT p.pt_code AS code, p.pt_name AS name, 'PT' AS level, p.primary_soc_code,
                   (SELECT COUNT(*) FROM llt x WHERE x.release_id = p.release_id AND x.pt_code = p.pt_code) AS child_count
            FROM hlt_pt r
            JOIN pt p ON p.release_id = r.release_id AND p.pt_code = r.pt_code
            WHERE r.release_id = ? AND r.hlt_code = ?
            ORDER BY p.pt_name
        """
        params = (release_id, code)
    else:
        sql = """
            SELECT l.llt_code AS code, l.llt_name AS name, 'LLT' AS level, l.llt_currency AS current_flag,
                   0 AS child_count
            FROM llt l
            WHERE l.release_id = ? AND l.pt_code = ?
            ORDER BY l.llt_name
        """
        params = (release_id, code)
    rows = db.query(sql, params)
    sliced = rows[offset : offset + limit]
    return {
        "parent": term,
        "child_level": CHILD_LEVEL[level],
        "total": len(rows),
        "offset": offset,
        "limit": limit,
        "results": [dict(row) for row in sliced],
    }


def soc_list(release_id: int) -> list[dict[str, Any]]:
    rows = db.query(
        """
        SELECT s.soc_code AS code, s.soc_name AS name, 'SOC' AS level, s.soc_abbrev,
               (SELECT COUNT(*) FROM soc_hlgt r WHERE r.release_id = s.release_id AND r.soc_code = s.soc_code) AS child_count,
               COALESCE(i.intl_ord, 999) AS intl_ord
        FROM soc s
        LEFT JOIN intl_ord i ON i.release_id = s.release_id AND i.soc_code = s.soc_code
        WHERE s.release_id = ?
        ORDER BY intl_ord, s.soc_name
        """,
        (release_id,),
    )
    return [dict(row) for row in rows]


def related_terms(code: str, release_id: int, limit: int = 50) -> dict[str, Any]:
    info = hierarchy_for_code(code, release_id)
    term = info["term"]
    related: list[dict[str, Any]] = []
    if term["term_level"] == "LLT":
        pt_code = term["pt_code"]
        siblings = db.query(
            """
            SELECT llt_code AS code, llt_name AS name, 'LLT' AS level, llt_currency AS current_flag
            FROM llt WHERE release_id = ? AND pt_code = ? AND llt_code != ?
            ORDER BY llt_name LIMIT ?
            """,
            (release_id, pt_code, code, limit),
        )
        related = [dict(row) for row in siblings]
        parent = lookup_term(pt_code, release_id)
    elif term["term_level"] == "PT":
        llts = db.query(
            """
            SELECT llt_code AS code, llt_name AS name, 'LLT' AS level, llt_currency AS current_flag
            FROM llt WHERE release_id = ? AND pt_code = ?
            ORDER BY llt_name LIMIT ?
            """,
            (release_id, code, limit),
        )
        related = [dict(row) for row in llts]
        parent = None
    else:
        kids = children(code, release_id, limit=limit)
        related = kids["results"]
        parent = None
    smqs = db.query(
        """
        SELECT s.smq_code, s.smq_name, c.scope, c.category, c.status
        FROM smq_content c
        JOIN smq_list s ON s.release_id = c.release_id AND s.smq_code = c.smq_code
        WHERE c.release_id = ? AND c.term_code = ?
        LIMIT ?
        """,
        (release_id, code, limit),
    )
    return {
        "term": term,
        "parent": parent,
        "related": related,
        "smqs": [dict(row) for row in smqs],
        "hierarchy": info,
    }


def term_details(code: str, release_id: int) -> dict[str, Any]:
    info = hierarchy_for_code(code, release_id)
    related = related_terms(code, release_id, limit=25)
    history = db.query(
        """
        SELECT term_name, term_version, term_type, status
        FROM term_history WHERE release_id = ? AND term_code = ?
        ORDER BY term_version
        """,
        (release_id, code),
    )
    release = db.query_one("SELECT version, language, imported_at, source_path FROM releases WHERE id = ?", (release_id,))
    primary = info.get("primary_path") or {}
    return {
        "code": code,
        "term": info["term"]["term_name"],
        "level": info["term"]["term_level"],
        "current_flag": info["term"]["current_flag"],
        "parent_pt": primary.get("pt_code") if info["term"]["term_level"] == "LLT" else (
            code if info["term"]["term_level"] == "PT" else None
        ),
        "parent_pt_name": primary.get("pt_name"),
        "parent_hlt": primary.get("hlt_code"),
        "parent_hlt_name": primary.get("hlt_name"),
        "parent_hlgt": primary.get("hlgt_code"),
        "parent_hlgt_name": primary.get("hlgt_name"),
        "parent_soc": primary.get("soc_code"),
        "parent_soc_name": primary.get("soc_name"),
        "primary_soc": primary.get("primary_soc_code") or primary.get("soc_code"),
        "primary_soc_fg": primary.get("primary_soc_fg"),
        "paths": info["paths"],
        "related": related["related"],
        "smqs": related["smqs"],
        "history": [dict(row) for row in history],
        "release": dict(release) if release else None,
        "source": "official MedDRA ASCII",
    }
