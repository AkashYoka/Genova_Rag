"""Lazy, path-aware browsing of the official MedDRA hierarchy and SMQs."""

from __future__ import annotations

from typing import Any

from app.meddra import db
from app.meddra.hierarchy import CHILD_LEVEL, LEVELS, soc_list

SMQ_LEVELS = {"1": "SOC", "2": "HLGT", "3": "HLT", "4": "PT", "5": "LLT", "0": "SMQ"}


def get_term(code: str, release_id: int, level: str | None = None) -> dict[str, Any]:
    if level == "SMQ" or (level is None and code.startswith("2")):
        row = db.query_one(
            "SELECT * FROM smq_list WHERE release_id=? AND smq_code=?", (release_id, code))
        if row:
            return {
                "code": row["smq_code"], "name": row["smq_name"], "level": "SMQ",
                "current_flag": "Y" if row["status"] == "A" else "N",
                "description": row["smq_description"], "note": row["smq_note"],
                "version": row["meddra_version"], "algorithm": row["algorithm"],
            }
        if level == "SMQ":
            raise LookupError(f"Unknown SMQ {code}")
    if level:
        if level not in LEVELS:
            raise LookupError(f"Unknown terminology level {level}")
        row = db.query_one(
            """SELECT term_code AS code, term_name AS name, term_level AS level, current_flag, pt_code
               FROM term_index WHERE release_id=? AND term_code=? AND term_level=?""",
            (release_id, code, level),
        )
    else:
        row = db.query_one(
            """SELECT term_code AS code, term_name AS name, term_level AS level, current_flag, pt_code
               FROM term_index WHERE release_id=? AND term_code=?
               ORDER BY CASE term_level WHEN 'LLT' THEN 0 ELSE 1 END""",
            (release_id, code),
        )
    if not row:
        raise LookupError(f"Unknown MedDRA code {code}")
    return dict(row)


def search(text: str, release_id: int, level: str | None = None, limit: int = 40) -> dict[str, Any]:
    value = text.strip()
    if not value:
        return {"results": [], "has_more": False}
    escaped = value.casefold().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    contains = f"%{escaped}%"
    prefix = f"{escaped}%"
    results: list[dict[str, Any]] = []

    if level != "SMQ":
        params: list[Any] = [release_id]
        if value.isdigit():
            condition = "term_code = ?"
            params.append(value)
        else:
            condition = "lower(term_name) LIKE ? ESCAPE '\\'"
            params.append(contains)
        if level:
            condition += " AND term_level = ?"
            params.append(level)
        rows = db.query(
            f"""
            SELECT term_code AS code, term_name AS name, term_level AS level, current_flag
            FROM term_index
            WHERE release_id=? AND {condition}
            ORDER BY CASE WHEN lower(term_name)=? THEN 0
                          WHEN lower(term_name) LIKE ? ESCAPE '\\' THEN 1 ELSE 2 END,
                     CASE WHEN current_flag='Y' THEN 0 ELSE 1 END,
                     length(term_name), term_name,
                     CASE term_level WHEN 'SOC' THEN 0 WHEN 'HLGT' THEN 1 WHEN 'HLT' THEN 2
                          WHEN 'PT' THEN 3 ELSE 4 END
            LIMIT ?
            """,
            [*params, value.casefold(), prefix, limit + 1],
        )
        results.extend(dict(row) for row in rows)

    if not level or level == "SMQ":
        if value.isdigit():
            condition = "smq_code = ?"
            params = [release_id, value]
        else:
            condition = "lower(smq_name) LIKE ? ESCAPE '\\'"
            params = [release_id, contains]
        rows = db.query(
            f"""SELECT smq_code AS code, smq_name AS name, 'SMQ' AS level,
                       CASE WHEN status='A' THEN 'Y' ELSE 'N' END AS current_flag
                FROM smq_list WHERE release_id=? AND {condition}
                ORDER BY CASE WHEN lower(smq_name)=? THEN 0 ELSE 1 END, smq_name
                LIMIT ?""",
            [*params, value.casefold(), limit + 1],
        )
        smqs = [dict(row) for row in rows]
        if smqs and level != "SMQ":
            # Keep SMQ matches visible alongside terminology matches.
            reserved = min(len(smqs), max(5, limit - len(results)))
            results = results[:limit - reserved] + smqs[:reserved] + results[limit - reserved:] + smqs[reserved:]
        else:
            results.extend(smqs)

    return {"results": results[:limit], "has_more": len(results) > limit}


def _smq_children(code: str, release_id: int, limit: int, offset: int) -> dict[str, Any]:
    base = """
        SELECT c.term_code AS code,
               CASE WHEN c.term_level='0' THEN s.smq_name ELSE t.term_name END AS name,
               CASE c.term_level WHEN '0' THEN 'SMQ' WHEN '1' THEN 'SOC' WHEN '2' THEN 'HLGT'
                    WHEN '3' THEN 'HLT' WHEN '4' THEN 'PT' WHEN '5' THEN 'LLT' END AS level,
               CASE WHEN c.term_level='0' THEN
                        CASE WHEN s.status='A' THEN 'Y' ELSE 'N' END
                    ELSE t.current_flag END AS current_flag,
               c.scope, c.category, c.weight, c.status AS smq_status
        FROM smq_content c
        LEFT JOIN smq_list s ON c.term_level='0' AND s.release_id=c.release_id AND s.smq_code=c.term_code
        LEFT JOIN term_index t ON c.term_level!='0' AND t.release_id=c.release_id AND t.term_code=c.term_code
             AND t.term_level = CASE c.term_level WHEN '1' THEN 'SOC' WHEN '2' THEN 'HLGT'
                  WHEN '3' THEN 'HLT' WHEN '4' THEN 'PT' WHEN '5' THEN 'LLT' END
        WHERE c.release_id=? AND c.smq_code=?
    """
    total = db.query_one(
        "SELECT COUNT(*) AS n FROM smq_content WHERE release_id=? AND smq_code=?",
        (release_id, code),
    )["n"]
    rows = db.query(
        base + """ ORDER BY CASE WHEN c.term_level='0' THEN 0 ELSE 1 END,
                   CASE WHEN c.status='A' THEN 0 ELSE 1 END, name, c.term_code
                   LIMIT ? OFFSET ?""",
        (release_id, code, limit, offset),
    )
    results = []
    for row in rows:
        item = dict(row)
        if not item["name"]:
            continue
        item["child_count"] = _child_count(item["code"], item["level"], release_id)
        results.append(item)
    return {"total": total, "offset": offset, "limit": limit, "results": results}


def _child_count(code: str, level: str, release_id: int) -> int:
    queries = {
        "SOC": "SELECT COUNT(*) AS n FROM soc_hlgt WHERE release_id=? AND soc_code=?",
        "HLGT": "SELECT COUNT(*) AS n FROM hlgt_hlt WHERE release_id=? AND hlgt_code=?",
        "HLT": "SELECT COUNT(*) AS n FROM hlt_pt WHERE release_id=? AND hlt_code=?",
        "PT": "SELECT COUNT(*) AS n FROM llt WHERE release_id=? AND pt_code=?",
        "SMQ": "SELECT COUNT(*) AS n FROM smq_content WHERE release_id=? AND smq_code=?",
    }
    sql = queries.get(level)
    return int(db.query_one(sql, (release_id, code))["n"]) if sql else 0


def children(code: str, level: str, release_id: int, limit: int = 50, offset: int = 0,
             soc: str | None = None, hlgt: str | None = None) -> dict[str, Any]:
    if code == "ROOT":
        roots = soc_list(release_id)
        return {"parent": None, "total": len(roots), "offset": 0, "limit": len(roots), "results": roots}
    parent = get_term(code, release_id, level)
    if level == "SMQ":
        return {"parent": parent, **_smq_children(code, release_id, limit, offset)}
    if level == "LLT":
        return {"parent": parent, "total": 0, "offset": 0, "limit": limit, "results": []}

    # Restrict traversal to paths recorded in the official mdhier table.
    if level == "SOC":
        sql = """
            SELECT g.hlgt_code AS code, g.hlgt_name AS name, 'HLGT' AS level,
                   COUNT(DISTINCT m.hlt_code) AS child_count,
                   MAX(CASE WHEN m.primary_soc_fg='Y' THEN 1 ELSE 0 END) AS has_primary,
                   MAX(CASE WHEN m.primary_soc_fg!='Y' THEN 1 ELSE 0 END) AS has_secondary
            FROM mdhier m
            JOIN hlgt g ON g.release_id=m.release_id AND g.hlgt_code=m.hlgt_code
            JOIN soc_hlgt r ON r.release_id=m.release_id AND r.soc_code=m.soc_code AND r.hlgt_code=m.hlgt_code
            WHERE m.release_id=? AND m.soc_code=?
            GROUP BY g.hlgt_code, g.hlgt_name
        """
        params: list[Any] = [release_id, code]
    elif level == "HLGT":
        sql = """
            SELECT h.hlt_code AS code, h.hlt_name AS name, 'HLT' AS level,
                   COUNT(DISTINCT m.pt_code) AS child_count,
                   MAX(CASE WHEN m.primary_soc_fg='Y' THEN 1 ELSE 0 END) AS has_primary,
                   MAX(CASE WHEN m.primary_soc_fg!='Y' THEN 1 ELSE 0 END) AS has_secondary
            FROM mdhier m
            JOIN hlt h ON h.release_id=m.release_id AND h.hlt_code=m.hlt_code
            JOIN hlgt_hlt r ON r.release_id=m.release_id AND r.hlgt_code=m.hlgt_code AND r.hlt_code=m.hlt_code
            WHERE m.release_id=? AND m.hlgt_code=?
        """
        params = [release_id, code]
        if soc:
            sql += " AND m.soc_code=?"
            params.append(soc)
        sql += " GROUP BY h.hlt_code, h.hlt_name"
    elif level == "HLT":
        sql = """
            SELECT p.pt_code AS code, p.pt_name AS name, 'PT' AS level,
                   (SELECT COUNT(*) FROM llt l WHERE l.release_id=p.release_id AND l.pt_code=p.pt_code) AS child_count,
                   MAX(CASE WHEN m.primary_soc_fg='Y' THEN 1 ELSE 0 END) AS has_primary,
                   MAX(CASE WHEN m.primary_soc_fg!='Y' THEN 1 ELSE 0 END) AS has_secondary
            FROM mdhier m
            JOIN pt p ON p.release_id=m.release_id AND p.pt_code=m.pt_code
            JOIN hlt_pt r ON r.release_id=m.release_id AND r.hlt_code=m.hlt_code AND r.pt_code=m.pt_code
            WHERE m.release_id=? AND m.hlt_code=?
        """
        params = [release_id, code]
        if soc:
            sql += " AND m.soc_code=?"
            params.append(soc)
        if hlgt:
            sql += " AND m.hlgt_code=?"
            params.append(hlgt)
        sql += " GROUP BY p.pt_code, p.pt_name"
    else:
        sql = """
            SELECT l.llt_code AS code, l.llt_name AS name, 'LLT' AS level,
                   l.llt_currency AS current_flag, 0 AS child_count
            FROM llt l WHERE l.release_id=? AND l.pt_code=?
        """
        params = [release_id, code]

    total = int(db.query_one(f"SELECT COUNT(*) AS n FROM ({sql})", params)["n"])
    order = " ORDER BY CASE WHEN current_flag='Y' THEN 0 ELSE 1 END, name, code" if level == "PT" else " ORDER BY name, code"
    rows = [dict(row) for row in db.query(
        f"SELECT * FROM ({sql}){order} LIMIT ? OFFSET ?", [*params, limit, offset])]

    if level == "PT" and soc:
        pt = db.query_one("SELECT primary_soc_code FROM pt WHERE release_id=? AND pt_code=?", (release_id, code))
        for row in rows:
            row["soc_assignment"] = "primary" if pt and pt["primary_soc_code"] == soc else "secondary"
    elif level in {"HLT", "HLGT", "SOC"} and (soc or level == "SOC"):
        for row in rows:
            has_primary = row.pop("has_primary", 0)
            has_secondary = row.pop("has_secondary", 0)
            if level == "HLT":
                row["soc_assignment"] = "primary" if has_primary else "secondary"
            else:
                row["soc_assignment"] = (
                    "mixed" if has_primary and has_secondary else "primary" if has_primary else "secondary"
                )
    else:
        for row in rows:
            row.pop("has_primary", None)
            row.pop("has_secondary", None)

    return {"parent": parent, "child_level": CHILD_LEVEL[level], "total": total,
            "offset": offset, "limit": limit, "results": rows}


def details(code: str, level: str, release_id: int) -> dict[str, Any]:
    term = get_term(code, release_id, level)
    term["child_count"] = _child_count(code, level, release_id)
    paths: list[dict[str, Any]] = []
    if level == "SMQ":
        parents = db.query(
            """SELECT s.smq_code AS code, s.smq_name AS name, 'SMQ' AS level
               FROM smq_content c JOIN smq_list s
                 ON s.release_id=c.release_id AND s.smq_code=c.smq_code
               WHERE c.release_id=? AND c.term_code=? AND c.term_level='0'
               ORDER BY s.smq_name""",
            (release_id, code),
        )
        return {
            "term": term, "paths": [], "smqs": [], "history": [],
            "parent_smqs": [dict(row) for row in parents],
        }

    columns = {
        "SOC": "m.soc_code", "HLGT": "m.hlgt_code", "HLT": "m.hlt_code",
        "PT": "m.pt_code", "LLT": "m.pt_code",
    }
    path_code = term["pt_code"] if level == "LLT" else code
    if level in {"PT", "LLT"}:
        select = """m.soc_code, m.soc_name, m.hlgt_code, m.hlgt_name,
                    m.hlt_code, m.hlt_name, m.pt_code, m.pt_name,
                    m.primary_soc_code, m.primary_soc_fg"""
        order = "CASE WHEN m.primary_soc_fg='Y' THEN 0 ELSE 1 END, m.soc_name, m.hlgt_name, m.hlt_name"
    elif level == "HLT":
        select = "m.soc_code, m.soc_name, m.hlgt_code, m.hlgt_name, m.hlt_code, m.hlt_name"
        order = "m.soc_name, m.hlgt_name"
    elif level == "HLGT":
        select = "m.soc_code, m.soc_name, m.hlgt_code, m.hlgt_name"
        order = "m.soc_name"
    else:
        select = "m.soc_code, m.soc_name"
        order = "m.soc_name"
    rows = db.query(
        f"""SELECT DISTINCT {select} FROM mdhier m
            WHERE m.release_id=? AND {columns[level]}=? ORDER BY {order}""",
        (release_id, path_code),
    )
    for row in rows:
        path = dict(row)
        if level == "LLT":
            path.update(llt_code=code, llt_name=term["name"])
        paths.append(path)

    codes = [code]
    if level == "LLT" and term.get("pt_code") and term["pt_code"] != code:
        codes.append(term["pt_code"])
    placeholders = ",".join("?" for _ in codes)
    smqs = db.query(
        f"""SELECT s.smq_code AS code, s.smq_name AS name, s.status AS smq_status,
                   c.term_code, c.scope, c.category, c.weight, c.status
            FROM smq_content c
            JOIN smq_list s ON s.release_id=c.release_id AND s.smq_code=c.smq_code
            WHERE c.release_id=? AND c.term_code IN ({placeholders}) AND c.term_level!='0'
            ORDER BY s.smq_name, c.term_code""",
        (release_id, *codes),
    )
    history = db.query(
        """SELECT term_name, term_version, term_type, action_flag, status
           FROM term_history WHERE release_id=? AND term_code=?
           ORDER BY CAST(term_version AS REAL) DESC, id DESC""",
        (release_id, code),
    )
    # A PT and its equivalent LLT share a code; show history for the selected level.
    history_rows = [
        dict(row) for row in history
        if not row["term_type"] or row["term_type"].upper() == level
    ]
    return {
        "term": term,
        "paths": paths,
        "smqs": [dict(row) for row in smqs],
        "history": history_rows,
        "parent_smqs": [],
    }
