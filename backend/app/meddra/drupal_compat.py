"""Drupal genova_meddra response shapes for shared search and hierarchy routes."""

from __future__ import annotations

from typing import Any

from app.meddra import db
from app.meddra.hierarchy import active_release, soc_list


def _release() -> dict[str, Any]:
    return active_release()


def autocomplete(term: str, limit: int = 15, current_only: bool = True) -> dict[str, Any]:
    release = _release()
    release_id = int(release["id"])
    version = str(release["version"])
    needle = (term or "").strip()
    limit = max(1, min(int(limit or 15), 50))
    if len(needle) < 2:
        return {"version": version, "count": 0, "results": []}

    like = f"{needle.lower()}%"
    contains = f"%{needle.lower()}%"
    currency = "AND l.llt_currency = 'Y'" if current_only else ""
    rows = db.query(
        f"""
        SELECT l.llt_code, l.llt_name, l.llt_currency,
               p.pt_code, p.pt_name,
               m.hlt_name, m.hlgt_name, m.soc_name, m.soc_abbrev
        FROM llt l
        JOIN pt p ON p.release_id = l.release_id AND p.pt_code = l.pt_code
        JOIN mdhier m ON m.release_id = l.release_id AND m.pt_code = l.pt_code AND m.primary_soc_fg = 'Y'
        WHERE l.release_id = ?
          {currency}
          AND (lower(l.llt_name) LIKE ? OR lower(p.pt_name) LIKE ? OR lower(l.llt_name) LIKE ? OR lower(p.pt_name) LIKE ?)
        ORDER BY
          CASE WHEN lower(l.llt_name) = ? THEN 0 WHEN lower(p.pt_name) = ? THEN 1 ELSE 2 END,
          l.llt_name
        LIMIT ?
        """,
        (release_id, like, like, contains, contains, needle.lower(), needle.lower(), limit),
    )
    results = []
    for row in rows:
        item = dict(row)
        llt_name = item["llt_name"]
        pt_name = item["pt_name"]
        results.append({
            "llt_code": int(item["llt_code"]),
            "llt_name": llt_name,
            "llt_currency": item["llt_currency"],
            "pt_code": int(item["pt_code"]),
            "pt_name": pt_name,
            "hlt_name": item["hlt_name"],
            "hlgt_name": item["hlgt_name"],
            "soc_name": item["soc_name"],
            "soc_abbrev": item["soc_abbrev"],
            "meddra_version": version,
            "label": llt_name if llt_name == pt_name else f"{llt_name} → {pt_name}",
        })
    return {"version": version, "count": len(results), "results": results}


def hierarchy_search(term: str, limit: int = 30) -> dict[str, Any]:
    release = _release()
    release_id = int(release["id"])
    version = str(release["version"])
    needle = (term or "").strip()
    limit = max(1, min(int(limit or 30), 50))
    if len(needle) < 2:
        return {"version": version, "count": 0, "results": []}
    like = f"%{needle.lower()}%"
    rows = db.query(
        """
        SELECT l.llt_code, l.llt_name, l.llt_currency,
               p.pt_code, p.pt_name,
               m.hlt_code, m.hlt_name,
               m.hlgt_code, m.hlgt_name,
               m.soc_code, m.soc_name, m.soc_abbrev
        FROM llt l
        JOIN pt p ON p.release_id = l.release_id AND p.pt_code = l.pt_code
        JOIN mdhier m ON m.release_id = l.release_id AND m.pt_code = l.pt_code AND m.primary_soc_fg = 'Y'
        WHERE l.release_id = ?
          AND (
            lower(l.llt_name) LIKE ? OR lower(p.pt_name) LIKE ?
            OR lower(m.hlt_name) LIKE ? OR lower(m.hlgt_name) LIKE ?
            OR lower(m.soc_name) LIKE ? OR lower(m.soc_abbrev) LIKE ?
          )
        ORDER BY m.soc_name, m.hlgt_name, m.hlt_name, p.pt_name, l.llt_name
        LIMIT ?
        """,
        (release_id, like, like, like, like, like, like, limit * 3),
    )
    results = []
    seen: set[tuple[Any, ...]] = set()
    needle_l = needle.lower()
    for row in rows:
        item = dict(row)
        match_level, match_name = _deepest_match(item, needle_l)
        if not match_level:
            continue
        key = (
            item["soc_code"], item["hlgt_code"], item["hlt_code"],
            item["pt_code"], item["llt_code"], match_level,
        )
        if key in seen:
            continue
        seen.add(key)
        results.append({
            "match_level": match_level,
            "match_name": match_name,
            "soc_code": int(item["soc_code"]),
            "soc_name": item["soc_name"],
            "soc_abbrev": item["soc_abbrev"],
            "hlgt_code": int(item["hlgt_code"]),
            "hlgt_name": item["hlgt_name"],
            "hlt_code": int(item["hlt_code"]),
            "hlt_name": item["hlt_name"],
            "pt_code": int(item["pt_code"]),
            "pt_name": item["pt_name"],
            "llt_code": int(item["llt_code"]),
            "llt_name": item["llt_name"],
            "llt_currency": item["llt_currency"],
        })
        if len(results) >= limit:
            break
    return {"version": version, "count": len(results), "results": results}


def _deepest_match(row: dict[str, Any], needle: str) -> tuple[str | None, str | None]:
    for level, field in (
        ("llt", "llt_name"),
        ("pt", "pt_name"),
        ("hlt", "hlt_name"),
        ("hlgt", "hlgt_name"),
        ("soc", "soc_name"),
    ):
        name = str(row.get(field) or "")
        if name and needle in name.lower():
            return level, name
    abbrev = str(row.get("soc_abbrev") or "")
    if abbrev and needle in abbrev.lower():
        return "soc", str(row.get("soc_name") or abbrev)
    return None, None


def drupal_soc_list() -> dict[str, Any]:
    release_id = int(_release()["id"])
    results = [
        {
            "soc_code": int(item["code"]),
            "soc_name": item["name"],
            "soc_abbrev": item.get("soc_abbrev") or "",
            "new_add_version": "",
            "active_status": 1,
        }
        for item in soc_list(release_id)
    ]
    return {"count": len(results), "results": results}


def drupal_hlgt_by_soc(soc_code: int) -> dict[str, Any]:
    release_id = int(_release()["id"])
    rows = db.query(
        """
        SELECT g.hlgt_code, g.hlgt_name
        FROM soc_hlgt r
        JOIN hlgt g ON g.release_id = r.release_id AND g.hlgt_code = r.hlgt_code
        WHERE r.release_id = ? AND r.soc_code = ?
        ORDER BY g.hlgt_name
        """,
        (release_id, str(soc_code)),
    )
    results = [
        {"hlgt_code": int(row["hlgt_code"]), "hlgt_name": row["hlgt_name"], "new_add_version": "", "active_status": 1}
        for row in rows
    ]
    return {"soc_code": soc_code, "count": len(results), "results": results}


def drupal_hlt_by_hlgt(hlgt_code: int) -> dict[str, Any]:
    release_id = int(_release()["id"])
    rows = db.query(
        """
        SELECT h.hlt_code, h.hlt_name
        FROM hlgt_hlt r
        JOIN hlt h ON h.release_id = r.release_id AND h.hlt_code = r.hlt_code
        WHERE r.release_id = ? AND r.hlgt_code = ?
        ORDER BY h.hlt_name
        """,
        (release_id, str(hlgt_code)),
    )
    results = [
        {"hlt_code": int(row["hlt_code"]), "hlt_name": row["hlt_name"], "new_add_version": "", "active_status": 1}
        for row in rows
    ]
    return {"hlgt_code": hlgt_code, "count": len(results), "results": results}


def drupal_pt_by_hlt(hlt_code: int) -> dict[str, Any]:
    release_id = int(_release()["id"])
    rows = db.query(
        """
        SELECT p.pt_code, p.pt_name, p.primary_soc_code
        FROM hlt_pt r
        JOIN pt p ON p.release_id = r.release_id AND p.pt_code = r.pt_code
        WHERE r.release_id = ? AND r.hlt_code = ?
        ORDER BY p.pt_name
        """,
        (release_id, str(hlt_code)),
    )
    results = [
        {
            "pt_code": int(row["pt_code"]),
            "pt_name": row["pt_name"],
            "primary_soc_code": int(row["primary_soc_code"]) if row["primary_soc_code"] else None,
            "new_add_version": "",
            "active_status": 1,
        }
        for row in rows
    ]
    return {"hlt_code": hlt_code, "count": len(results), "results": results}


def drupal_llt_by_pt(pt_code: int) -> dict[str, Any]:
    release_id = int(_release()["id"])
    rows = db.query(
        """
        SELECT llt_code, llt_name, llt_currency
        FROM llt
        WHERE release_id = ? AND pt_code = ?
        ORDER BY llt_currency DESC, llt_name
        """,
        (release_id, str(pt_code)),
    )
    results = [
        {
            "llt_code": int(row["llt_code"]),
            "llt_name": row["llt_name"],
            "llt_currency": row["llt_currency"],
            "new_add_version": "",
            "active_status": 1,
        }
        for row in rows
    ]
    return {"pt_code": pt_code, "count": len(results), "results": results}


def drupal_lookup_pt(pt_code: int) -> dict[str, Any] | None:
    release = _release()
    row = db.query_one(
        """
        SELECT p.pt_code, p.pt_name, m.hlt_code, m.hlt_name, m.hlgt_code, m.hlgt_name,
               m.soc_code, m.soc_name, m.soc_abbrev
        FROM pt p
        JOIN mdhier m ON m.release_id = p.release_id AND m.pt_code = p.pt_code AND m.primary_soc_fg = 'Y'
        WHERE p.release_id = ? AND p.pt_code = ?
        LIMIT 1
        """,
        (int(release["id"]), str(pt_code)),
    )
    if not row:
        return None
    return {
        "pt_code": int(row["pt_code"]),
        "pt_name": row["pt_name"],
        "hlt_code": int(row["hlt_code"]),
        "hlt_name": row["hlt_name"],
        "hlgt_code": int(row["hlgt_code"]),
        "hlgt_name": row["hlgt_name"],
        "soc_code": int(row["soc_code"]),
        "soc_name": row["soc_name"],
        "soc_abbrev": row["soc_abbrev"],
    }


def drupal_lookup_llt(llt_code: int) -> dict[str, Any] | None:
    release = _release()
    row = db.query_one(
        """
        SELECT l.llt_code, l.llt_name, l.llt_currency,
               p.pt_code, p.pt_name, m.hlt_name, m.hlgt_name, m.soc_name, m.soc_abbrev
        FROM llt l
        JOIN pt p ON p.release_id = l.release_id AND p.pt_code = l.pt_code
        JOIN mdhier m ON m.release_id = l.release_id AND m.pt_code = l.pt_code AND m.primary_soc_fg = 'Y'
        WHERE l.release_id = ? AND l.llt_code = ?
        LIMIT 1
        """,
        (int(release["id"]), str(llt_code)),
    )
    if not row:
        return None
    return {
        "llt_code": int(row["llt_code"]),
        "llt_name": row["llt_name"],
        "llt_currency": row["llt_currency"],
        "pt_code": int(row["pt_code"]),
        "pt_name": row["pt_name"],
        "hlt_name": row["hlt_name"],
        "hlgt_name": row["hlgt_name"],
        "soc_name": row["soc_name"],
        "soc_abbrev": row["soc_abbrev"],
    }
