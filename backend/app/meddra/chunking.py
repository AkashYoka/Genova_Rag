"""Hierarchy-aware MedDRA chunks. Token windows are not used."""

from __future__ import annotations

import json
from typing import Any

from app.meddra import db


def _chunk_id(version: str, level: str, code: str) -> str:
    return f"meddra:{version}:{level}:{code}"


def generate_chunks(release_id: int, version: str) -> int:
    db.execute("DELETE FROM chunks WHERE release_id = ?", (release_id,))
    rows: list[tuple[Any, ...]] = []

    for soc in db.query("SELECT * FROM soc WHERE release_id = ?", (release_id,)):
        children = db.query(
            """
            SELECT g.hlgt_code, g.hlgt_name FROM soc_hlgt r
            JOIN hlgt g ON g.release_id = r.release_id AND g.hlgt_code = r.hlgt_code
            WHERE r.release_id = ? AND r.soc_code = ? ORDER BY g.hlgt_name
            """,
            (release_id, soc["soc_code"]),
        )
        payload = {
            "level": "SOC",
            "code": soc["soc_code"],
            "name": soc["soc_name"],
            "abbrev": soc["soc_abbrev"],
            "child_hlgt": [dict(item) for item in children],
            "release": version,
        }
        text = (
            f"SOC {soc['soc_code']} {soc['soc_name']} ({soc['soc_abbrev']}). "
            f"Child HLGTs: {', '.join(item['hlgt_name'] for item in children)}. Release {version}."
        )
        rows.append((_chunk_id(version, "SOC", soc["soc_code"]), release_id, soc["soc_code"], "SOC", "soc.asc", text, json.dumps(payload)))

    for hlgt in db.query("SELECT * FROM hlgt WHERE release_id = ?", (release_id,)):
        parents = db.query(
            """
            SELECT s.soc_code, s.soc_name FROM soc_hlgt r
            JOIN soc s ON s.release_id = r.release_id AND s.soc_code = r.soc_code
            WHERE r.release_id = ? AND r.hlgt_code = ?
            """,
            (release_id, hlgt["hlgt_code"]),
        )
        children = db.query(
            """
            SELECT h.hlt_code, h.hlt_name FROM hlgt_hlt r
            JOIN hlt h ON h.release_id = r.release_id AND h.hlt_code = r.hlt_code
            WHERE r.release_id = ? AND r.hlgt_code = ? ORDER BY h.hlt_name
            """,
            (release_id, hlgt["hlgt_code"]),
        )
        payload = {
            "level": "HLGT",
            "code": hlgt["hlgt_code"],
            "name": hlgt["hlgt_name"],
            "parent_socs": [dict(item) for item in parents],
            "child_hlt": [dict(item) for item in children],
            "release": version,
        }
        text = (
            f"HLGT {hlgt['hlgt_code']} {hlgt['hlgt_name']}. "
            f"Parent SOCs: {', '.join(item['soc_name'] for item in parents)}. "
            f"Child HLTs: {', '.join(item['hlt_name'] for item in children[:40])}. Release {version}."
        )
        rows.append((_chunk_id(version, "HLGT", hlgt["hlgt_code"]), release_id, hlgt["hlgt_code"], "HLGT", "hlgt.asc", text, json.dumps(payload)))

    for hlt in db.query("SELECT * FROM hlt WHERE release_id = ?", (release_id,)):
        parents = db.query(
            """
            SELECT g.hlgt_code, g.hlgt_name FROM hlgt_hlt r
            JOIN hlgt g ON g.release_id = r.release_id AND g.hlgt_code = r.hlgt_code
            WHERE r.release_id = ? AND r.hlt_code = ?
            """,
            (release_id, hlt["hlt_code"]),
        )
        socs = db.query(
            """
            SELECT DISTINCT s.soc_code, s.soc_name
            FROM hlgt_hlt r
            JOIN soc_hlgt sh ON sh.release_id = r.release_id AND sh.hlgt_code = r.hlgt_code
            JOIN soc s ON s.release_id = r.release_id AND s.soc_code = sh.soc_code
            WHERE r.release_id = ? AND r.hlt_code = ?
            """,
            (release_id, hlt["hlt_code"]),
        )
        children = db.query(
            """
            SELECT p.pt_code, p.pt_name FROM hlt_pt r
            JOIN pt p ON p.release_id = r.release_id AND p.pt_code = r.pt_code
            WHERE r.release_id = ? AND r.hlt_code = ? ORDER BY p.pt_name
            """,
            (release_id, hlt["hlt_code"]),
        )
        payload = {
            "level": "HLT",
            "code": hlt["hlt_code"],
            "name": hlt["hlt_name"],
            "parent_hlgt": [dict(item) for item in parents],
            "parent_socs": [dict(item) for item in socs],
            "child_pt": [dict(item) for item in children],
            "release": version,
        }
        text = (
            f"HLT {hlt['hlt_code']} {hlt['hlt_name']}. "
            f"Parent HLGTs: {', '.join(item['hlgt_name'] for item in parents)}. "
            f"SOC context: {', '.join(item['soc_name'] for item in socs)}. "
            f"Child PTs: {', '.join(item['pt_name'] for item in children[:40])}. Release {version}."
        )
        rows.append((_chunk_id(version, "HLT", hlt["hlt_code"]), release_id, hlt["hlt_code"], "HLT", "hlt.asc", text, json.dumps(payload)))

    pt_paths: dict[str, list[dict[str, Any]]] = {}
    for path in db.query("SELECT * FROM mdhier WHERE release_id = ?", (release_id,)):
        pt_paths.setdefault(path["pt_code"], []).append(dict(path))

    llt_by_pt: dict[str, list[dict[str, Any]]] = {}
    llts = db.query("SELECT * FROM llt WHERE release_id = ?", (release_id,))
    for llt in llts:
        llt_by_pt.setdefault(llt["pt_code"], []).append(dict(llt))

    for pt in db.query("SELECT * FROM pt WHERE release_id = ?", (release_id,)):
        paths = pt_paths.get(pt["pt_code"], [])
        associated = llt_by_pt.get(pt["pt_code"], [])
        payload = {
            "level": "PT",
            "code": pt["pt_code"],
            "name": pt["pt_name"],
            "primary_soc_code": pt["primary_soc_code"],
            "paths": paths,
            "llts": [{"code": item["llt_code"], "name": item["llt_name"], "current": item["llt_currency"]} for item in associated],
            "release": version,
        }
        path_text = "; ".join(
            f"{item['soc_name']} > {item['hlgt_name']} > {item['hlt_name']} > {item['pt_name']}"
            + (" [primary]" if item["primary_soc_fg"] == "Y" else "")
            for item in paths
        )
        text = (
            f"PT {pt['pt_code']} {pt['pt_name']}. Hierarchy: {path_text}. "
            f"LLTs: {', '.join(item['llt_name'] for item in associated[:30])}. Release {version}."
        )
        rows.append((_chunk_id(version, "PT", pt["pt_code"]), release_id, pt["pt_code"], "PT", "pt.asc", text, json.dumps(payload)))

    pt_name = {row["pt_code"]: row["pt_name"] for row in db.query("SELECT pt_code, pt_name FROM pt WHERE release_id = ?", (release_id,))}
    for llt in llts:
        paths = pt_paths.get(llt["pt_code"], [])
        primary = next((item for item in paths if item["primary_soc_fg"] == "Y"), paths[0] if paths else {})
        synonyms = [
            item["llt_name"]
            for item in llt_by_pt.get(llt["pt_code"], [])
            if item["llt_code"] != llt["llt_code"]
        ]
        payload = {
            "level": "LLT",
            "code": llt["llt_code"],
            "name": llt["llt_name"],
            "current": llt["llt_currency"],
            "pt_code": llt["pt_code"],
            "pt_name": pt_name.get(llt["pt_code"]),
            "paths": paths,
            "primary_soc_fg": primary.get("primary_soc_fg"),
            "synonyms": synonyms[:40],
            "release": version,
        }
        text = (
            f"LLT {llt['llt_code']} {llt['llt_name']}. "
            f"PT {llt['pt_code']} {pt_name.get(llt['pt_code'], '')}. "
            f"HLT {primary.get('hlt_name', '')}. HLGT {primary.get('hlgt_name', '')}. "
            f"SOC {primary.get('soc_name', '')}. Current {llt['llt_currency']}. "
            f"Related LLTs: {', '.join(synonyms[:20])}. Release {version}."
        )
        rows.append((_chunk_id(version, "LLT", llt["llt_code"]), release_id, llt["llt_code"], "LLT", "llt.asc", text, json.dumps(payload)))

    db.executemany(
        """
        INSERT INTO chunks(chunk_id, release_id, term_code, term_level, source_file, embedding_text, payload_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    return len(rows)
