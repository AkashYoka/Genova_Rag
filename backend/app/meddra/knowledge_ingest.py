"""Knowledge ingest. PDFs use the Genova RAG pipeline; MedDRA stays hierarchical."""

from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any

from app.meddra import db
from app.meddra.config import get_settings
from app.meddra.embeddings import Embedder, resolve_provider
from app.meddra.hierarchy import active_release
from app.meddra.rag_settings import get_value

logger = logging.getLogger(__name__)

HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+|[A-Z][A-Z0-9 /,&-]{8,}|table\s+\d+|figure\s+\d+)",
    re.IGNORECASE,
)
SEE_TABLE_RE = re.compile(r"\b(?:see|refer to)\s+table\s+(\d+)", re.IGNORECASE)
SEE_SECTION_RE = re.compile(r"\b(?:see|refer to)\s+(?:section\s+)?([A-Z][A-Za-z0-9 ,/-]{4,60})")
MAX_CHUNK_CHARS = 1400


def slug(value: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", (value or "").strip().lower()).strip("_")
    return text or "all"


def document_key(category: str, doc_type: str, company: str, drug: str, scope: str) -> str:
    return "_".join([
        slug(category),
        slug(doc_type),
        slug(company) if (company or "").strip() else "all",
        slug(drug) if (drug or "").strip() else "all",
        slug(scope),
    ])


def _chroma():
    import chromadb

    settings = get_settings()
    Path(settings.KNOWLEDGE_CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=settings.KNOWLEDGE_CHROMA_DIR)
    provider = resolve_provider()
    dim = 1024 if provider == "bedrock" else (768 if provider == "ollama" else 384)
    name = f"knowledge_{provider}_{dim}"
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def extract_file(path: Path, filename: str) -> dict[str, Any]:
    suffix = path.suffix.lower().lstrip(".") or Path(filename).suffix.lower().lstrip(".")
    if suffix == "pdf":
        raise RuntimeError("PDF knowledge documents are indexed by the Genova RAG pipeline")
    if suffix == "docx":
        return _extract_docx(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    return _extract_plain(text, page_count=1)


def _extract_plain(text: str, page_count: int = 1) -> dict[str, Any]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        paragraphs = [text.strip() or " "]
    elements = []
    for para in paragraphs:
        kind = "heading" if HEADING_RE.match(para.splitlines()[0]) and len(para) < 120 else "paragraph"
        elements.append({"type": kind, "text": para, "page": 1, "page_end": 1})
    return {"page_count": page_count, "elements": elements, "tables": []}


def _extract_docx(path: Path) -> dict[str, Any]:
    from docx import Document

    doc = Document(str(path))
    elements = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        kind = "heading" if "heading" in style else "paragraph"
        elements.append({"type": kind, "text": text, "page": 1, "page_end": 1})
    tables = []
    for index, table in enumerate(doc.tables, start=1):
        rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
        headers = rows[0] if rows else []
        body = rows[1:] if len(rows) > 1 else []
        tables.append({
            "table_index": index,
            "title": f"Table {index}",
            "page": 1,
            "headers": headers,
            "rows": body,
            "text": _table_text(f"Table {index}", headers, body),
        })
        elements.append({"type": "table", "text": tables[-1]["text"], "page": 1, "page_end": 1, "table_index": index})
    return {"page_count": 1, "elements": elements or [{"type": "paragraph", "text": " ", "page": 1, "page_end": 1}], "tables": tables}


def _extract_pdf(path: Path) -> dict[str, Any]:
    import pymupdf as fitz

    doc = fitz.open(str(path))
    elements: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    table_index = 0
    try:
        for page_number, page in enumerate(doc, start=1):
            found_tables = []
            try:
                found_tables = list(page.find_tables().tables) if hasattr(page, "find_tables") else []
            except Exception:
                found_tables = []
            table_boxes = []
            for table in found_tables:
                table_index += 1
                extracted = table.extract() or []
                headers = [str(cell or "").strip() for cell in (extracted[0] if extracted else [])]
                body = [[str(cell or "").strip() for cell in row] for row in extracted[1:]]
                title = f"Table {table_index}"
                nearby = page.get_text("text") or ""
                caption = _caption_near(nearby, table_index)
                if caption:
                    title = caption
                payload = {
                    "table_index": table_index,
                    "title": title,
                    "page": page_number,
                    "headers": headers,
                    "rows": body,
                    "text": _table_text(title, headers, body),
                }
                tables.append(payload)
                bbox = getattr(table, "bbox", None)
                if bbox:
                    table_boxes.append(bbox)
                elements.append({
                    "type": "table",
                    "text": payload["text"],
                    "page": page_number,
                    "page_end": page_number,
                    "table_index": table_index,
                    "table_title": title,
                })
            blocks = page.get_text("dict").get("blocks") or []
            sizes = []
            for block in blocks:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines") or []:
                    for span in line.get("spans") or []:
                        if span.get("text", "").strip():
                            sizes.append(float(span.get("size") or 0))
            median = sorted(sizes)[len(sizes) // 2] if sizes else 11
            for block in blocks:
                if block.get("type") != 0:
                    continue
                bbox = block.get("bbox") or (0, 0, 0, 0)
                if _inside_any(bbox, table_boxes):
                    continue
                lines = []
                max_size = 0.0
                bold = False
                for line in block.get("lines") or []:
                    spans = line.get("spans") or []
                    text = "".join(span.get("text") or "" for span in spans).strip()
                    if not text:
                        continue
                    lines.append(text)
                    for span in spans:
                        max_size = max(max_size, float(span.get("size") or 0))
                        bold = bold or bool(span.get("flags", 0) & 2**4)
                text = " ".join(lines).strip()
                if not text:
                    continue
                heading = max_size >= median + 1.4 or (bold and len(text) < 90) or bool(HEADING_RE.match(text) and len(text) < 120)
                elements.append({
                    "type": "heading" if heading else "paragraph",
                    "text": text,
                    "page": page_number,
                    "page_end": page_number,
                    "font_size": max_size,
                })
        return {"page_count": doc.page_count, "elements": elements, "tables": tables}
    finally:
        doc.close()


def _inside_any(bbox, boxes) -> bool:
    x0, y0, x1, y1 = bbox[:4]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for box in boxes:
        bx0, by0, bx1, by1 = box[:4]
        if bx0 <= cx <= bx1 and by0 <= cy <= by1:
            return True
    return False


def _caption_near(page_text: str, table_index: int) -> str:
    match = re.search(rf"(Table\s+{table_index}[^\n]{{0,80}})", page_text, re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _table_text(title: str, headers: list[str], rows: list[list[str]]) -> str:
    lines = [title]
    if headers:
        lines.append(" | ".join(headers))
    for row in rows[:80]:
        lines.append(" | ".join(row))
    return "\n".join(lines)


def build_chunks(parsed: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return chunks, parts (chunk cards), and tables."""
    chunks: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []
    current_title = "Document"
    buffer: list[dict[str, Any]] = []

    def flush_part() -> None:
        nonlocal buffer
        if not buffer:
            return
        text = "\n".join(item["text"] for item in buffer).strip()
        if not text:
            buffer = []
            return
        page_start = min(item["page"] for item in buffer)
        page_end = max(item.get("page_end") or item["page"] for item in buffer)
        part_type = "table" if all(item["type"] == "table" for item in buffer) else (
            "dosing_table" if any(item["type"] == "table" for item in buffer) and re.search(r"dos|ige|weight|mg", text, re.I) else "text"
        )
        if any(item["type"] == "table" for item in buffer) and part_type == "text":
            part_type = "table"
        part_number = len(parts) + 1
        in_short = text.split(". ")[0][:240]
        part = {
            "part_number": part_number,
            "title": current_title,
            "page_start": page_start,
            "page_end": page_end,
            "part_type": part_type,
            "in_short": in_short,
            "text": text,
            "tables": [item.get("table_index") for item in buffer if item.get("table_index")],
        }
        parts.append(part)
        for piece in _split_text(text):
            chunks.append({
                "chunk_index": len(chunks),
                "text": piece,
                "page": page_start,
                "page_end": page_end,
                "section_title": current_title,
                "part_type": part_type,
                "part_number": part_number,
                "chunk_type": "table" if part_type in {"table", "dosing_table"} else "text",
            })
        buffer = []

    for element in parsed.get("elements") or []:
        if element["type"] == "heading":
            flush_part()
            current_title = element["text"][:180]
            buffer = [element]
            continue
        if element["type"] == "table":
            flush_part()
            current_title = element.get("table_title") or element["text"].splitlines()[0][:180]
            buffer = [element]
            flush_part()
            continue
        buffer.append(element)
        joined = "\n".join(item["text"] for item in buffer)
        if len(joined) >= MAX_CHUNK_CHARS:
            flush_part()
    flush_part()
    if not chunks:
        chunks.append({
            "chunk_index": 0, "text": " ", "page": 1, "page_end": 1,
            "section_title": "Document", "part_type": "text", "part_number": 1, "chunk_type": "text",
        })
        parts.append({
            "part_number": 1, "title": "Document", "page_start": 1, "page_end": 1,
            "part_type": "text", "in_short": "", "text": " ", "tables": [],
        })
    _link_parts(parts)
    return chunks, parts, parsed.get("tables") or []


def _split_text(text: str) -> list[str]:
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    pieces = []
    start = 0
    while start < len(text):
        end = min(len(text), start + MAX_CHUNK_CHARS)
        pieces.append(text[start:end].strip())
        start = end
    return [piece for piece in pieces if piece]


def _link_parts(parts: list[dict[str, Any]]) -> None:
    by_number = {part["part_number"]: part for part in parts}
    titles = [(part["part_number"], (part["title"] or "").lower()) for part in parts]
    for part in parts:
        refers: list[int] = []
        text = part["text"]
        for match in SEE_TABLE_RE.finditer(text):
            needle = f"table {match.group(1)}"
            for number, title in titles:
                if needle in title and number != part["part_number"]:
                    refers.append(number)
        for match in SEE_SECTION_RE.finditer(text):
            needle = match.group(1).strip().lower()
            for number, title in titles:
                if needle and needle in title and number != part["part_number"]:
                    refers.append(number)
        part["refers_to"] = sorted(set(refers))
    incoming: dict[int, list[int]] = {part["part_number"]: [] for part in parts}
    for part in parts:
        for target in part.get("refers_to") or []:
            incoming.setdefault(target, []).append(part["part_number"])
    for part in parts:
        part["referred_from"] = incoming.get(part["part_number"], [])
        part["link_count"] = len(part.get("refers_to") or []) + len(part.get("referred_from") or [])


def extract_meddra_mentions(text: str, limit: int = 40) -> list[dict[str, str]]:
    try:
        release = active_release()
    except LookupError:
        return []
    found = []
    seen = set()
    lowered = text.lower()
    rows = db.query(
        """
        SELECT term_code, term_name, term_level FROM term_index
        WHERE release_id = ? AND term_level = 'PT' AND length(term_name) >= 8
        """,
        (release["id"],),
    )
    for row in rows:
        name = row["term_name"]
        if name.lower() in lowered and name.lower() not in seen:
            seen.add(name.lower())
            found.append({"code": row["term_code"], "term": name, "level": row["term_level"]})
            if len(found) >= limit:
                break
    return found


def _is_pdf(row: Any) -> bool:
    name = str(row["filename"] or row["stored_path"] or "")
    return Path(name).suffix.lower() == ".pdf" or Path(str(row["stored_path"] or "")).suffix.lower() == ".pdf"


def _as_int(value: Any, default: int = 1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _parse_jsonish(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not value:
        return None
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return None
    return None


def map_genova_index(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert Genova RAG chunks, hierarchy, and TableRAG records into coding-agent rows."""
    raw_chunks = list(payload.get("chunks") or [])
    hierarchy = list(payload.get("hierarchy") or [])
    raw_tables = list(payload.get("tables") or [])

    tables: list[dict[str, Any]] = []
    table_by_id: dict[str, int] = {}
    for index, record in enumerate(raw_tables, start=1):
        table = record.get("table") if isinstance(record.get("table"), dict) else record
        headers = list(table.get("headers") or record.get("headers") or [])
        rows = list(table.get("rows") or record.get("rows") or [])
        title = str(
            record.get("caption")
            or table.get("caption")
            or table.get("table_title")
            or record.get("title")
            or f"Table {index}"
        )
        page = _as_int(record.get("page_start") or table.get("page") or table.get("page_start") or 1)
        tables.append({
            "table_index": index,
            "title": title,
            "page": page,
            "headers": headers,
            "rows": rows,
            "table_id": str(record.get("table_id") or table.get("table_id") or ""),
        })
        if tables[-1]["table_id"]:
            table_by_id[tables[-1]["table_id"]] = index

    chunks: list[dict[str, Any]] = []
    for index, chunk in enumerate(raw_chunks):
        page = _as_int(chunk.get("page_start") or chunk.get("page") or 1)
        page_end = _as_int(chunk.get("page_end") or page, page)
        chunk_type = str(chunk.get("chunk_type") or "text")
        section_title = str(chunk.get("section") or chunk.get("subsection") or chunk.get("section_path") or "Document")
        table_ids = _parse_jsonish(chunk.get("table_ids")) or []
        if chunk.get("table_id"):
            table_ids = list(table_ids) + [chunk.get("table_id")]
        chunks.append({
            "chunk_index": int(chunk.get("chunk_index") if chunk.get("chunk_index") is not None else index),
            "text": str(chunk.get("text") or chunk.get("content") or " "),
            "page": page,
            "page_end": page_end,
            "section_title": section_title[:240],
            "part_type": "table" if chunk_type == "table" else chunk_type,
            "part_number": 1,
            "chunk_type": "table" if chunk_type == "table" else "text",
            "section_id": str(chunk.get("section_id") or ""),
            "parent_section_id": str(chunk.get("parent_section_id") or ""),
            "table_indexes": [table_by_id[tid] for tid in table_ids if tid in table_by_id],
            "extraction_method": chunk.get("extraction_method"),
            "index_version": chunk.get("index_version") or payload.get("index_version"),
        })

    section_to_part: dict[str, int] = {}
    parts: list[dict[str, Any]] = []
    if hierarchy:
        for node in hierarchy:
            section_id = str(node.get("section_id") or "")
            matching = [chunk for chunk in chunks if chunk.get("section_id") == section_id]
            text = "\n\n".join(chunk["text"] for chunk in matching).strip() or str(node.get("summary") or node.get("title") or " ")
            page_start = _as_int(node.get("page_start") or (matching[0]["page"] if matching else 1))
            page_end = _as_int(node.get("page_end") or (matching[-1]["page_end"] if matching else page_start), page_start)
            node_tables = node.get("tables") or []
            table_indexes = []
            for item in node_tables:
                table_id = str((item or {}).get("table_id") or "")
                if table_id in table_by_id:
                    table_indexes.append(table_by_id[table_id])
            for chunk in matching:
                table_indexes.extend(chunk.get("table_indexes") or [])
            part_type = "table" if table_indexes or any(chunk["chunk_type"] == "table" for chunk in matching) else "text"
            part_number = len(parts) + 1
            if section_id:
                section_to_part[section_id] = part_number
            parts.append({
                "part_number": part_number,
                "title": str(node.get("title") or "Section")[:240],
                "page_start": page_start,
                "page_end": page_end,
                "part_type": part_type,
                "in_short": str(node.get("summary") or text.split(". ")[0])[:240],
                "text": text,
                "tables": sorted(set(table_indexes)),
                "section_id": section_id,
                "parent_section_id": str(node.get("parent_section_id") or ""),
            })
        for chunk in chunks:
            chunk["part_number"] = section_to_part.get(chunk.get("section_id") or "", 1)
    else:
        grouped: dict[str, list[dict[str, Any]]] = {}
        order: list[str] = []
        for chunk in chunks:
            key = chunk.get("section_id") or chunk.get("section_title") or f"chunk-{chunk['chunk_index']}"
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(chunk)
        for key in order:
            group = grouped[key]
            part_number = len(parts) + 1
            text = "\n\n".join(item["text"] for item in group)
            table_indexes = sorted({idx for item in group for idx in (item.get("table_indexes") or [])})
            parts.append({
                "part_number": part_number,
                "title": group[0]["section_title"],
                "page_start": min(item["page"] for item in group),
                "page_end": max(item["page_end"] for item in group),
                "part_type": "table" if table_indexes or any(item["chunk_type"] == "table" for item in group) else "text",
                "in_short": text.split(". ")[0][:240],
                "text": text,
                "tables": table_indexes,
                "section_id": group[0].get("section_id") or "",
                "parent_section_id": group[0].get("parent_section_id") or "",
            })
            for item in group:
                item["part_number"] = part_number

    _link_genova_parts(parts)
    if not chunks:
        chunks.append({
            "chunk_index": 0, "text": " ", "page": 1, "page_end": 1,
            "section_title": "Document", "part_type": "text", "part_number": 1, "chunk_type": "text",
        })
    if not parts:
        parts.append({
            "part_number": 1, "title": "Document", "page_start": 1, "page_end": 1,
            "part_type": "text", "in_short": "", "text": chunks[0]["text"], "tables": [],
            "refers_to": [], "referred_from": [],
        })
    return chunks, parts, tables


def _link_genova_parts(parts: list[dict[str, Any]]) -> None:
    by_section = {part.get("section_id"): part["part_number"] for part in parts if part.get("section_id")}
    titles = [(part["part_number"], (part["title"] or "").lower()) for part in parts]
    for part in parts:
        refers: list[int] = []
        parent = part.get("parent_section_id") or ""
        if parent and parent in by_section and by_section[parent] != part["part_number"]:
            refers.append(by_section[parent])
        for other in parts:
            if other.get("parent_section_id") == part.get("section_id") and other["part_number"] != part["part_number"]:
                refers.append(other["part_number"])
        text = part.get("text") or ""
        for match in SEE_TABLE_RE.finditer(text):
            needle = f"table {match.group(1)}"
            for number, title in titles:
                if needle in title and number != part["part_number"]:
                    refers.append(number)
        part["refers_to"] = sorted(set(refers))
    incoming: dict[int, list[int]] = {part["part_number"]: [] for part in parts}
    for part in parts:
        for target in part.get("refers_to") or []:
            incoming.setdefault(target, []).append(part["part_number"])
    for part in parts:
        part["referred_from"] = incoming.get(part["part_number"], [])
        part["link_count"] = len(part.get("refers_to") or []) + len(part.get("referred_from") or [])


def index_document(document_id: str) -> dict[str, Any]:
    row = db.query_one("SELECT * FROM knowledge_documents WHERE id = ?", (document_id,))
    if not row:
        raise LookupError("Document not found")
    path = Path(row["stored_path"])
    strategy = get_value("chunk_strategy")
    page_count = 1
    if _is_pdf(row):
        from app.meddra.genova_index import run_genova_document_index

        payload = run_genova_document_index(str(path), document_id, row["filename"])
        chunks, parts, tables = map_genova_index(payload)
        page_count = int(payload.get("page_count") or 1)
        strategy = payload.get("strategy") or "semantic_llm"
    else:
        parsed = extract_file(path, row["filename"])
        chunks, parts, tables = build_chunks(parsed)
        page_count = parsed.get("page_count") or 1
    mentions = extract_meddra_mentions("\n".join(part["text"] for part in parts))
    for part in parts:
        part["meddra_terms"] = [item for item in mentions if item["term"].lower() in part["text"].lower()][:8]

    db.execute("DELETE FROM knowledge_chunks WHERE document_id = ?", (document_id,))
    db.execute("DELETE FROM knowledge_parts WHERE document_id = ?", (document_id,))
    db.execute("DELETE FROM knowledge_tables WHERE document_id = ?", (document_id,))
    db.execute("DELETE FROM knowledge_fts WHERE document_id = ?", (document_id,))

    embedder = Embedder()
    vectors = embedder.embed_documents([chunk["text"] for chunk in chunks]) if chunks else []
    collection = _chroma()
    try:
        existing = collection.get(where={"document_id": document_id})
        if existing and existing.get("ids"):
            collection.delete(ids=existing["ids"])
    except Exception:
        logger.debug("No prior knowledge vectors for %s", document_id)

    ids = []
    metadatas = []
    documents = []
    embeddings = []
    for chunk, vector in zip(chunks, vectors):
        chunk_id = str(uuid.uuid4())
        meta = {
            "part_number": chunk["part_number"],
            "chunk_type": chunk["chunk_type"],
            "filename": row["filename"],
            "drug": row["drug"],
            "doc_type": row["doc_type"],
        }
        db.execute(
            """
            INSERT INTO knowledge_chunks(id, document_id, chunk_index, text, page, page_end, section_title, part_type, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chunk_id, document_id, chunk["chunk_index"], chunk["text"], chunk["page"], chunk["page_end"],
                chunk["section_title"], chunk["part_type"], json.dumps(meta),
            ),
        )
        db.execute(
            "INSERT INTO knowledge_fts(text, document_id, chunk_id) VALUES (?, ?, ?)",
            (chunk["text"], document_id, chunk_id),
        )
        ids.append(chunk_id)
        documents.append(chunk["text"])
        embeddings.append(vector)
        metadatas.append({
            "document_id": document_id,
            "chunk_index": chunk["chunk_index"],
            "page": int(chunk["page"] or 1),
            "chunk_type": chunk["chunk_type"],
            "filename": row["filename"],
            "drug": row["drug"] or "",
        })
    if ids:
        collection.add(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)

    link_count = 0
    for part in parts:
        db.execute(
            """
            INSERT INTO knowledge_parts(
                id, document_id, part_number, title, page_start, page_end, part_type, in_short, text,
                refers_to_json, referred_from_json, tables_json, meddra_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()), document_id, part["part_number"], part["title"], part["page_start"], part["page_end"],
                part["part_type"], part["in_short"], part["text"], json.dumps(part.get("refers_to") or []),
                json.dumps(part.get("referred_from") or []), json.dumps(part.get("tables") or []),
                json.dumps(part.get("meddra_terms") or []),
            ),
        )
        link_count += len(part.get("refers_to") or []) + len(part.get("referred_from") or [])
    for table in tables:
        db.execute(
            """
            INSERT INTO knowledge_tables(id, document_id, part_number, table_index, title, page, headers_json, rows_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()), document_id, None, table["table_index"], table.get("title"), table.get("page"),
                json.dumps(table.get("headers") or []), json.dumps(table.get("rows") or []),
            ),
        )

    db.execute(
        """
        UPDATE knowledge_documents
        SET status = 'completed', indexed_status = 'indexed', chunk_count = ?, chunk_card_count = ?,
            link_count = ?, page_count = ?, error_text = NULL, updated_at = datetime('now')
        WHERE id = ?
        """,
        (len(chunks), len(parts), link_count, page_count, document_id),
    )
    return {
        "chunk_count": len(chunks),
        "chunk_card_count": len(parts),
        "link_count": link_count,
        "page_count": page_count,
        "table_count": len(tables),
        "strategy": strategy,
        "genova_rag_strategy": _is_pdf(row),
    }


def delete_vectors(document_id: str) -> None:
    try:
        collection = _chroma()
        existing = collection.get(where={"document_id": document_id})
        if existing and existing.get("ids"):
            collection.delete(ids=existing["ids"])
    except Exception as exc:
        logger.warning("Could not delete knowledge vectors for %s: %s", document_id, exc)
