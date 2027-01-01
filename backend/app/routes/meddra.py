"""MedDRA coding, mapping, case assessment, and Drupal-compatible browse APIs."""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from pathlib import Path
from time import time
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from app.auth import get_current_admin, get_current_user
from app.meddra import access, cases, knowledge, mapping_jobs, mapping_traces, meddra_tree, platform_traces, rag_settings
from app.meddra.aws_iam import iam_status
from app.meddra.coding import analyze_narrative, get_session, validate_code
from app.meddra.config import get_settings
from app.meddra.drupal_compat import (
    autocomplete,
    drupal_hlgt_by_soc,
    drupal_hlt_by_hlgt,
    drupal_llt_by_pt,
    drupal_lookup_llt,
    drupal_lookup_pt,
    drupal_pt_by_hlt,
    drupal_soc_list,
    hierarchy_search,
)
from app.meddra.embeddings import resolve_provider
from app.meddra.hierarchy import (
    active_release,
    children,
    hierarchy_for_code,
    list_releases,
    related_terms,
    soc_list,
    term_details,
)
from app.meddra.identity import as_meddra_user
from app.meddra.knowledge_ingest import document_key
from app.meddra.llm import resolve_llm
from app.meddra.logging_setup import request_id_var
from app.meddra.mapping import mapping_release
from app.meddra.mapping_excel import export_workbook, read_workbook
from app.meddra.mapping_runtime import MappingError
from app.meddra.rag_settings import get_value
from app.meddra.retrieval import hybrid_search
from app.meddra.review import apply_review, coding_history
from app.meddra.schemas import AnalyzeRequest, ReviewRequest, SearchRequest, ValidateRequest
from app.meddra.upload_ingest import ingest_status, run_ingest, save_uploads
from app.meddra.ingest import IngestError
from app.meddra.meddra_parser import MedDRAParseError
from app.models import User

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/meddra", tags=["MedDRA"])
_hits: dict[str, deque] = defaultdict(deque)


class MappingRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    use_ai: bool = True
    debug: bool = False

    @field_validator("text")
    @classmethod
    def nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter a medical term or case narrative.")
        return value


class AssessRequest(BaseModel):
    narrative: str = Field(min_length=1, max_length=20000)
    debug: bool = False


class SettingsPayload(BaseModel):
    values: dict


class GrantPayload(BaseModel):
    scope_type: str
    scope_value: str = ""
    roles: list[str]
    operations: list[str]


def _rate_limit(request: Request) -> None:
    settings = get_settings()
    key = request.client.host if request.client else "unknown"
    now = time()
    bucket = _hits[key]
    while bucket and now - bucket[0] > 60:
        bucket.popleft()
    if len(bucket) >= settings.RATE_LIMIT_PER_MINUTE:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    bucket.append(now)


def _release_id(version: str | None) -> int:
    try:
        return int(active_release(version)["id"])
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _http(exc: Exception) -> HTTPException:
    if isinstance(exc, LookupError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, MappingError):
        status = 503 if exc.code in {"busy", "release_missing"} else 422
        if exc.code == "timeout":
            status = 504
        return HTTPException(status_code=status, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


def _user(user: User) -> dict[str, Any]:
    return as_meddra_user(user)


@router.get("/health")
def health():
    release = None
    try:
        current = active_release()
        release = {
            "version": current["version"],
            "language": current["language"],
            "imported_at": current["imported_at"],
        }
    except LookupError:
        release = None
    return {
        "status": "ok" if release else "needs_ingest",
        "release": release,
        "embedding_provider": resolve_provider(),
        "llm_provider": resolve_llm(),
        "aws": iam_status(),
    }


# ── Drupal-compatible browse (shared with genova_meddra) ──

@router.get("/search")
def drupal_search(
    term: str = Query(default="", max_length=300),
    limit: int = Query(default=15, ge=1, le=50),
    current_only: bool = Query(default=True),
    user: User = Depends(get_current_user),
):
    _ = user
    try:
        return autocomplete(term, limit=limit, current_only=current_only)
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/hierarchy/search")
def drupal_hierarchy_search(
    term: str = Query(default="", max_length=300),
    limit: int = Query(default=30, ge=1, le=50),
    user: User = Depends(get_current_user),
):
    _ = user
    try:
        return hierarchy_search(term, limit=limit)
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/hierarchy/soc")
def drupal_hierarchy_soc(user: User = Depends(get_current_user)):
    _ = user
    try:
        return drupal_soc_list()
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/hierarchy/hlgt/{soc_code}")
def drupal_hierarchy_hlgt(soc_code: int, user: User = Depends(get_current_user)):
    _ = user
    try:
        return drupal_hlgt_by_soc(soc_code)
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/hierarchy/hlt/{hlgt_code}")
def drupal_hierarchy_hlt(hlgt_code: int, user: User = Depends(get_current_user)):
    _ = user
    try:
        return drupal_hlt_by_hlgt(hlgt_code)
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/hierarchy/pt/{hlt_code}")
def drupal_hierarchy_pt(hlt_code: int, user: User = Depends(get_current_user)):
    _ = user
    try:
        return drupal_pt_by_hlt(hlt_code)
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/hierarchy/llt/{pt_code}")
def drupal_hierarchy_llt(pt_code: int, user: User = Depends(get_current_user)):
    _ = user
    try:
        return drupal_llt_by_pt(pt_code)
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/lookup/pt/{pt_code}")
def drupal_lookup_pt_route(pt_code: int, user: User = Depends(get_current_user)):
    _ = user
    try:
        row = drupal_lookup_pt(pt_code)
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not row:
        raise HTTPException(status_code=404, detail="PT not found")
    return row


@router.get("/lookup/llt/{llt_code}")
def drupal_lookup_llt_route(llt_code: int, user: User = Depends(get_current_user)):
    _ = user
    try:
        row = drupal_lookup_llt(llt_code)
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not row:
        raise HTTPException(status_code=404, detail="LLT not found")
    return row


# ── Coding ──

@router.post("/coding/analyze")
def analyze(payload: AnalyzeRequest, request: Request, user: User = Depends(get_current_user)):
    _rate_limit(request)
    ident = _user(user)
    logger.info("meddra.analyze user=%s chars=%s", ident["username"], len(payload.narrative))
    try:
        return analyze_narrative(payload.narrative, ident.get("id"), payload.release, payload.limit)
    except MappingError as exc:
        raise _http(exc) from exc
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/coding/search")
def search(payload: SearchRequest, request: Request, user: User = Depends(get_current_user)):
    _rate_limit(request)
    _ = user
    results = hybrid_search(
        payload.query,
        _release_id(payload.release),
        levels=payload.levels,
        limit=payload.limit,
        include_non_current=payload.include_non_current,
    )
    return {"query": payload.query, "count": len(results), "results": results}


@router.get("/releases")
def releases(user: User = Depends(get_current_user)):
    _ = user
    return {"releases": list_releases()}


@router.get("/term/{code}")
def get_term(code: str, release: str | None = None, user: User = Depends(get_current_user)):
    _ = user
    if not code.isdigit():
        raise HTTPException(status_code=422, detail="code must be numeric")
    try:
        return term_details(code, _release_id(release))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/hierarchy/{code}")
def get_hierarchy(code: str, release: str | None = None, user: User = Depends(get_current_user)):
    _ = user
    try:
        return hierarchy_for_code(code, _release_id(release))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/children/{code}")
def get_children(
    code: str,
    release: str | None = None,
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(get_current_user),
):
    _ = user
    try:
        if code.upper() == "ROOT":
            return {"parent": None, "child_level": "SOC", "total": 27, "results": soc_list(_release_id(release))}
        return children(code, _release_id(release), limit=limit, offset=offset)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/socs")
def get_socs(release: str | None = None, user: User = Depends(get_current_user)):
    _ = user
    return {"results": soc_list(_release_id(release))}


@router.get("/related/{code}")
def get_related(code: str, release: str | None = None, user: User = Depends(get_current_user)):
    _ = user
    try:
        return related_terms(code, _release_id(release))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/coding/validate")
def validate(payload: ValidateRequest, user: User = Depends(get_current_user)):
    _ = user
    return validate_code(payload.code, _release_id(payload.release), payload.narrative)


def _require_session_owner(session_id: str, user: User) -> None:
    from app.meddra import db

    session = db.query_one("SELECT user_id FROM coding_sessions WHERE id = ?", (session_id,))
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    ident = _user(user)
    if ident["role"] == "admin":
        return
    if session["user_id"] not in (None, ident["id"]):
        raise HTTPException(status_code=404, detail="Session not found")


@router.post("/coding/review")
def review(payload: ReviewRequest, user: User = Depends(get_current_user)):
    _require_session_owner(payload.session_id, user)
    try:
        return apply_review(
            session_id=payload.session_id,
            action=payload.action,
            reviewer=user.username,
            candidate_id=payload.candidate_id,
            selected_code=payload.selected_code,
            correction_code=payload.correction_code,
            notes=payload.notes,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/coding/history")
def history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(get_current_user),
):
    return coding_history(_user(user).get("id") or None, limit=limit, offset=offset)


@router.get("/coding/sessions/{session_id}")
def session_detail(session_id: str, user: User = Depends(get_current_user)):
    _require_session_owner(session_id, user)
    payload = get_session(session_id)
    if not payload:
        raise HTTPException(status_code=404, detail="Session not found")
    return payload


# ── Mapping ──

@router.get("/coding/mapping/config")
def mapping_config(user: User = Depends(get_current_user)):
    _ = user
    s = get_settings()
    return {
        "version": "29.0",
        "job_timeout_seconds": s.MAPPING_JOB_TIMEOUT_SECONDS,
        "excel_timeout_seconds": s.MAPPING_EXCEL_TIMEOUT_SECONDS,
        "excel_max_bytes": s.MAPPING_EXCEL_MAX_BYTES,
        "excel_max_rows": s.MAPPING_EXCEL_MAX_ROWS,
        "max_terms": s.MAPPING_MAX_TERMS,
    }


@router.post("/coding/mapping/jobs", status_code=202)
def create_mapping(payload: MappingRequest, request: Request, user: User = Depends(get_current_user)):
    _rate_limit(request)
    try:
        mapping_release()
        return mapping_jobs.submit(
            [{"id": 0, "row": None, "text": payload.text}],
            _user(user).get("id"), request_id_var.get(), payload.use_ai, payload.debug,
        )
    except MappingError as exc:
        raise _http(exc) from exc


@router.post("/coding/mapping/excel", status_code=202)
async def create_excel_mapping(
    request: Request,
    file: UploadFile = File(...),
    use_ai: bool = Form(default=True),
    debug: bool = Form(default=False),
    user: User = Depends(get_current_user),
):
    _rate_limit(request)
    ident = _user(user)
    try:
        limit = get_settings().MAPPING_EXCEL_MAX_BYTES
        content = await file.read(limit + 1)
        if len(content) > limit:
            raise HTTPException(status_code=413, detail="The uploaded workbook exceeds the file size limit.")
        rows = await run_in_threadpool(read_workbook, file.filename or "", content)
        mapping_release()
        return await run_in_threadpool(
            mapping_jobs.submit, rows, ident.get("id"), request_id_var.get(),
            use_ai, debug, "excel", file.filename,
        )
    except MappingError as exc:
        raise _http(exc) from exc
    finally:
        await file.close()


@router.get("/coding/mapping/jobs/{job_id}")
def mapping_job(job_id: str, user: User = Depends(get_current_user)):
    ident = _user(user)
    try:
        job = mapping_jobs.get_job(job_id, ident.get("id"), include_result=False)
        if job["status"] == "completed":
            return mapping_jobs.get_job(job_id, ident.get("id"), include_result=True)
        job["result"] = None
        return job
    except LookupError as exc:
        raise _http(exc) from exc


@router.post("/coding/mapping/jobs/{job_id}/cancel")
def cancel_mapping(job_id: str, user: User = Depends(get_current_user)):
    try:
        return mapping_jobs.cancel(job_id, _user(user).get("id"))
    except LookupError as exc:
        raise _http(exc) from exc


@router.post("/coding/mapping/jobs/{job_id}/retry", status_code=202)
def retry_mapping(job_id: str, request: Request, user: User = Depends(get_current_user)):
    _rate_limit(request)
    try:
        return mapping_jobs.retry(job_id, _user(user).get("id"), request_id_var.get())
    except (LookupError, MappingError) as exc:
        raise _http(exc) from exc


@router.get("/coding/mapping/traces")
def mapping_trace_list(
    q: str = Query(default="", max_length=300),
    status: Literal["queued", "running", "completed", "failed", "cancelled"] | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(get_current_user),
):
    return mapping_traces.list_traces(_user(user).get("id"), q=q, status=status or "", limit=limit, offset=offset)


@router.get("/coding/mapping/jobs/{job_id}/trace")
def mapping_trace(job_id: str, user: User = Depends(get_current_user)):
    try:
        return mapping_traces.get_trace(job_id, _user(user).get("id"))
    except LookupError as exc:
        raise _http(exc) from exc


@router.get("/coding/mapping/jobs/{job_id}/debug")
def mapping_debug(job_id: str, user: User = Depends(get_current_user)):
    try:
        return mapping_jobs.debug_trace(job_id, _user(user).get("id"))
    except LookupError as exc:
        raise _http(exc) from exc


@router.get("/coding/mapping/jobs/{job_id}/export")
def export_mapping(job_id: str, user: User = Depends(get_current_user)):
    ident = _user(user)
    try:
        job = mapping_jobs.get_job(job_id, ident.get("id"))
    except LookupError as exc:
        raise _http(exc) from exc
    if job["status"] != "completed" or not job.get("result"):
        raise HTTPException(status_code=409, detail="The mapping has not completed.")
    content = export_workbook(job["result"])
    return Response(
        content=content,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="meddra-29.0-mapping-{job_id[:8]}.xlsx"'},
    )


TreeLevel = Literal["SOC", "HLGT", "HLT", "PT", "LLT", "SMQ"]


@router.get("/tree/search")
def tree_search(
    q: str = Query(min_length=1, max_length=300),
    level: TreeLevel | None = None,
    limit: int = Query(default=40, ge=1, le=100),
    user: User = Depends(get_current_user),
):
    _ = user
    return meddra_tree.search(q, _release_id(None), level, limit)


@router.get("/tree/children/{code}")
def tree_children(
    code: str,
    level: TreeLevel = "SOC",
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    soc: str | None = None,
    hlgt: str | None = None,
    user: User = Depends(get_current_user),
):
    _ = user
    try:
        return meddra_tree.children(code, level, _release_id(None), limit, offset, soc, hlgt)
    except LookupError as exc:
        raise _http(exc) from exc


@router.get("/tree/details/{code}")
def tree_details(code: str, level: TreeLevel, user: User = Depends(get_current_user)):
    _ = user
    try:
        return meddra_tree.details(code, level, _release_id(None))
    except LookupError as exc:
        raise _http(exc) from exc


# ── Case assessment and knowledge documents ──

@router.get("/knowledge/documents")
def list_knowledge(q: str = "", user: User = Depends(get_current_user)):
    access.require(_user(user), "view")
    return knowledge.list_documents(q)


@router.post("/knowledge/documents")
async def upload_knowledge(
    file: UploadFile = File(...),
    category: str = Form(""),
    doc_type: str = Form(""),
    company: str = Form(""),
    drug: str = Form("all"),
    scope: str = Form(""),
    change_summary: str = Form(""),
    user: User = Depends(get_current_user),
):
    ident = _user(user)
    access.require(ident, "upload")
    data = await file.read()
    try:
        return knowledge.save_upload(
            filename=file.filename or "document.bin",
            data=data,
            category=category or str(get_value("default_document_category")),
            doc_type=doc_type or str(get_value("default_document_type")),
            company=company,
            drug=drug or "all",
            scope=scope or str(get_value("default_scope")),
            change_summary=change_summary,
            actor=ident["username"],
            user_id=ident.get("id"),
        )
    except Exception as exc:
        raise _http(exc) from exc


@router.get("/knowledge/documents/{document_id}")
def knowledge_detail(document_id: str, user: User = Depends(get_current_user)):
    try:
        doc = knowledge.get_document(document_id)
        access.require(_user(user), "view", doc)
        return doc
    except Exception as exc:
        raise _http(exc) from exc


@router.get("/knowledge/documents/{document_id}/versions")
def knowledge_versions(document_id: str, user: User = Depends(get_current_user)):
    try:
        doc = knowledge.get_document(document_id)
        access.require(_user(user), "view", doc)
        return {"items": knowledge.versions(document_id)}
    except Exception as exc:
        raise _http(exc) from exc


@router.get("/knowledge/documents/{document_id}/audit")
def knowledge_audit(document_id: str, user: User = Depends(get_current_user)):
    try:
        doc = knowledge.get_document(document_id)
        access.require(_user(user), "view", doc)
        return {"items": knowledge.audit_log(document_id)}
    except Exception as exc:
        raise _http(exc) from exc


@router.get("/knowledge/documents/{document_id}/preview")
def knowledge_preview(document_id: str, user: User = Depends(get_current_user)):
    try:
        doc = knowledge.get_document(document_id)
        access.require(_user(user), "view", doc)
        return knowledge.preview(document_id)
    except Exception as exc:
        raise _http(exc) from exc


@router.get("/knowledge/documents/{document_id}/download")
def knowledge_download(document_id: str, user: User = Depends(get_current_user)):
    try:
        doc = knowledge.get_document(document_id)
        access.require(_user(user), "view", doc)
        path = Path(doc["stored_path"])
        if not path.exists():
            raise LookupError("Stored file is missing")
        return FileResponse(path, filename=doc["filename"])
    except Exception as exc:
        raise _http(exc) from exc


@router.get("/knowledge/documents/{document_id}/index-map")
def knowledge_index_map(document_id: str, q: str = "", user: User = Depends(get_current_user)):
    try:
        doc = knowledge.get_document(document_id)
        access.require(_user(user), "view", doc)
        return knowledge.index_map(document_id, q)
    except Exception as exc:
        raise _http(exc) from exc


@router.post("/knowledge/documents/{document_id}/reindex")
def knowledge_reindex(document_id: str, user: User = Depends(get_current_user)):
    ident = _user(user)
    try:
        doc = knowledge.get_document(document_id)
        access.require(ident, "manage_versions", doc)
        return knowledge.reindex(document_id, actor=ident["username"], user_id=ident.get("id"))
    except Exception as exc:
        raise _http(exc) from exc


@router.delete("/knowledge/documents/{document_id}")
def knowledge_delete(document_id: str, user: User = Depends(get_current_user)):
    ident = _user(user)
    try:
        doc = knowledge.get_document(document_id)
        access.require(ident, "delete", doc)
        knowledge.delete_document(document_id, ident["username"])
        return {"ok": True}
    except Exception as exc:
        raise _http(exc) from exc


@router.get("/knowledge/document-key")
def preview_key(
    category: str,
    doc_type: str,
    company: str = "",
    drug: str = "all",
    scope: str = "common",
    user: User = Depends(get_current_user),
):
    _ = user
    return {"document_key": document_key(category, doc_type, company, drug, scope)}


@router.post("/cases/assess")
def assess(payload: AssessRequest, user: User = Depends(get_current_user)):
    try:
        return cases.assess_case(payload.narrative, debug=payload.debug, user=_user(user))
    except Exception as exc:
        raise _http(exc) from exc


@router.get("/cases/{case_id}")
def read_case(case_id: str, user: User = Depends(get_current_user)):
    try:
        return cases.get_case(case_id, _user(user))
    except Exception as exc:
        raise _http(exc) from exc


@router.get("/admin/ingest")
def admin_ingest_status(user: User = Depends(get_current_admin)):
    _ = user
    return ingest_status()


@router.post("/admin/ingest")
async def admin_ingest(
    archive: UploadFile | None = File(default=None),
    files: list[UploadFile] | None = File(default=None),
    embed: bool = Form(default=True),
    user: User = Depends(get_current_admin),
):
    _ = user
    archive_bytes = None
    archive_name = None
    saved_files: list[tuple[str, bytes]] = []
    try:
        if archive is not None and archive.filename:
            archive_name = archive.filename
            archive_bytes = await archive.read()
        for item in files or []:
            if item.filename:
                saved_files.append((item.filename, await item.read()))
        source = save_uploads(archive_name, archive_bytes, saved_files)
        report = await run_in_threadpool(run_ingest, source, embed)
        return report
    except (MedDRAParseError, IngestError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("MedDRA upload ingest failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if archive is not None:
            await archive.close()
        for item in files or []:
            await item.close()


@router.get("/admin/settings")
def admin_settings(user: User = Depends(get_current_admin)):
    _ = user
    return rag_settings.get_all()


@router.put("/admin/settings")
def save_admin_settings(payload: SettingsPayload, user: User = Depends(get_current_admin)):
    return rag_settings.update(payload.values, user.username)


@router.get("/admin/access")
def admin_access(user: User = Depends(get_current_admin)):
    _ = user
    return {"items": access.list_grants()}


@router.post("/admin/access")
def add_access(payload: GrantPayload, user: User = Depends(get_current_admin)):
    try:
        return access.add_grant(payload.scope_type, payload.scope_value, payload.roles, payload.operations, user.username)
    except Exception as exc:
        raise _http(exc) from exc


@router.delete("/admin/access/{grant_id}")
def delete_access(grant_id: str, user: User = Depends(get_current_admin)):
    _ = user
    access.delete_grant(grant_id)
    return {"ok": True}


@router.get("/traces")
def list_traces(
    q: str = "",
    trace_type: str = Query("", alias="type"),
    limit: int = 50,
    offset: int = 0,
    user: User = Depends(get_current_user),
):
    return platform_traces.list_traces(_user(user), q=q, trace_type=trace_type, limit=limit, offset=offset)


@router.get("/traces/{trace_id}")
def read_trace(trace_id: str, user: User = Depends(get_current_user)):
    try:
        return platform_traces.get_trace(trace_id, _user(user))
    except Exception as exc:
        raise _http(exc) from exc
