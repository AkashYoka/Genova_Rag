"""
FastAPI application entry point.
Mounts all routes, configures CORS, and serves the Next.js frontend build.
"""
import os
import uuid
import signal
import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from app.security import verify_secure_sandbox_path
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from app.config import get_settings
from app.exceptions import AppException
from app.rate_limit import limiter
from app.database import init_db, get_db
from app.observability import setup_prometheus_metrics, setup_logging, StructuredLoggingMiddleware
from app.rag.vectordb.vectorstore import chroma_heartbeat, get_chroma_client
from app.scheduler import start_scheduler, stop_scheduler
from app.routes.profile import router as profile_router
from app.routes.health import router as health_router
from app.routes.notes import router as notes_router
from app.routes.drive import router as drive_router
from app.routes.cloud_sources import router as cloud_sources_router
from app.routes.dropbox import (
    auth_callback_router as dropbox_auth_router,
    dropbox_callback,
    router as dropbox_router,
)

# Configure logging using loguru structured JSON logging
setup_logging()
from loguru import logger


settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup/shutdown lifecycle."""
    # ── Startup ──────────────────────────────────────
    app.state.is_shutting_down = False
    logger.info("Starting {}", settings.APP_NAME)

    # Validate production settings
    try:
        settings.validate_production()
    except ValueError as e:
        logger.error("Configuration error: {}", e)
        raise

    # Create tables
    init_db()
    logger.info("Database initialized")

    # Ensure upload directory exists
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)

    # Log S3 configuration (never logs credentials)
    try:
        from app.services import s3_storage

        s3_storage.validate_configuration(probe=False)
    except Exception as e:
        logger.warning("S3 configuration check failed: {}", e)

    warmed: list[str] = []

    # Pre-load embedding model (warm up)
    try:
        from app.rag.embeddings.embeddings import get_embedding_model
        get_embedding_model()
        warmed.append("embeddings")
    except Exception as e:
        logger.warning("Failed to pre-load embedding model: {}", e)

    # Warm cold-path ask latency (Chroma open, first embed round-trip, Bedrock
    # rerank client). Without this, the first whole-corpus ask can spend
    # 60s+ on PersistentClient + 10s+ embeds + 15s+ rerank init.
    # Import numpy on the main thread first — hybrid retrieve runs Chroma in a
    # worker thread, and concurrent first-time numpy imports race into
    # `numpy._typing` circular-import failures (vector path then returns []).
    try:
        import numpy  # noqa: F401
        from numpy.typing import NDArray  # noqa: F401

        warmed.append("numpy")
    except Exception as e:
        logger.warning("NumPy warm-up failed: {}", e)

    try:
        from app.rag.vectordb.vectorstore import get_chroma_client

        get_chroma_client()
        warmed.append("chroma")
        try:
            from app.services.chroma_rebuild import requeue_documents_after_chroma_rebuild

            rebuilt = requeue_documents_after_chroma_rebuild()
            if rebuilt:
                logger.error(
                    "Chroma index was corrupt; requeued {} documents for re-ingest",
                    rebuilt,
                )
        except Exception as rebuild_exc:
            logger.warning("Chroma rebuild requeue skipped: {}", rebuild_exc)
    except Exception as e:
        logger.warning("Chroma warm-up failed: {}", e)

    try:
        from app.rag.embeddings.embeddings import embed_query

        embed_query("warmup")
        warmed.append("embed-query")
    except Exception as e:
        logger.warning("Embedding warm-up failed: {}", e)

    if getattr(settings, "RERANKER_ENABLED", False):
        try:
            from app.rag.retrieval.reranker import get_reranker

            reranker = get_reranker()
            if reranker is not None:
                reranker._get_client()
                warmed.append("reranker")
        except Exception as e:
            logger.warning("Reranker warm-up failed: {}", e)

    # Prime SQLAlchemy/SQLite so first soft-delete / hydrate query is not cold.
    try:
        from sqlalchemy import text

        from app.database import SessionLocal

        db = SessionLocal()
        try:
            db.execute(text("SELECT 1"))
        finally:
            db.close()
        warmed.append("db")
    except Exception as e:
        logger.warning("Database warm-up failed: {}", e)

    try:
        from app.meddra.startup import startup_meddra

        startup_meddra()
        warmed.append("meddra")
    except Exception as e:
        logger.warning("MedDRA startup failed: {}", e)

    if warmed:
        logger.info("Warm-up complete ({})", ", ".join(warmed))
    logger.info("Application ready")

    yield

    # ── Graceful Shutdown ────────────────────────────
    logger.info("Shutdown signal received — draining in-flight requests")
    app.state.is_shutting_down = True
    # Give in-flight requests a short window to complete
    await asyncio.sleep(5)
    stop_scheduler()
    logger.info("Shutdown complete")


# ── Create App ───────────────────────────────────────
_disable_docs = settings.ENVIRONMENT == "production"
app = FastAPI(
    title=settings.APP_NAME,
    description="Enterprise Agentic RAG System — Upload PDFs and chat with AI",
    version="2.0.0",
    lifespan=lifespan,
    docs_url=None if _disable_docs else "/docs",
    redoc_url=None if _disable_docs else "/redoc",
    openapi_url=None if _disable_docs else "/openapi.json",
)

app.state.limiter = limiter


# ── Request ID Middleware ─────────────────────────────
@app.middleware("http")
async def add_request_id(request: Request, call_next):
    # Prefer the full UUID already set by StructuredLoggingMiddleware so chat
    # traces and X-Request-ID stay aligned. Fall back to a new UUID only when
    # middleware did not run (e.g. some TestClient edge paths).
    existing = getattr(request.state, "request_id", None)
    incoming = request.headers.get("X-Request-ID")
    if existing:
        request_id = str(existing)
    elif incoming:
        request_id = str(incoming)
    else:
        request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


# ── Global Exception Handlers ─────────────────────────
@app.exception_handler(AppException)
async def app_exception_handler(request: Request, exc: AppException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
                "request_id": getattr(request.state, "request_id", None),
            }
        },
    )


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={
            "error": {
                "code": "RATE_LIMIT_EXCEEDED",
                "message": "Rate limit exceeded. Please try again later.",
                "details": {},
                "request_id": getattr(request.state, "request_id", None),
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    details = [
        {"field": " -> ".join(str(p) for p in e.get("loc", [])), "message": e.get("msg", "")}
        for e in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "Request validation failed",
                "details": {"errors": details},
                "request_id": getattr(request.state, "request_id", None),
            }
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception: {}", exc)
    if settings.DEBUG:
        raise
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "INTERNAL_ERROR",
                "message": "An unexpected error occurred",
                "details": {},
                "request_id": getattr(request.state, "request_id", None),
            }
        },
    )


app.add_middleware(SlowAPIMiddleware)

# ── CORS (allow frontend dev server) ─────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "Accept",
        "Origin",
        "X-Request-ID",
        "X-Requested-With",
        "X-CSRF-Token",
    ],
    expose_headers=[
        "Content-Disposition",
        "X-Request-ID",
        "X-Cloud-Filename",
        "X-Cloud-Size",
        "X-Cloud-Pages",
        "X-Cloud-Modified",
    ],
)
logger.debug("CORS origins: {}", settings.cors_origins)


@app.middleware("http")
async def csrf_protect(request: Request, call_next):
    """Enforce double-submit CSRF for cookie-authenticated mutating requests."""
    if settings.AUTH_COOKIE_CSRF:
        from fastapi import HTTPException as FastAPIHTTPException
        from app.security.csrf import ensure_csrf

        try:
            ensure_csrf(request)
        except FastAPIHTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "error": {
                        "code": "CSRF_FAILED",
                        "message": exc.detail,
                        "details": {},
                        "request_id": getattr(request.state, "request_id", None),
                    }
                },
            )
    return await call_next(request)

# Host-header hardening (imported TrustedHostMiddleware was previously unused).
# testserver is required for Starlette/FastAPI TestClient.
_trusted = list(settings.trusted_hosts)
if "testserver" not in _trusted:
    _trusted.append("testserver")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=_trusted)
logger.debug("Trusted hosts: {}", _trusted)

# Security Headers Middleware
class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add security-critical HTTP headers to every API response."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Strict-Transport-Security"] = (
            "max-age=31536000; includeSubDomains"
        )
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'wasm-unsafe-eval'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: https:; "
            "font-src 'self' https:; "
            "connect-src 'self' https:;"
        )
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=()"
        )
        return response

app.add_middleware(SecurityHeadersMiddleware)


# Request Body Size Limit Middleware
_MAX_BODY_BYTES = settings.MAX_REQUEST_BODY_SIZE_MB * 1024 * 1024


@app.middleware("http")
async def limit_request_body_size(request: Request, call_next):
    content_type = request.headers.get("content-type", "")
    if (
        request.method in ("POST", "PUT", "PATCH")
        and "multipart/form-data" not in content_type
    ):
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > _MAX_BODY_BYTES:
            return JSONResponse(
                status_code=413,
                content={
                    "error": {
                        "code": "REQUEST_TOO_LARGE",
                        "message": f"Request body exceeds the {settings.MAX_REQUEST_BODY_SIZE_MB}MB limit",
                        "details": {},
                    }
                },
            )
    return await call_next(request)


# Add structured logging middleware as the outermost middleware
app.add_middleware(StructuredLoggingMiddleware)

# ── Mount API Routes ─────────────────────────────────
from app.routes.auth import router as auth_router
from app.routes.documents import router as documents_router
from app.routes.document_security import router as document_security_router
from app.routes.document_hierarchy import router as document_hierarchy_router
from app.routes.chat import router as chat_router
from app.routes.admin import router as admin_router
from app.routes.ai_traces import router as ai_traces_router
from app.routes.workspaces import router as workspaces_router
from app.routes.usage import router as usage_router
from app.routes.prompts import router as prompts_router
from app.routes.meddra import router as meddra_router

app.include_router(auth_router, prefix="/api/v1")
app.include_router(documents_router, prefix="/api/v1")
app.include_router(document_security_router, prefix="/api/v1")
app.include_router(document_hierarchy_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(admin_router, prefix="/api/v1")
app.include_router(ai_traces_router, prefix="/api/v1")
app.include_router(prompts_router, prefix="/api/v1")
app.include_router(workspaces_router, prefix="/api/v1")
app.include_router(health_router, prefix="/api/v1")
app.include_router(notes_router, prefix="/api/v1")
app.include_router(drive_router, prefix="/api/v1")
app.include_router(cloud_sources_router, prefix="/api/v1")
app.include_router(dropbox_router, prefix="/api/v1")
app.include_router(dropbox_auth_router, prefix="/api/v1")
# DROPBOX_REDIRECT_URI in existing deployments points at /api/dropbox/callback.
app.add_api_route(
    "/api/dropbox/callback",
    dropbox_callback,
    methods=["GET"],
    include_in_schema=False,
)
app.include_router(usage_router, prefix="/api/v1")
app.include_router(meddra_router, prefix="/api/v1")
# Aliases so Drupal and clients can call /meddra or /api/meddra.
app.include_router(meddra_router, prefix="", include_in_schema=False)
app.include_router(meddra_router, prefix="/api", include_in_schema=False)

setup_prometheus_metrics(app)


@app.middleware("http")
async def protect_metrics_endpoint(request: Request, call_next):
    """Require METRICS_ACCESS_TOKEN for /metrics when running in production."""
    if request.url.path == "/metrics" and settings.ENVIRONMENT == "production":
        expected = (settings.METRICS_ACCESS_TOKEN or "").strip()
        if not expected:
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        auth = request.headers.get("authorization", "")
        provided = ""
        if auth.lower().startswith("bearer "):
            provided = auth.split(" ", 1)[1].strip()
        else:
            provided = request.headers.get("x-metrics-token", "").strip()
        if provided != expected:
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
    return await call_next(request)


# ── Health Check ─────────────────────────────────────
@app.get("/api/health")
def health_check():
    # Return 503 during graceful shutdown so load balancers stop routing
    if getattr(app.state, "is_shutting_down", False):
        return JSONResponse(
            status_code=503,
            content={"status": "shutting_down", "app": settings.APP_NAME},
        )
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": "2.0.0",
    }

@app.get('/health')
def db_health():
    db_status = "down"
    chroma_status = "down"

    # --- DB check ---
    try:
        db = next(get_db())
        db.execute(select(1))
        db_status = "up"
    except SQLAlchemyError:
        db_status = "down"
    except Exception:
        db_status = "down"

    # --- Chroma check ---
    try:
        chroma_heartbeat()
        chroma_status = "up"
    except Exception:
        chroma_status = "down"

    if db_status == "up" and chroma_status == "up":
        overall_status = "healthy"
    elif db_status == "down" and chroma_status == "down":
        overall_status = "unhealthy"
    else:
        overall_status = "degraded"

    return {
        "status": overall_status,
        "chroma": chroma_status,
        "db": db_status
    }

# ── API Root ──────────────────────────────────────────
# Frontend is hosted separately on Vercel/Netlify.
# This backend serves only the API.
@app.get("/")
def root():
    return {
        "message": f"Welcome to {settings.APP_NAME} API",
        "docs": "/docs",
        "health": "/api/health",
    }

app.include_router(profile_router)
