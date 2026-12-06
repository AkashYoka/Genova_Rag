#!/usr/bin/env python3
"""API battery runner — create chat sessions + ask questions without clicking the UI.

Examples
--------
  # Create a new session titled chat121 for the default desk user
  python scripts/battery_frontend.py create --title chat121

  # Run the public UI battery queue into that session (unscoped or per-item doc)
  python scripts/battery_frontend.py run --session SESSION_ID

  # Create + run in one shot
  python scripts/battery_frontend.py create-run --title chat121

Uses JWT auth (no browser). Remaps stale gold document IDs to live ready docs
by drug/filename when possible.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

DEFAULT_USER_EMAIL = "dev@genova.ai"
DEFAULT_BASE = "http://127.0.0.1:7860"
DEFAULT_QUEUE = (
    BACKEND_ROOT.parent / "frontend" / "public" / "_ui_battery_queue.json"
)
# Stale IDs from older battery runs → resolve via live DB names.
LEGACY_DOC_HINTS = {
    "43ae024f-3c0d-40f5-aa49-83e9f3682641": "xolair",
    "3d1c0a29-fa6d-4410-a7ce-04c0a94de677": "lucentis",
}


def _token_for_email(email: str) -> tuple[str, str]:
    from app.auth import create_access_token
    from app.database import SessionLocal
    from app.models import User

    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == email).first()
        if not user:
            raise SystemExit(f"No user with email={email}")
        tv = int(getattr(user, "token_version", 0) or 0)
        return create_access_token(str(user.id), token_version=tv), str(user.id)
    finally:
        db.close()


def _live_doc_map(user_id: str) -> Dict[str, str]:
    """Map drug/keyword → preferred ready document_id."""
    from app.database import SessionLocal
    from app.models import Document

    db = SessionLocal()
    try:
        docs = (
            db.query(Document)
            .filter(
                Document.user_id == user_id,
                Document.status == "ready",
                Document.is_deleted == False,  # noqa: E712
            )
            .all()
        )
    finally:
        db.close()

    preferred: Dict[str, str] = {}
    # Prefer higher chunk_count when duplicates exist (e.g. two xolair uploads).
    ranked = sorted(
        docs,
        key=lambda d: int(d.chunk_count or 0),
        reverse=True,
    )
    for d in ranked:
        name = (d.original_name or "").lower()
        for key in (
            "xolair",
            "lucentis",
            "rozlytrek",
            "tecentriq",
        ):
            if key in name and key not in preferred:
                preferred[key] = str(d.id)
    return preferred


def _resolve_doc_id(
    raw_doc: Optional[str],
    *,
    drug: Optional[str],
    live: Dict[str, str],
) -> Optional[str]:
    if drug and drug.lower() in live:
        return live[drug.lower()]
    if raw_doc and raw_doc in LEGACY_DOC_HINTS:
        hint = LEGACY_DOC_HINTS[raw_doc]
        if hint in live:
            return live[hint]
    if raw_doc and raw_doc in live.values():
        return raw_doc
    # Last resort: keep raw if it looks like a uuid still present.
    return raw_doc


def _client(base: str, token: str) -> httpx.Client:
    return httpx.Client(
        base_url=base.rstrip("/"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        timeout=httpx.Timeout(300.0, connect=30.0),
    )


def create_session(
    client: httpx.Client,
    *,
    title: str,
) -> Dict[str, Any]:
    r = client.post("/api/v1/chat/sessions", json={"title": title})
    if r.status_code >= 400:
        raise SystemExit(f"create session failed {r.status_code}: {r.text[:500]}")
    return r.json()


def ask(
    client: httpx.Client,
    *,
    question: str,
    session_id: str,
    document_id: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "question": question,
        "session_id": session_id,
    }
    if document_id:
        payload["document_id"] = document_id
    r = client.post("/api/v1/chat/ask", json=payload)
    if r.status_code >= 400:
        return {
            "ok": False,
            "status": r.status_code,
            "error": r.text[:800],
        }
    body = r.json()
    return {"ok": True, "status": r.status_code, "body": body}


def load_queue(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit(f"Queue must be a JSON array: {path}")
    return data


def cmd_create(args: argparse.Namespace) -> None:
    token, user_id = _token_for_email(args.email)
    with _client(args.base, token) as client:
        session = create_session(client, title=args.title)
    print(
        json.dumps(
            {
                "session_id": session.get("id"),
                "title": session.get("title"),
                "user_id": user_id,
                "open": f"http://localhost:3000/dashboard?session={session.get('id')}",
            },
            indent=2,
        )
    )


def cmd_run(args: argparse.Namespace) -> None:
    token, user_id = _token_for_email(args.email)
    live = _live_doc_map(user_id)
    queue = load_queue(Path(args.queue))
    if args.limit and args.limit > 0:
        queue = queue[: args.limit]

    out_rows: List[Dict[str, Any]] = []
    with _client(args.base, token) as client:
        for i, item in enumerate(queue, start=1):
            question = str(item.get("question") or "").strip()
            if not question:
                continue
            doc_id = None if args.unscoped else _resolve_doc_id(
                item.get("doc"),
                drug=item.get("drug"),
                live=live,
            )
            t0 = time.perf_counter()
            result = ask(
                client,
                question=question,
                session_id=args.session,
                document_id=doc_id,
            )
            ms = round((time.perf_counter() - t0) * 1000, 2)
            row = {
                "i": i,
                "key": item.get("key"),
                "drug": item.get("drug"),
                "document_id": doc_id,
                "latency_ms": ms,
                "ok": result.get("ok"),
                "status": result.get("status"),
            }
            if result.get("ok"):
                body = result.get("body") or {}
                answer = body.get("answer") or body.get("response") or ""
                sources = body.get("sources") or body.get("chunks") or []
                row["answer_preview"] = str(answer)[:240]
                row["n_sources"] = len(sources) if isinstance(sources, list) else None
            else:
                row["error"] = result.get("error")
            out_rows.append(row)
            print(
                f"[{i}/{len(queue)}] {item.get('key')} ok={row.get('ok')} "
                f"{ms}ms doc={doc_id}"
            )
            if args.sleep > 0:
                time.sleep(args.sleep)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "session_id": args.session,
        "user_id": user_id,
        "queue": str(args.queue),
        "live_doc_map": live,
        "n": len(out_rows),
        "results": out_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(out_path), "n": len(out_rows)}, indent=2))


def cmd_create_run(args: argparse.Namespace) -> None:
    token, user_id = _token_for_email(args.email)
    with _client(args.base, token) as client:
        session = create_session(client, title=args.title)
    sid = session.get("id")
    print(
        json.dumps(
            {
                "session_id": sid,
                "title": session.get("title"),
                "user_id": user_id,
            },
            indent=2,
        )
    )
    args.session = sid
    cmd_run(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default=DEFAULT_BASE)
    p.add_argument("--email", default=DEFAULT_USER_EMAIL)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create", help="Create a chat session only")
    c.add_argument("--title", default="chat121")
    c.set_defaults(func=cmd_create)

    r = sub.add_parser("run", help="Ask queue questions into an existing session")
    r.add_argument("--session", required=True)
    r.add_argument("--queue", default=str(DEFAULT_QUEUE))
    r.add_argument("--out", default=str(BACKEND_ROOT / "data" / "evals" / "battery_frontend_last.json"))
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--sleep", type=float, default=0.0)
    r.add_argument(
        "--unscoped",
        action="store_true",
        help="Omit document_id (whole-corpus search)",
    )
    r.set_defaults(func=cmd_run)

    cr = sub.add_parser("create-run", help="Create session then run the queue")
    cr.add_argument("--title", default="chat121")
    cr.add_argument("--queue", default=str(DEFAULT_QUEUE))
    cr.add_argument("--out", default=str(BACKEND_ROOT / "data" / "evals" / "battery_frontend_last.json"))
    cr.add_argument("--limit", type=int, default=0)
    cr.add_argument("--sleep", type=float, default=0.0)
    cr.add_argument("--unscoped", action="store_true")
    cr.set_defaults(func=cmd_create_run)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
