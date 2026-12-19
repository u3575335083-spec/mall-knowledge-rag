"""Loopback UI, JSON, asynchronous import and verified SSE output."""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

load_dotenv()

from catalog import EXAMPLES
from .connectors import MAX_FILE, validate
from .workflow import Mall

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)
JOBS = {}
JOBS_LOCK = Lock()


@asynccontextmanager
async def lifespan(app):
    app.state.mall = Mall()
    try:
        yield
    finally:
        app.state.mall.close()


app = FastAPI(title="知页 · 商城智能知识库", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


@app.middleware("http")
async def same_origin(request: Request, call_next):
    if request.method == "POST":
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"error": "仅允许同源请求。"}, status_code=403)
        length = request.headers.get("content-length", "")
        if not length.isdecimal() or int(length) > MAX_FILE + 65536:
            return JSONResponse({"error": "请求体过大或缺少 Content-Length。"}, status_code=413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    return response


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=300, pattern=r"\S")
    previous: str | None = Field(default=None, max_length=300)
    top_k: int = Field(default=3, ge=1, le=8, strict=True)
    session_id: str = Field(default="", max_length=80, pattern=r"^[A-Za-z0-9_-]*$")


class Document(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=20000)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/ui.js", include_in_schema=False)
def js():
    return FileResponse(ROOT / "ui.js", media_type="application/javascript")


@app.get("/ui.css", include_in_schema=False)
def css():
    return FileResponse(ROOT / "ui.css")


@app.get("/api/health")
def health():
    mall = app.state.mall
    def display_name(model):
        # Never expose local home directories to clients.
        return Path(model).name if Path(model).is_absolute() else model

    tracing = any(os.getenv(key, "").lower() in {"1", "true"} for key in
                  ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"))
    return dict(status="ready", web=mall.use_web, remote_tracing=tracing,
                chunks=len(mall.index.by_id),
                embedding=display_name(mall.models.embedding),
                reranker=display_name(mall.models.reranker), graph="neo4j", index="milvus",
                generation=display_name(mall.chat.model) if mall.chat.enabled else "extractive")


@app.get("/api/catalog")
def catalog():
    return {"backend": "milvus", "passages": app.state.mall.catalog(), "examples": EXAMPLES}


@app.post("/api/ask")
def ask(body: Ask):
    return app.state.mall.ask(**body.model_dump())


def event(name, payload):
    return "event: " + name + "\ndata: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


@app.post("/api/stream")
def stream(body: Ask):
    """Buffer generation for citation validation before emitting user-visible text."""
    def events():
        yield event("status", {"stage": "retrieving"})
        try:
            result = ask(body)
            text = result["answer"]
            for offset in range(0, len(text), 16):
                yield event("delta", {"text": text[offset:offset + 16]})
            yield event("result", result)
        except Exception as exc:
            LOG.warning("Stream failed: %s", type(exc).__name__)
            yield event("error", {"error": "检索或生成服务异常。"})
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no"})


@app.post("/api/import")
def import_text(doc: Document):
    if doc.name.strip().lower().endswith(".pdf"):
        raise HTTPException(400, "请通过 /api/jobs 上传 PDF。")
    try:
        return app.state.mall.save(doc.name, doc.text.encode())
    except ValueError:
        return JSONResponse({"error": "无效的文档名、正文或分段数量。"}, status_code=400)


def process_upload(key, name, data):
    try:
        result = app.state.mall.save(name, data)
        state = dict(status="done", result=result)
    except Exception as exc:
        LOG.warning("Import %s failed: %s", key, type(exc).__name__)
        state = dict(status="failed", error="解析或入库失败，请检查文件和服务配置。")
    with JOBS_LOCK:
        JOBS[key] = state


@app.post("/api/jobs", status_code=202)
def submit(file: UploadFile, tasks: BackgroundTasks):
    name = (file.filename or "").strip()
    data = file.file.read(MAX_FILE + 1)
    try:
        validate(name, data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    key = uuid4().hex
    with JOBS_LOCK:
        pending = [k for k, v in JOBS.items() if v["status"] == "pending"]
        if len(pending) >= 4:
            raise HTTPException(429, "导入队列已满，请稍后重试。")
        if len(JOBS) >= 100:
            del JOBS[next(k for k in JOBS if k not in pending)]
        JOBS[key] = {"status": "pending"}
    tasks.add_task(process_upload, key, name, data)
    return {"task_id": key}


@app.get("/api/jobs/{key}")
def status(key: str):
    with JOBS_LOCK:
        if key not in JOBS:
            raise HTTPException(404, "任务不存在或已清理。")
        return JOBS[key]
