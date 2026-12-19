"""Adapters for document parsing, object storage, web results and dialogue history."""
from __future__ import annotations

import base64
import hashlib
import os
import re
from dataclasses import replace
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import httpx

from catalog import Passage, split_document

MAX_FILE = 8 * 1024 * 1024


def validate(name, data):
    if not 1 <= len(name) <= 80 or re.search(r"[/\\\x00-\x1f]", name):
        raise ValueError("请提供不含路径的文档名。")
    if not name.lower().endswith((".md", ".markdown", ".txt", ".pdf")):
        raise ValueError("仅支持 PDF、Markdown 或 TXT。")
    if not 0 < len(data) <= MAX_FILE:
        raise ValueError("文件不能为空或大于 8 MiB。")


def chunks(name, text):
    if not name.lower().endswith(".pdf"):
        return split_document(name, text)
    # Preserve the PDF source identity while splitting MinerU Markdown.
    key = "U" + hashlib.sha256(name.encode()).hexdigest()[:10]
    return [replace(p, id=f"{key}-{i}", source=name)
            for i, p in enumerate(split_document(Path(name).stem + ".md", text), 1)]


def parse_pdf(data, chat, objects):
    if not data.startswith(b"%PDF-"):
        raise ValueError("不是有效的 PDF 文件。")
    endpoint = os.getenv("MINERU_URL")
    if not endpoint:
        from pypdf import PdfReader
        pdf = PdfReader(BytesIO(data))
        if pdf.is_encrypted or len(pdf.pages) > 40:
            raise ValueError("仅处理未加密且最多 40 页的 PDF。")
        text = "\n\n".join(p.extract_text() or "" for p in pdf.pages)
        if not text.strip():
            raise ValueError("PDF 无文本层。请先配置 MinerU OCR。")
        return text

    response = httpx.post(
        endpoint.rstrip("/") + "/file_parse", timeout=300,
        files={"files": ("input.pdf", data, "application/pdf")},
        data={"backend": "pipeline", "return_md": "true", "return_images": "true",
              "response_format_zip": "false"})
    response.raise_for_status()
    parsed = next(iter(response.json()["results"].values()))
    markdown = parsed["md_content"]
    images = parsed.get("images") or {}
    if len(images) > 20:
        raise ValueError("单次最多处理 20 张图片。")
    for filename, encoded in images.items():
        raw = base64.b64decode(encoded.split(",", 1)[-1], validate=True)
        if len(raw) > MAX_FILE:
            raise ValueError("图片过大。")
        kind = "image/png" if raw.startswith(b"\x89PNG") else "image/jpeg"
        key = objects.store(raw, kind)
        caption = ""
        if os.getenv("VLM_MODEL"):
            caption = chat.describe("data:" + kind + ";base64," + base64.b64encode(raw).decode())
        note = "图像 " + (key or Path(filename).name) + " " + caption
        pattern = r"!\[[^]]*]\((?:images/)?" + re.escape(Path(filename).name) + r"\)"
        markdown, n = re.subn(pattern, lambda _: note, markdown)
        if n == 0:
            markdown += "\n\n" + note
    return markdown


class Objects:
    def __init__(self):
        endpoint = os.getenv("MINIO_ENDPOINT")
        self.client = None
        if endpoint:
            from minio import Minio
            self.client = Minio(endpoint, access_key=os.environ["MINIO_ACCESS_KEY"],
                                secret_key=os.environ["MINIO_SECRET_KEY"],
                                secure=os.getenv("MINIO_TLS", "1") == "1")
            self.bucket = os.getenv("MINIO_BUCKET", "mall-documents")
            if not self.client.bucket_exists(self.bucket):
                self.client.make_bucket(self.bucket)

    def store(self, data, kind):
        if not self.client:
            return None
        key = hashlib.sha256(data).hexdigest()
        self.client.put_object(self.bucket, key, BytesIO(data), len(data), content_type=kind)
        return key


class Memory:
    def __init__(self, db):
        self.db = db
        self.client = None
        if os.getenv("MONGODB_URI"):
            from pymongo import MongoClient
            self.client = MongoClient(os.environ["MONGODB_URI"], serverSelectionTimeoutMS=8000)
            self.turns = self.client.mall_rag.turns
            self.turns.create_index([("sid", 1), ("created", -1)])
        else:
            db.execute("CREATE TABLE IF NOT EXISTS turns(sid, context, answer)")
            db.execute("CREATE INDEX IF NOT EXISTS by_session ON turns(sid)")

    def latest(self, sid):
        if not sid:
            return ""
        if self.client is not None:
            doc = self.turns.find_one({"sid": sid}, sort=[("created", -1), ("_id", -1)])
            return doc["context"] if doc else ""
        row = self.db.execute(
            "SELECT context FROM turns WHERE sid=? ORDER BY rowid DESC LIMIT 1", (sid,)).fetchone()
        return row[0] if row else ""

    def add(self, sid, context, answer):
        if not sid:
            return
        if self.client is not None:
            self.turns.insert_one(dict(sid=sid, context=context, answer=answer,
                                        created=datetime.now(timezone.utc)))
        else:
            with self.db:
                self.db.execute("INSERT INTO turns VALUES(?,?,?)", (sid, context, answer))

    def close(self):
        if self.client is not None:
            self.client.close()


def web_hits(query):
    """Opt-in SearXNG API. No fetching or executing arbitrary result URLs."""
    response = httpx.get(os.environ["SEARXNG_URL"].rstrip("/") + "/search",
                         params={"format": "json", "q": query}, timeout=8)
    response.raise_for_status()
    results = {}
    for hit in response.json()["results"][:5]:
        url = hit["url"]
        if urlparse(url).scheme not in {"https", "http"} or not hit.get("content"):
            continue
        key = f"W{len(results) + 1}"
        results[key] = Passage(key, hit["title"][:80], hit["content"][:300], url[:500])
    return results
