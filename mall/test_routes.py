"""HTTP contract tests. Dependencies are isolated to avoid loading model weights."""
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from mall.core import BM25


class FakeModels:
    embedding = reranker = "test"

    def embed(self, texts, query=False):
        return [[1.0] * 8 for _ in texts]

    def rerank(self, query, docs):
        return [.9] * len(docs)


class FakeIndex:
    def __init__(self, models):
        self.by_id = {}

    def replace(self, pieces, publish):
        self.by_id = {p.id: p for p in pieces}
        self.lexical = BM25([p.text for p in pieces])
        publish("test")

    def search(self, field, vector):
        return {key: 1.0 for key in self.by_id}

    def related(self, question):
        return ["A1", "P2"]

    def close(self):
        pass


@unittest.skipUnless(all(importlib.util.find_spec(dep) for dep in
                         ("fastapi", "langgraph", "dotenv", "multipart", "httpx")),
                     "Install requirements.txt to test service routes")
class Routes(unittest.TestCase):
    def test_qa_history_import_stream_and_origin(self):
        from fastapi.testclient import TestClient

        modules = {"mall.index": SimpleNamespace(Indexes=FakeIndex),
                   "mall.models": SimpleNamespace(Models=FakeModels,
                                                  Chat=lambda: SimpleNamespace(enabled=False))}
        with TemporaryDirectory() as folder, patch.dict(sys.modules, modules), patch.dict(
                os.environ, MALL_DB=str(Path(folder) / "test.db"), MONGODB_URI="",
                MINIO_ENDPOINT="", SEARXNG_URL="", LANGSMITH_TRACING="false", MALL_TRACE_LOCAL="1"):
            from .api import app
            with TestClient(app) as client:
                app.state.mall.models.embedding = str(Path(folder) / "weights")
                self.assertEqual(client.get("/api/health").json()["embedding"], "weights")
                response = client.post("/api/ask", json={"question": "退货积分何时到账",
                                                         "session_id": "s1"})
                self.assertEqual(response.json()["citations"], ["A1", "P2"])
                trace = response.json()["timing_ms"]
                self.assertEqual(set(trace), {"rewrite", "retrieve", "rerank", "answer"})
                self.assertTrue(all(isinstance(v, (float, int)) and v >= 0 for v in trace.values()))
                follow = client.post("/api/ask", json={"question": "那过期了呢？",
                                                       "session_id": "s1"})
                self.assertIn("退货", follow.json()["rewritten"])
                task = client.post("/api/jobs", files={
                    "file": ("guide.md", "停车规则示例。".encode(), "text/plain")})
                self.assertEqual(task.status_code, 202)
                status = client.get("/api/jobs/" + task.json()["task_id"]).json()
                self.assertEqual(status["status"], "done")
                self.assertEqual(status["result"]["chunks"], 1)
                stream = client.post("/api/stream", json={"question": "保温杯多少积分？"})
                self.assertIn("event: result", stream.text)
                self.assertIn("event: delta", stream.text)
                bad = client.post("/api/ask", headers={"origin": "http://localhost:5678"},
                                  json={"question": "无效来源"})
                self.assertEqual(bad.status_code, 403)
