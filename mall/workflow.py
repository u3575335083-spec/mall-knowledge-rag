"""LangGraph ingestion and retrieval graphs. Use one worker per catalog."""
from __future__ import annotations

import os
import sqlite3
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from threading import RLock
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import trace, tracing_context

from catalog import DEMO
from retrieval import REFUSE, rewrite
from .connectors import Memory, Objects, chunks, parse_pdf, validate, web_hits
from .core import select, shortlist, supported_answer
from .index import Indexes
from .models import Chat, Models


class Upload(TypedDict, total=False):
    name: str
    data: bytes
    text: str
    result: dict


class Query(TypedDict, total=False):
    question: str
    rewritten: str
    previous: str
    session_id: str
    top_k: int
    paths: dict
    distances: dict
    items: dict
    result: dict
    timing_ms: dict


def timed(fn, name):
    def execute(state):
        # Only timing metadata enters the local RunTree. No prompts, answers or documents.
        with tracing_context(enabled="local"), trace(name, inputs={}) as span:
            updated = fn(state)
            span.end(outputs={})
        duration = (span.end_time - span.start_time).total_seconds() * 1000
        return {**updated, "timing_ms": {**state.get("timing_ms", {}), name: round(duration, 2)}}
    return execute


def pipeline(schema, *functions, local=False):
    graph = StateGraph(schema)
    previous = START
    for fn in functions:
        name = fn.__name__.lstrip("_")
        graph.add_node(name, timed(fn, name) if local else fn)
        graph.add_edge(previous, name)
        previous = name
    graph.add_edge(previous, END)
    return graph.compile()


class Mall:
    def __init__(self, db_path=None):
        self.lock = RLock()
        path = Path(db_path or os.getenv("MALL_DB", "data/full.sqlite3"))
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS docs(name TEXT PRIMARY KEY, body TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS snapshots(id INTEGER PRIMARY KEY, name TEXT)")
        self.memory = Memory(self.db)
        self.objects = Objects()
        self.chat = Chat()
        self.models = Models()
        self.index = Indexes(self.models)
        self.threshold = float(os.getenv("RERANK_THRESHOLD", ".4"))
        self.use_web = bool(os.getenv("SEARXNG_URL"))
        self.use_hyde = bool(self.chat.enabled) and os.getenv("HYDE", "1") == "1"
        self.ingest = pipeline(Upload, self._parse, self._publish)
        self.local_trace = os.getenv("MALL_TRACE_LOCAL") == "1"
        self.query = pipeline(Query, self._rewrite, self._retrieve, self._rerank, self._answer,
                              local=self.local_trace)
        try:
            self._publish({})
        except Exception:
            self.close()
            raise

    def close(self):
        self.index.close()
        self.memory.close()
        self.db.close()

    def _parse(self, state):
        name, data = state["name"], state["data"]
        validate(name, data)
        if name.lower().endswith(".pdf"):
            text = parse_pdf(data, self.chat, self.objects)
        else:
            text = data.decode("utf-8-sig")
        chunks(name, text)
        self.objects.store(data, "application/pdf" if name.lower().endswith(".pdf") else "text/plain")
        return {"text": text}

    def _publish(self, state):
        name = state.get("name")
        docs = dict(self.db.execute("SELECT name, body FROM docs ORDER BY name"))
        if name:
            docs[name] = state["text"]
        pieces = list(DEMO)
        for key in sorted(docs):
            pieces.extend(chunks(key, docs[key]))
        if len(pieces) > 600:
            raise ValueError("当前知识库最多支持 600 个片段。")

        def publish(snapshot):
            old = self.db.execute("SELECT name FROM snapshots WHERE id=1").fetchone()
            with self.db:
                if name:
                    self.db.execute("INSERT OR REPLACE INTO docs VALUES(?, ?)", (name, state["text"]))
                self.db.execute("INSERT OR REPLACE INTO snapshots VALUES(1, ?)", (snapshot,))
            return old[0] if old else None

        self.index.replace(pieces, publish)
        return {"result": {"name": name, "total": len(pieces),
                           "chunks": sum(p.source == name for p in pieces)}}

    def _rewrite(self, state):
        question = state["question"]
        previous = state["previous"]
        if previous is None:
            previous = self.memory.latest(state["session_id"])
        query = rewrite(question, previous)[:300]
        if previous and self.chat.enabled:
            query = self.chat.rewrite(question, previous)
        return {"rewritten": query}

    def _retrieve(self, state):
        q = state["rewritten"]
        vector = self.models.embed([q], query=True)[0]
        distances = {"dense": self.index.search("dense", vector),
                     "bm25": self.index.search("lexical", self.index.lexical.query(q))}
        paths = {k: list(scores) for k, scores in distances.items()}
        paths["graph"] = self.index.related(q)
        if self.use_hyde:
            hypothesis = self.chat.hypothesize(q)
            hyde_vector = self.models.embed([hypothesis])[0]
            paths["hyde"] = list(self.index.search("dense", hyde_vector))
        items = self.index.by_id.copy()
        if self.use_web:
            web = web_hits(q)
            paths["web"] = list(web)
            items.update(web)
        return {"distances": distances, "paths": paths, "items": items}

    def _rerank(self, state):
        query = state["rewritten"]
        items = state["items"]
        fused, ids = shortlist(state["paths"])
        docs = [items[k].title + " " + items[k].text for k in ids]
        scores = dict(zip(ids, self.models.rerank(query, docs), strict=True))
        return {"result": select(query, items, scores, state["top_k"], self.threshold,
                                 state["paths"], fused, state["distances"])}

    def _answer(self, state):
        result = state["result"].copy()
        q = state["rewritten"]
        evidence = {k: state["items"][k] for k in result["citations"]}
        answer, mode = REFUSE, "refused"
        if evidence:
            mode = "extractive"
            answer = "\n".join(f"[{k}] {p.text}" for k, p in evidence.items())
            if self.chat.enabled:
                generated = self.chat.generate(q, evidence)
                if generated == "INSUFFICIENT":
                    answer, mode = REFUSE, "refused"
                    result.update(answered=False, citations=[], reason="生成模型判定证据不足。")
                    for candidate in result["candidates"]:
                        candidate["cited"] = False
                elif supported_answer(generated, evidence):
                    answer, mode = generated, "qwen"
                else:
                    mode = "extractive_invalid_generation"
        result.update(answer=answer, mode=mode, question=state["question"], rewritten=q,
                      context=q if result["answered"] else "", session_id=state["session_id"])
        self.memory.add(state["session_id"], result["context"], answer)
        return {"result": result}

    def save(self, name, data):
        # A document can contain images or sensitive data; exclude raw uploads from tracing.
        with self.lock, tracing_context(enabled=False):
            return self.ingest.invoke({"name": name.strip(), "data": data})["result"]

    def ask(self, question, top_k=3, previous=None, session_id=""):
        if not question.strip() or len(question) > 300 or not 1 <= top_k <= 8:
            raise ValueError("问题须为 1 到 300 个字符，top_k 须为 1 到 8。")
        context = tracing_context(enabled=False) if self.local_trace else nullcontext()
        with self.lock, context:
            state = self.query.invoke(
                {"question": question.strip(), "top_k": top_k, "previous": previous,
                 "session_id": session_id},
                config={"run_name": "mall-retrieval-qa", "tags": ["milvus", "neo4j"]})
            if self.local_trace:
                return {**state["result"], "timing_ms": state["timing_ms"]}
            return state["result"]

    def catalog(self):
        with self.lock:
            return [asdict(p) for p in self.index.by_id.values()]
