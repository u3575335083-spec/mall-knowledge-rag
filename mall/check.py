"""Exercise the real indexes and models using a new, isolated catalog."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from dotenv import load_dotenv

load_dotenv()

from .workflow import Mall


def run(rag, require_generation=False, pdf_vision=False):
    question = "退货返还的积分有效期会重新计算吗？"
    sid = uuid4().hex
    reply = rag.ask(question, top_k=2, session_id=sid)
    assert reply["recall"]["dense"] and reply["recall"]["bm25"] and reply["recall"]["graph"], reply
    assert set(reply["citations"]) == {"A1", "P2"}, reply
    assert rag.memory.latest(sid) == reply["context"]
    if require_generation:
        assert reply["mode"] == "qwen", reply
        assert "有效期" in reply["answer"] or "到期日" in reply["answer"], reply
    assert not rag.ask(question, top_k=1)["answered"]
    assert not rag.ask("发票如何开具？")["answered"]
    if pdf_vision:
        from .pdf_demo import sample
        imported = rag.save("停车指南.pdf", sample()[0])
        passages = [p for p in rag.catalog() if p["source"] == "停车指南.pdf"]
        assert any("出示购物小票" in p["text"] for p in passages)
        assert any("图像 " in p["text"] for p in passages)
    else:
        imported = rag.save("停车指南.md", "# 停车规则\n星光广场凭购物小票可免费停车三小时。".encode())
        assert imported["chunks"] == 1
    found = rag.ask("停车规则是什么？")
    assert any(k.startswith("U") for k in found["hits"]), found
    assert any(k.startswith("U") for k in found["recall"]["graph"]), found
    if rag.local_trace:
        assert set(found["timing_ms"]) == {"rewrite", "retrieve", "rerank", "answer"}
    return {"pass": True, "model": Path(rag.models.embedding).name,
            "reranker": Path(rag.models.reranker).name, "timing_ms": found.get("timing_ms"),
            "pdf_passages": [p["text"] for p in passages] if pdf_vision else [],
            "generation": reply["mode"], "answer": reply["answer"], "recall": reply["recall"], "citations": reply["citations"],
            "imported": imported, "memory": "mongodb" if os.getenv("MONGODB_URI") else "sqlite"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-generation", action="store_true")
    parser.add_argument("--trace-local", action="store_true")
    parser.add_argument("--pdf-vision", action="store_true")
    args = parser.parse_args()
    if args.trace_local:
        os.environ["MALL_TRACE_LOCAL"] = "1"
        os.environ["LANGCHAIN_TRACING_V2"] = os.environ["LANGSMITH_TRACING"] = "false"
    if args.pdf_vision and (not os.getenv("VLM_LOCAL_PATH") or os.getenv("MINERU_URL")):
        parser.error("请设置 VLM_LOCAL_PATH，清空 MINERU_URL 后再运行本地图片测试。")
    with TemporaryDirectory() as folder:
        rag = Mall(Path(folder) / "check.sqlite3")
        try:
            print(json.dumps(run(rag, args.require_generation, args.pdf_vision), ensure_ascii=False, indent=2))
        finally:
            rag.index.retire(rag.index.name)
            rag.close()


if __name__ == "__main__":
    main()
