"""Evaluate a loopback demo with RAGAS exact context matches, no judge endpoint."""
import argparse
import asyncio
import json
import os
from pathlib import Path
from statistics import mean
from urllib.parse import urlsplit

from catalog import DEMO
from evaluate import CASES

GOLD = {p.id: p.text for p in DEMO}
STAGES = ("bm25", "dense", "graph", "reranker", "final")


def validate_url(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1"}
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
        raise ValueError("仅支持本机 HTTP 地址，如 http://127.0.0.1:8112。")
    return url


def evidence(reply, k):
    candidates = reply["candidates"]
    if any(p["id"] not in GOLD or GOLD[p["id"]] != p["text"] for p in candidates):
        raise ValueError("检索到示例之外的内容，请使用独立示例库。")
    paths = reply["recall"]
    if "web" in paths:
        raise ValueError("请关闭网页检索。")
    stages = {name: paths[name][:k] for name in ("bm25", "dense", "graph")}
    # Capture raw model ordering before the mall's explicit dependency rule.
    stages["reranker"] = reply["reranked"][:k]
    stages["final"] = reply["hits"]
    for ids in [*stages.values(), reply["citations"]]:
        if len(ids) > k or len(set(ids)) != len(ids) or not set(ids) <= GOLD.keys():
            raise ValueError("无效证据编号。")
    return stages


async def measure(cases, k):
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = os.environ["LANGSMITH_TRACING"] = "false"
    from ragas import SingleTurnSample
    from ragas.metrics import (ExactMatch, NonLLMContextPrecisionWithReference,
                               NonLLMContextRecall)

    precision = NonLLMContextPrecisionWithReference(distance_measure=ExactMatch())
    recall = NonLLMContextRecall(_distance_measure=ExactMatch())
    details = []
    for (question, gold), reply in zip(CASES, cases, strict=True):
        stages = evidence(reply, k)
        row = dict(question=question, gold=sorted(gold), citations=reply["citations"],
                   answered=reply["answered"], stages=stages)
        if gold:
            row["metrics"] = {}
            for name, ids in stages.items():
                sample = SingleTurnSample(retrieved_contexts=[GOLD[i] for i in ids],
                                          reference_contexts=[GOLD[i] for i in sorted(gold)])
                row["metrics"][name] = {
                    "complete": gold <= set(ids),
                    "context_precision": float(await precision.single_turn_ascore(sample)) if ids else 0.,
                    "context_recall": float(await recall.single_turn_ascore(sample)) if ids else 0.,
                }
        details.append(row)
    positive = [r for r in details if r["gold"]]
    negative = [r for r in details if not r["gold"]]
    summary = {}
    for stage in STAGES:
        results = [r["metrics"][stage] for r in positive]
        summary[stage] = {
            "complete": sum(m["complete"] for m in results),
            **{key: round(mean(m[key] for m in results), 5)
               for key in ("context_precision", "context_recall")}}
    return dict(k=k, answerable=len(positive), unsupported=len(negative), scores=summary,
                exact_citations=sum(r["answered"] and sorted(r["citations"]) == r["gold"]
                                    for r in positive),
                correct_refusals=sum(not r["answered"] and not r["citations"] for r in negative),
                details=details)


def collect(client, k):
    response = client.get("/api/catalog")
    response.raise_for_status()
    catalog = response.json()
    if (catalog.get("backend") != "milvus" or len(catalog["passages"]) != len(GOLD)
            or {p["id"]: p["text"] for p in catalog["passages"]} != GOLD):
        raise ValueError("仅允许没有外部文档的 Milvus 示例库。")
    health = client.get("/api/health")
    health.raise_for_status()
    info = health.json()
    if info.get("web", True) or info.get("generation") != "extractive" or info.get("remote_tracing", True):
        raise ValueError("请关闭网页搜索、文本生成和远程追踪，并重启最新版服务。")
    cases = []
    for i, (question, _) in enumerate(CASES, 1):
        response = client.post("/api/ask", json=dict(question=question, top_k=k, previous=""))
        response.raise_for_status()
        reply = response.json()
        if reply["question"] != question or reply["top_k"] != k:
            raise ValueError("回答与本轮问题不匹配。")
        evidence(reply, k)
        cases.append(reply)
        print(f"K={k}  {i}/{len(CASES)}", flush=True)
    return cases


def main():
    import httpx
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=validate_url, default="http://127.0.0.1:8112")
    parser.add_argument("--k", nargs="+", type=int, choices=range(1, 9), default=[1, 2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reports = []
    with httpx.Client(base_url=args.base, timeout=300, trust_env=False) as client:
        for k in dict.fromkeys(args.k):
            report = asyncio.run(measure(collect(client, k), k))
            reports.append(report)
            print(json.dumps({a: b for a, b in report.items() if a != "details"}, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(reports, ensure_ascii=False, indent=2,
                                          allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
