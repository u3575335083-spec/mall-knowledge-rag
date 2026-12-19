"""Pure transformations shared by the web service and the integration checks."""
from __future__ import annotations

import math
import re
from collections import Counter

from retrieval import tokens, rule_for, focus_terms, rrf, rank

TOPICS = {
    "商品": ("茶包", "保温杯", "商品"),
    "规则": ("积分", "退货", "有效期", "签到", "转赠", "兑换", "破损", "售后", "停车"),
    "业务": ("商家", "入驻", "订单", "活动", "账户", "安全", "配送", "发票", "运费"),
}


def entities(text):
    return [{"kind": kind, "name": name}
            for kind, names in TOPICS.items() for name in names if name in text]


class BM25:
    """Dot product between binary query weights and BM25 document weights."""
    def __init__(self, texts):
        counts = [Counter(tokens(t)) for t in texts]
        df = Counter(term for count in counts for term in count)
        self.vocab = {t: i + 1 for i, t in enumerate(sorted(df))}
        n = len(texts)
        idf = {t: math.log1p((n - f + .5) / (f + .5)) for t, f in df.items()}
        avg = sum(c.total() for c in counts) / max(1, n) or 1
        self.documents = []
        for count in counts:
            norm = 1.5 * (.25 + .75 * count.total() / avg)
            weights = {self.vocab[t]: idf[t] * f * 2.5 / (f + norm)
                       for t, f in count.items()}
            # Milvus disallows an empty sparse vector; index 0 is never queried.
            self.documents.append(weights or {0: 1.0})

    def query(self, query):
        return {self.vocab[t]: 1.0 for t in set(tokens(query)) if t in self.vocab}


def shortlist(paths):
    fused = rrf(paths.values())
    return fused, rank(fused)[:24]


def select(question, items, scores, top_k, threshold, paths, fused, distances):
    """Only attach necessary evidence after reranking. Never cite a truncated item."""
    route = rule_for(question)
    ordered = sorted(scores, key=lambda i: (-scores[i], -fused[i], i))
    terms = focus_terms(question)
    coverage = {k: len(terms.intersection(tokens(items[k].title + " " + items[k].text)))
                / max(1, len(terms)) for k in ordered}
    # Do not use similarity alone to infer a mall policy absent from the corpus.
    if not route:
        route = next((k for k in ordered[:top_k] if k.startswith(("U", "W"))
                      and scores[k] >= threshold and coverage[k] >= .50), None)
    required = [route, *items[route].requires] if route else []
    # Preserve the root of a known relation, then its dependencies. Never invent
    # a candidate that failed retrieval or attach an unseen document.
    ranked = [k for k in required if k in scores] + [k for k in ordered if k not in required]
    hits = ranked[:top_k]
    missing = [k for k in required if k not in hits]
    citations = required if not missing else []
    candidates = []
    for number, key in enumerate(ranked, 1):
        p = items[key]
        candidates.append(dict(id=key, title=p.title, source=p.source, text=p.text,
                               score=round(scores[key], 4), coverage=round(coverage[key], 4),
                               rrf=round(fused[key], 6), rank=number,
                               bm25=round(distances["bm25"].get(key, 0), 4),
                               cosine=round(distances["dense"].get(key, 0), 4),
                               selected=key in hits, cited=key in citations))
    return dict(hits=hits, reranked=ordered[:top_k], candidates=candidates, citations=citations, missing=missing,
                required=required, answered=bool(citations), top_k=top_k,
                reason=("缺少 " + "、".join(missing) if missing else
                        "已核对条款及其依赖。" if citations else "缺少足够的文档证据。"),
                recall={k: v[:top_k] for k, v in paths.items()})


def supported_answer(text, passages):
    """Require resolvable inline references and reject unseen numeric claims."""
    ids = set(re.findall(r"\[([^]\n]+)\]", text))
    body = re.sub(r"\[[^]]+]", "", text)
    if not passages or ids != set(passages) or not re.search(r"[^\W_]", body):
        return False
    numbers = lambda s: set(re.findall(r"\d+(?:\.\d+)?", s))
    return numbers(body) <= numbers(
        "\n".join(p.text for p in passages.values()))
