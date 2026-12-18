"""Transparent local retrieval. No model weights or API credentials needed."""
from __future__ import annotations

import math
import re
from collections import Counter

from catalog import Passage

REFUSE = "暂时没有足够的规则依据，建议补充资料或咨询商城客服。"


def tokens(text, widths=(1, 2)):
    terms = []
    for word in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text.lower()):
        if word.isascii():
            terms.append(word)
        else:
            for n in widths:
                terms.extend(word[i:i+n] for i in range(len(word)-n+1))
    return terms


def vector(counts, idf):
    raw = {t: (1 + math.log(f)) * idf[t] for t, f in counts.items() if t in idf}
    norm = math.sqrt(sum(x*x for x in raw.values())) or 1
    return {t: v/norm for t, v in raw.items()}


def rank(scores):
    return [key for key in sorted(scores, key=lambda i: (-scores[i], i)) if scores[key] > 0]


def rrf(lists, offset=60):
    fused = Counter()
    for hits in lists:
        for position, key in enumerate(hits, 1):
            fused[key] += 1 / (offset + position)
    return fused


def rewrite(query: str, previous: str) -> str:
    if not previous or len(query) > 18:
        return query
    if re.search("保温杯|茶包|签到|转赠|破损|新积分|新获得|退货|退回", query):
        return query
    if re.match("那|这|它|还|可以|会|能|多久|过期|有效期|每月|限兑|需要|多少", query):
        return previous + " " + query
    return query


def rule_for(q):
    """Small, explicitly bounded routing table for the fictional catalog."""
    if re.search("包邮|运费|开票|发票|发货|物流|库存|取消|现金|优惠券|会员|价格|换货|颜色|材质|支付|地址|折扣|密码", q):
        return None
    if "积分" in q and re.search("退货|退回|退还|退了|返还|退的|退单|退积分", q):
        return "A1"
    if re.search("破损|破了|碎了", q):
        return "A2"
    if "签到" in q:
        return "S1"
    if re.search("转赠|赠送|转给", q) and "积分" in q:
        return "S2"
    if "积分" in q and re.search("有效期|到期|过期|有效多久", q):
        return "P1"
    if re.search("兑换|多少分|多少积分|限兑|积分|每月", q):
        products = [k for word, k in (("保温杯", "R1"), ("茶包", "R2")) if word in q]
        if len(products) == 1:
            return products[0]
    return None


def focus_terms(query):
    text = re.sub("请问|想知道|可以|如何|什么时候|需要|多少|怎么|哪里|什么|多久|是否|[了的吗呢啊？?，,。]", " ", query)
    return set(tokens(text, (2,))) or set(tokens(text))


class Search:
    def __init__(self, items: list[Passage]):
        self.items = tuple(items)
        self.by_id = {p.id: p for p in self.items}
        self.texts = {p.id: p.title + " " + p.text for p in self.items}
        self.counts = {k: Counter(tokens(v)) for k, v in self.texts.items()}
        self.average = sum(c.total() for c in self.counts.values()) / max(1, len(items))
        n = len(items)
        df = Counter(t for c in self.counts.values() for t in c)
        self.weights = {t: math.log(1 + (n-f+.5)/(f+.5)) for t, f in df.items()}
        grams = {k: Counter(tokens(v, (2, 3))) for k, v in self.texts.items()}
        df = Counter(t for c in grams.values() for t in c)
        self.idf = {t: math.log((n+1)/(f+1))+1 for t, f in df.items()}
        self.vectors = {k: vector(c, self.idf) for k, c in grams.items()}

    def channels(self, query):
        terms = set(tokens(query))
        scores = {}
        for key, counts in self.counts.items():
            length_factor = 1.5 * (.25 + .75 * counts.total() / max(1, self.average))
            scores[key] = sum(self.weights[t] * counts[t] * 2.5 / (counts[t]+length_factor)
                              for t in sorted(terms.intersection(counts)))
        query_vector = vector(Counter(tokens(query, (2, 3))), self.idf)
        cosine = {k: sum(w * v.get(t, 0) for t, w in query_vector.items())
                  for k, v in self.vectors.items()}
        return scores, cosine

    def ask(self, query: str, top_k: int = 3, previous: str = "") -> dict:
        query = query.strip()
        if not query or len(query) > 300 or len(previous) > 300:
            raise ValueError("问题不能为空，当前问题和上轮问题均不得超过 300 字。")
        if type(top_k) is not int or not 1 <= top_k <= 8:
            raise ValueError("top_k 须为 1 到 8 的整数。")
        q = rewrite(query, previous)
        bm, cos = self.channels(q)
        route = rule_for(q)
        primary = self.by_id.get(route)
        linked = list(primary.requires) if primary else []
        paths = {"bm25": rank(bm), "tfidf": rank(cos),
                 "rules": [key for key in [route, *linked] if key in self.by_id]}
        fusion = rrf(paths.values())
        candidates = rank(fusion)[:40]
        terms = focus_terms(q)
        coverage = {}
        scores = {}
        for key in candidates:
            overlap = terms.intersection(self.counts[key])
            coverage[key] = len(overlap) / max(1, len(terms))
            # Reserve the first positions for a known rule and its required evidence.
            bonus = 2 if key == route else 1 if key in linked else 0
            scores[key] = 20 * fusion[key] + .55 * coverage[key] + .25 * cos[key] + bonus
        ranked = rank(scores)
        hits = ranked[:top_k]
        if not route:
            # Unrouted queries may only use a sufficiently matching imported passage.
            for key in hits:
                if key.startswith("U") and coverage[key] >= .50 and cos[key] >= .12:
                    route = key
                    break
        required = [route, *linked] if route else []
        missing = [key for key in required if key not in hits]
        ok = bool(required) and not missing
        sources = []
        for pos, key in enumerate(ranked[:max(5, top_k)], 1):
            p = self.by_id[key]
            positions = {name: ids.index(key)+1 if key in ids else None for name, ids in paths.items()}
            sources.append(dict(id=key, title=p.title, text=p.text, source=p.source, rank=pos,
                                ranks=positions, bm25=round(bm[key], 4), cosine=round(cos[key], 4),
                                rrf=round(fusion[key], 5), coverage=round(coverage[key], 3),
                                score=round(scores[key], 4), selected=key in hits,
                                cited=ok and key in required))
        reason = ("已找到全部必要条款。" if ok else
                  "缺少 " + "、".join(missing) + "，请扩大候选范围或补全条款。" if missing else
                  "超出示例规则范围，且没有找到匹配度足够的导入片段。")
        citations = [self.by_id[key] for key in required] if ok else []
        answer = "\n".join(f"[{p.id}] {p.text}" for p in citations) if ok else REFUSE
        return dict(question=query, rewritten=q, answered=ok, answer=answer, top_k=top_k,
                    citations=[p.id for p in citations], required=required, missing=missing,
                    reason=reason, candidates=sources, hits=hits,
                    recall={name: ids[:top_k] for name, ids in paths.items()},
                    context=(q[:300] if ok else ""))
