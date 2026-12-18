"""Small deterministic evidence-coverage check; does not read user documents."""
import argparse
import json

from catalog import DEMO
from retrieval import Search

CASES = [
    ("退货返还的积分有效期会重新计算吗？", {"A1", "P2"}),
    ("兑换商品退货后，积分多久退回？", {"A1", "P2"}),
    ("新获得的积分有效期多久？", {"P1"}),
    ("保温杯需要多少积分？", {"R1"}),
    ("茶包每月限兑几盒？", {"R2"}),
    ("签到能拿多少积分？", {"S1"}),
    ("积分可以转给朋友吗？", {"S2"}),
    ("商品破损怎么申请售后？", {"A2"}),
    ("兑换保温杯包邮吗？", set()),
    ("发票如何开具？", set()),
    ("如何更换手机号？", set()),
]


def evaluate(k=2):
    index = Search(DEMO)
    result = dict(k=k, answerable=0, unsupported=0, bm25_complete=0,
                  fused_reranked_complete=0, exact_reference_set=0, correct_refusals=0)
    for question, gold in CASES:
        data = index.ask(question, k)
        if gold:
            result["answerable"] += 1
            result["bm25_complete"] += gold.issubset(data["recall"]["bm25"])
            result["fused_reranked_complete"] += gold.issubset(data["hits"])
            result["exact_reference_set"] += set(data["citations"]) == gold
        else:
            result["unsupported"] += 1
            result["correct_refusals"] += not data["answered"] and not data["citations"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, choices=range(1, 9), default=2)
    print(json.dumps(evaluate(parser.parse_args().k), indent=2))
