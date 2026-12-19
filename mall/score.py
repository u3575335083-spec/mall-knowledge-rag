"""RAGAS on real API responses. Run only with an isolated sample catalog."""
import argparse
import os

import httpx
from dotenv import load_dotenv

from catalog import DEMO
from evaluate import CASES


def examples(base, k, limit):
    gold = {p.id: p.text for p in DEMO}
    with httpx.Client(base_url=base, timeout=300) as client:
        response = client.get("/api/catalog")
        response.raise_for_status()
        index = response.json()
        if index.get("backend") != "milvus" or {p["id"]: p["text"] for p in index["passages"]} != gold:
            raise RuntimeError("评估仅允许无导入资料的 Milvus 示例库。")
        rows = []
        for question, reference_ids in CASES:
            if not reference_ids:
                continue
            response = client.post("/api/ask", json={"question": question, "top_k": k})
            response.raise_for_status()
            item = response.json()
            if any(p["id"] not in gold or p["text"] != gold[p["id"]] for p in item["candidates"]):
                raise RuntimeError("发现外部资料，请关闭网页检索及导入。")
            rows.append(dict(user_input=question, response=item["answer"],
                             retrieved_contexts=[gold[key] for key in item["hits"]],
                             reference="\n".join(gold[key] for key in sorted(reference_ids))))
            if len(rows) == limit:
                break
    return rows


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8112")
    parser.add_argument("--k", type=int, default=3, choices=range(1, 9))
    parser.add_argument("--limit", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--send-to-judge", action="store_true")
    args = parser.parse_args()
    if not args.send_to_judge or not all(os.getenv(v) for v in ("JUDGE_URL", "JUDGE_MODEL")):
        parser.error("请配置 JUDGE_URL 和 JUDGE_MODEL，并显式指定 --send-to-judge。")

    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall
    from ragas.run_config import RunConfig

    rows = examples(args.base, args.k, args.limit)
    judge = ChatOpenAI(model=os.environ["JUDGE_MODEL"], base_url=os.environ["JUDGE_URL"],
                       api_key=os.getenv("JUDGE_API_KEY") or "local", temperature=0)
    result = evaluate(dataset=EvaluationDataset.from_list(rows),
                      llm=LangchainLLMWrapper(judge),
                      metrics=[Faithfulness(), LLMContextPrecisionWithReference(),
                               LLMContextRecall()],
                      run_config=RunConfig(max_workers=1, max_retries=2, timeout=180),
                      raise_exceptions=True)
    print(result)
    print(result.to_pandas().to_string(index=False))


if __name__ == "__main__":
    main()
