"""Text models. Never execute model-supplied Python, Cypher, templates or URLs."""
from __future__ import annotations

import json
import os
import re

import httpx
import torch
from transformers import (AutoModel, AutoModelForCausalLM,
                          AutoModelForSequenceClassification, AutoTokenizer)


def batches(values, size=8):
    for start in range(0, len(values), size):
        yield values[start:start + size]


class Models:
    def __init__(self):
        self.device = os.getenv("MODEL_DEVICE", "cpu")
        self.embedding = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
        self.reranker = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
        self.qwen = os.getenv("RERANK_KIND", "auto").lower()
        if self.qwen not in {"auto", "qwen3", "bge"}:
            raise ValueError("RERANK_KIND must be auto, qwen3 or bge.")
        self.qwen = ("qwen3-reranker" in self.reranker.lower()
                     if self.qwen == "auto" else self.qwen == "qwen3")
        self.embed_tokens = AutoTokenizer.from_pretrained(self.embedding)
        self.embed_model = AutoModel.from_pretrained(self.embedding).to(self.device).eval()
        self.rank_tokens = AutoTokenizer.from_pretrained(
            self.reranker, padding_side="left" if self.qwen else "right")
        cls = AutoModelForCausalLM if self.qwen else AutoModelForSequenceClassification
        self.rank_model = cls.from_pretrained(self.reranker).to(self.device).eval()

    @torch.inference_mode()
    def embed(self, texts, query=False):
        prefix = "为这个句子生成表示以用于检索相关文章：" if query else ""
        vectors = []
        for batch in batches(texts):
            enc = self.embed_tokens([prefix + t for t in batch], padding=True,
                                    max_length=512, truncation=True, return_tensors="pt")
            cls = self.embed_model(**enc.to(self.device)).last_hidden_state[:, 0]
            vectors.extend(torch.nn.functional.normalize(cls, dim=1).float().cpu().tolist())
        return vectors

    def _qwen_scores(self, query, docs):
        tokenizer = self.rank_tokens
        texts = []
        for doc in docs:
            # Explicit Qwen3-Reranker layout; some checkpoints lack a chat template.
            query_text = query.replace("<|", "＜|")
            body = doc.replace("<|", "＜|")
            texts.append(
                "<|im_start|>system\nJudge whether the supplied document addresses the query. "
                "Output only yes or no.<|im_end|>\n<|im_start|>user\n"
                "<Instruct>: Retrieve mall policies relevant to this question."
                f"\n<Query>: {query_text}\n<Document>: {body}"
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        inputs = tokenizer(texts, padding=True, return_tensors="pt",
                           add_special_tokens=False).to(self.device)
        output = self.rank_model(**inputs, use_cache=False, logits_to_keep=1)
        ids = tokenizer.convert_tokens_to_ids(["no", "yes"])
        return output.logits[:, -1, ids].float().softmax(-1)[:, 1]

    @torch.inference_mode()
    def rerank(self, query, docs):
        scores = []
        for batch in batches(docs, 2 if self.qwen else 8):
            if self.qwen:
                values = self._qwen_scores(query, batch)
            else:
                inputs = self.rank_tokens([query] * len(batch), batch, padding=True,
                                          max_length=512, truncation=True, return_tensors="pt")
                values = self.rank_model(**inputs.to(self.device)).logits.flatten().sigmoid()
            scores.extend(values.float().cpu().tolist())
        return scores


class Chat:
    """A configured server must answer successfully. No silent HTTP fallback."""
    def __init__(self):
        self.base = os.getenv("OPENAI_BASE_URL", "").rstrip("/")
        self.local = os.getenv("QWEN_LOCAL_PATH")
        self.model = self.local or os.getenv("QWEN_MODEL", "Qwen/Qwen3-8B")
        self.enabled = bool(self.local or self.base)
        self.device = os.getenv("MODEL_DEVICE", "cpu")
        self.net = None
        key = os.getenv("OPENAI_API_KEY", "")
        self.headers = {"Authorization": "Bearer " + key} if key else {}

    @torch.inference_mode()
    def _local_chat(self, instruction, content, length):
        if self.net is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.local, local_files_only=True)
            self.net = AutoModelForCausalLM.from_pretrained(
                self.local, local_files_only=True, use_safetensors=True
            ).to(self.device).eval()
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": instruction},
             {"role": "user", "content": content}],
            add_generation_prompt=True, tokenize=False, enable_thinking=False)
        tokens = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        output = self.net.generate(**tokens, max_new_tokens=length, do_sample=False,
                                   pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(output[0, tokens.input_ids.shape[1]:],
                                     skip_special_tokens=True).strip()

    def call(self, instruction, content, model=None, length=300):
        if self.local and model is None:
            return self._local_chat(instruction, content, length)
        if not self.base:
            raise ValueError("请配置 OPENAI_BASE_URL。")
        response = httpx.post(
            self.base + "/chat/completions", headers=self.headers, timeout=180,
            json={"model": model or self.model, "temperature": 0, "max_tokens": length,
                  "messages": [{"role": "system", "content": instruction + " /no_think"},
                               {"role": "user", "content": content}]})
        response.raise_for_status()
        raw = response.json()["choices"][0]["message"]["content"]
        return re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()

    def rewrite(self, query, previous):
        text = self.call("结合上一轮问题，把本轮追问改写成一个独立的商城问题。"
                         "保留原有商品名，不要回答。若话题不同，直接返回本轮问题。",
                         json.dumps(dict(previous=previous, question=query), ensure_ascii=False), length=128)
        return text[:300] or query

    def hypothesize(self, query):
        return self.call("生成一条可能回答该问题的商城手册段落，仅用于语义检索。"
                         "限 100 字，不提供真实承诺。", query, length=140)

    def generate(self, query, evidence):
        # Keep each source next to its identifier. Avoid a hardcoded citation
        # example, which could be copied to unrelated questions.
        material = "\n".join(f"[{key}] {p.text}" for key, p in evidence.items())
        count = {1: "一", 2: "两"}.get(len(evidence), str(len(evidence)))
        return self.call(
            f"你是商城客服。严格依据以下条款，用{count}句话回答问题。"
            "每句话以对应的条款编号开头，保留原文数字。",
            material + "\n\n顾客的问题：" + query, length=180)

    def describe(self, data_url):
        return self.call(
            "提取图片中的商品名、流程和表格，忠实转录，不补充猜测。",
            [{"type": "image_url", "image_url": {"url": data_url}}],
            model=os.environ["VLM_MODEL"])
