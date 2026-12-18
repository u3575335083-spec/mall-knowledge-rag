"""Fictional rule cards and local Markdown/text storage."""
from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    text: str
    source: str = "示例商城规则"
    requires: tuple[str, ...] = ()


DEMO = (
    Passage("A1", "退货后积分到账", "兑换商品退货审核通过后，积分在两个工作日内原路退回。", "售后手册", ("P2",)),
    Passage("P2", "回补余额的有效期", "退回的积分沿用原到期日，有效期不重新计算。已过期的部分不可继续使用。", "积分细则"),
    Passage("P1", "新积分有效期", "新获得的积分自入账之日起 180 天内有效。", "积分细则"),
    Passage("R1", "保温杯兑换", "每个保温杯需要 800 积分，每个账户每月限兑一个。", "兑换目录"),
    Passage("R2", "茶包兑换", "每盒茶包需要 300 积分，每个账户每月限兑三盒。", "兑换目录"),
    Passage("S1", "签到奖励", "每天首次签到可获得 5 积分，漏签不补发。", "积分细则"),
    Passage("S2", "积分转赠", "积分只限本人使用，不能转赠给其他账户。", "积分细则"),
    Passage("A2", "破损商品售后", "收到破损商品，请在签收后 48 小时内上传外包装与商品照片，提交售后申请。", "售后手册"),
)
EXAMPLES = [
    "退货返还的积分有效期会重新计算吗？", "那过期了呢？", "保温杯需要多少积分？",
    "签到能拿多少积分？", "收到破损商品怎么办？", "兑换保温杯包邮吗？",
]


def split_document(name: str, content: str, size: int = 300) -> list[Passage]:
    name = name.strip()
    if not 1 <= len(name) <= 80 or any(c in name for c in "/\\\0\r\n"):
        raise ValueError("请填写 1 到 80 字的文档名，不含路径。")
    if not name.lower().endswith((".md", ".txt", ".markdown")):
        raise ValueError("仅支持 Markdown 或 TXT 文档。")
    if len(content) > 20_000 or "\0" in content:
        raise ValueError("单篇文档最多 2 万字符，请使用纯文本。")
    prefix = "U" + hashlib.sha256(name.encode()).hexdigest()[:10]
    title, buffer = Path(name).stem, ""
    passages = []

    def flush():
        nonlocal buffer
        if buffer.strip():
            key = f"{prefix}-{len(passages)+1}"
            passages.append(Passage(key, title, buffer.strip(), name))
        buffer = ""

    for line in content.lstrip("\ufeff").splitlines():
        line = line.strip()
        heading = re.match(r"^#{1,6}\s+(.+)", line) if not name.lower().endswith(".txt") else None
        if heading or not line:
            flush()
            if heading:
                title = heading[1][:80]
            continue
        for segment in re.split(r"(?<=[。！？])", line):
            if not segment:
                continue
            if len(buffer) + len(segment) + 1 > size:
                flush()
            while len(segment) > size:
                buffer, segment = segment[:size], segment[size:]
                flush()
            buffer = (buffer + " " + segment).strip()
    flush()
    if not 1 <= len(passages) <= 120:
        raise ValueError("请提供有效正文，每篇文档切分后最多 120 段。")
    return passages


class Library:
    """Publish one consistent snapshot only after the SQLite transaction succeeds."""

    def __init__(self, path: Path):
        from retrieval import Search
        self.path = Path(path)
        self.path.parent.mkdir(exist_ok=True, parents=True)
        self.lock = threading.Lock()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS docs(name TEXT PRIMARY KEY, body TEXT NOT NULL)")
            self.docs = dict(db.execute("SELECT name, body FROM docs ORDER BY name"))
        self.index = Search(self._passages(self.docs))

    @staticmethod
    def _passages(docs):
        pieces = list(DEMO)
        for name in sorted(docs):
            pieces.extend(split_document(name, docs[name]))
        if len(pieces) > 600:
            raise ValueError("当前知识库最多容纳 600 个片段。")
        return pieces

    def save(self, name: str, text: str):
        from retrieval import Search
        name = name.strip()
        with self.lock:
            docs = {**self.docs, name: text}
            updated = Search(self._passages(docs))
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("INSERT OR REPLACE INTO docs VALUES (?, ?)", (name, text))
            self.docs, self.index = docs, updated
            return {"name": name, "chunks": sum(p.source == name for p in updated.items),
                    "total": len(updated.items)}

    def catalog(self):
        return [asdict(p) for p in self.index.items]
