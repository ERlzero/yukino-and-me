#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
雪乃陪学系统 · 第一期：考研资料问答（带引用溯源）

零第三方依赖，仅用 Python 标准库：
  资料切块 -> TF-IDF 索引（中文用字二元组分词）-> 检索 -> 带引用的回答

无 API Key 时：抽取式回答（直接给出最相关片段 + 出处）。
有 API Key 时：把检索片段作为上下文调用大模型生成回答（接口层预留）。
API Key 只从环境变量 YUKINO_LLM_API_KEY 读取，绝不硬编码。

用法：
  python3 app.py "TCP三次握手为什么需要三次？"
  python3 app.py            # 进入交互模式
  python3 app.py --demo     # 跑内置演示问题
"""
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


# ---------------- 切块 ----------------
def load_chunks(data_dir: Path):
    """把 data/ 下的 .md/.txt 按标题与段落切块，返回 [{source, title, text}]"""
    chunks = []
    for path in sorted(data_dir.glob("*")):
        if path.suffix.lower() not in (".md", ".txt"):
            continue
        title = path.stem
        buf = []
        def flush():
            text = "\n".join(buf).strip()
            if len(text) >= 20:
                chunks.append({"source": path.name, "title": title, "text": text})
            buf.clear()
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                flush()
                title = line[3:].strip()
            elif line.startswith("# "):
                continue
            else:
                buf.append(line)
        flush()
    return chunks


# ---------------- 分词与 TF-IDF ----------------
def tokenize(text: str):
    """英文/数字按词切分；中文用单字 + 字二元组（bigram），无需分词库。"""
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text)
    han = re.findall(r"[一-鿿]", text)
    tokens += han
    tokens += [a + b for a, b in zip(han, han[1:])]
    return tokens


class TfidfIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        self.doc_tokens = [tokenize(c["title"] + " " + c["text"]) for c in chunks]
        n = len(chunks)
        df = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.doc_vecs = [self._vec(toks) for toks in self.doc_tokens]

    def _vec(self, toks):
        tf = Counter(toks)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, top_k: int = 3):
        qvec = self._vec(tokenize(query))
        scored = []
        for i, dvec in enumerate(self.doc_vecs):
            score = sum(w * dvec.get(t, 0.0) for t, w in qvec.items())
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        return [(s, self.chunks[i]) for s, i in scored[:top_k]]


# ---------------- 大模型接口层（可选） ----------------
def llm_answer(question: str, hits):
    """预留的大模型生成层：有环境变量 Key 才启用，否则返回 None 走抽取式。

    接入任意 OpenAI 兼容接口：设置
      YUKINO_LLM_API_KEY   密钥（必填，启用开关）
      YUKINO_LLM_BASE_URL  默认 https://api.openai.com/v1
      YUKINO_LLM_MODEL     默认 gpt-4o-mini
    """
    api_key = os.environ.get("YUKINO_LLM_API_KEY", "").strip()
    if not api_key:
        return None
    import json
    import urllib.request

    base = os.environ.get("YUKINO_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("YUKINO_LLM_MODEL", "gpt-4o-mini")
    context = "\n\n".join(
        f"[{i+1}] 来源 {c['source']}《{c['title']}》：\n{c['text']}"
        for i, (_, c) in enumerate(hits)
    )
    prompt = (
        "你是陪考研学生复习的学姐。只根据下面资料回答问题，资料没有的就说资料里没提到，"
        "不要编造。每段回答后用 [编号] 标注引用来源。\n\n"
        f"资料：\n{context}\n\n问题：{question}"
    )
    req = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:  # 网络/接口异常时降级抽取式，永不崩
        print(f"（大模型调用失败，已降级为抽取式回答：{e}）")
        return None


# ---------------- 回答 ----------------
def answer(index: TfidfIndex, question: str):
    hits = index.search(question, top_k=3)
    print(f"\n❓ {question}")
    if not hits:
        print("资料里没找到相关内容，换个问法试试，或往 data/ 里加笔记。")
        return
    generated = llm_answer(question, hits)
    if generated:
        print("\n💬 回答（大模型生成，引用见标注）：")
        print(generated)
    else:
        print("\n💬 回答（抽取式：以下为资料中最相关的原文）:")
        print(hits[0][1]["text"])
    print("\n📚 引用来源：")
    for i, (score, c) in enumerate(hits, 1):
        excerpt = c["text"].replace("\n", " ")[:60]
        print(f"  [{i}] {c['source']}《{c['title']}》相关度 {score:.3f}：{excerpt}…")


DEMO_QUESTIONS = [
    "TCP三次握手为什么需要三次？",
    "192.168.1.130/26 的网络地址和广播地址是什么？",
    "分部积分法选 u 的顺序是什么？",
    "考研单词怎么背才记得牢？",
]


def main():
    chunks = load_chunks(DATA_DIR)
    if not chunks:
        print(f"data/ 目录下没有资料（{DATA_DIR}），先放几份 .md 笔记进来。")
        return 1
    index = TfidfIndex(chunks)
    print(f"雪乃陪学系统 · 资料问答：已加载 {len(chunks)} 个知识块"
          f"（{len(set(c['source'] for c in chunks))} 份资料）")
    args = sys.argv[1:]
    if args and args[0] == "--demo":
        for q in DEMO_QUESTIONS:
            answer(index, q)
    elif args:
        answer(index, " ".join(args))
    else:
        print("输入问题回车提问，输入 q 退出。")
        while True:
            try:
                q = input("\n弟弟问：").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in ("q", "quit", "exit"):
                break
            answer(index, q)
    return 0


if __name__ == "__main__":
    sys.exit(main())
