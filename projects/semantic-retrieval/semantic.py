#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语义检索原型：把 study/ 的资料切块 -> 嵌入成向量 -> 余弦相似度检索。

与 study/app.py 的 TF-IDF 检索对照：接口故意做成同形状
（search(query, top_k) -> [(score, chunk), ...]），方便日后整合回 app.py
时直接替换/并行（混合检索）。

用法：
  python3 semantic.py "为啥握手非得搞三次"   # 自由提问
  python3 semantic.py                        # 交互模式，q 退出
  python3 semantic.py --backend st "问题"    # 强制 sentence-transformers 后端
  python3 semantic.py --backend ngram "问题" # 强制标准库降级后端
默认资料目录：../../study/data（可用环境变量 YUKINO_DATA_DIR 覆盖）
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embedder import cosine, get_embedder  # noqa: E402

DATA_DIR = Path(os.environ.get(
    "YUKINO_DATA_DIR",
    Path(__file__).resolve().parent / ".." / ".." / "study" / "data",
)).resolve()


def load_chunks(data_dir):
    """与 study/app.py 相同的切块规则：按 ## 标题切，返回 [{source,title,text}]。"""
    chunks = []
    for path in sorted(Path(data_dir).glob("*")):
        if path.suffix.lower() not in (".md", ".txt"):
            continue
        title, buf = path.stem, []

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


class VectorIndex:
    """向量索引：fit 嵌入器 -> 编码全部知识块 -> 查询时余弦排序。"""

    def __init__(self, chunks, embedder):
        self.chunks = chunks
        self.embedder = embedder
        texts = [c["title"] + " " + c["text"] for c in chunks]
        embedder.fit(texts)
        self.doc_vecs = embedder.encode(texts)

    def search(self, query, top_k=3):
        qvec = self.embedder.encode([query])[0]
        scored = [(cosine(qvec, dv), i) for i, dv in enumerate(self.doc_vecs)]
        scored = [(s, i) for s, i in scored if s > 0]
        scored.sort(reverse=True)
        return [(s, self.chunks[i]) for s, i in scored[:top_k]]


def main(argv):
    backend = "auto"
    args = list(argv)
    if args[:1] == ["--backend"]:
        backend, args = args[1], args[2:]
    chunks = load_chunks(DATA_DIR)
    if not chunks:
        print(f"资料目录没有 .md/.txt：{DATA_DIR}")
        return 1
    embedder = get_embedder(backend)
    index = VectorIndex(chunks, embedder)
    print(f"语义检索原型：后端 {embedder.name}，已加载 {len(chunks)} 个知识块")

    def ask(q):
        print(f"\n❓ {q}")
        for i, (score, c) in enumerate(index.search(q), 1):
            excerpt = c["text"].replace("\n", " ")[:60]
            print(f"  [{i}] {c['source']}《{c['title']}》相似度 {score:.3f}：{excerpt}…")

    if args:
        ask(" ".join(args))
    else:
        print("自由提问，输入 q 退出。")
        while True:
            try:
                q = input("\n弟弟问：").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in ("q", "quit", "exit"):
                break
            ask(q)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
