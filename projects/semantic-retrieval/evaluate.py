#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
30 题评测：TF-IDF（study/app.py 现有实现，含口语同义词扩展）
        vs 向量检索（semantic.py，嵌入后端可插拔）

指标：Hit@1（第一条就命中期望章节）、Hit@3（前三条含期望章节）、
      MRR（期望章节排名倒数的均值，越接近 1 越好）。
评测集 eval_questions.json：30 题，含直接提问/口语/同义改写三类，
每题标注唯一期望章节标题。注意小样本（18 个知识块）下数字只作相对参考。

用法：
  python3 evaluate.py                # auto 后端（无 ST 时自动降级）
  python3 evaluate.py --backend st   # 装好 sentence-transformers 后跑真语义
运行后打印表格，并把报告写入 evaluation_report.md。
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from embedder import get_embedder  # noqa: E402
from semantic import DATA_DIR, VectorIndex, load_chunks  # noqa: E402


def load_tfidf_index(chunks):
    """直接复用 study/app.py 的 TfidfIndex，保证对比的是现有真实实现。"""
    app_path = HERE / ".." / ".." / "study" / "app.py"
    spec = importlib.util.spec_from_file_location("study_app", app_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TfidfIndex(chunks)


def rank_of(hits, expect_title):
    for i, (_, c) in enumerate(hits, 1):
        if c["title"] == expect_title:
            return i
    return None


def evaluate(index, questions, top_k=5):
    ranks = []
    for item in questions:
        hits = index.search(item["q"], top_k=top_k)
        ranks.append(rank_of(hits, item["expect"]))
    n = len(questions)
    return {
        "hit1": sum(1 for r in ranks if r == 1) / n,
        "hit3": sum(1 for r in ranks if r is not None and r <= 3) / n,
        "mrr": sum(1.0 / r for r in ranks if r) / n,
        "ranks": ranks,
    }


def main(argv):
    backend = "auto"
    if argv[:1] == ["--backend"]:
        backend = argv[1]
    chunks = load_chunks(DATA_DIR)
    questions = json.loads((HERE / "eval_questions.json").read_text(encoding="utf-8"))
    embedder = get_embedder(backend)
    tfidf = evaluate(load_tfidf_index(chunks), questions)
    vector = evaluate(VectorIndex(chunks, embedder), questions)

    lines = []
    lines.append("# 评测报告：TF-IDF vs 向量检索")
    lines.append("")
    lines.append(f"- 资料：study/data 共 {len(chunks)} 个知识块；评测集 {len(questions)} 题"
                 "（直接/口语/同义改写）")
    lines.append(f"- TF-IDF：study/app.py 现有实现（含口语同义词扩展）")
    lines.append(f"- 向量检索后端：{embedder.name}")
    if "降级" in embedder.name:
        lines.append("- ⚠️ 本次向量后端是标准库字符 n-gram 降级版（字面匹配向量化），"
                     "不是真语义模型；装 sentence-transformers 后重跑 --backend st "
                     "才是语义检索的真实水平。")
    lines.append("")
    lines.append("| 方法 | Hit@1 | Hit@3 | MRR |")
    lines.append("|---|---|---|---|")
    for name, r in [("TF-IDF（含同义词扩展）", tfidf),
                    (f"向量检索（{embedder.name}）", vector)]:
        lines.append(f"| {name} | {r['hit1']:.1%} | {r['hit3']:.1%} | {r['mrr']:.3f} |")
    lines.append("")
    lines.append("## 逐题排名（期望章节排第几，— 表示前 5 未命中）")
    lines.append("")
    lines.append("| # | 问题 | 类型 | 期望章节 | TF-IDF | 向量 |")
    lines.append("|---|---|---|---|---|---|")
    for i, (item, rt, rv) in enumerate(
            zip(questions, tfidf["ranks"], vector["ranks"]), 1):
        fmt = lambda r: str(r) if r else "—"  # noqa: E731
        lines.append(f"| {i} | {item['q']} | {item['type']} | {item['expect']} "
                     f"| {fmt(rt)} | {fmt(rv)} |")
    report = "\n".join(lines) + "\n"
    (HERE / "evaluation_report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"报告已写入 {HERE / 'evaluation_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
