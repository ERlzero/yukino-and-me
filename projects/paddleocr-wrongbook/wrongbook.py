#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
雪乃错题本 · Yukino Wrong-Question Book
参考 PaddleOCR (https://github.com/PaddlePaddle/PaddleOCR, Apache-2.0) 的应用方式做复刻改造，
不照抄其代码。OCR 层可插拔：装有 PaddleOCR 时识别图片，否则降级为手动/示例文本模式，
保证零依赖也能跑通完整链路：录入 → 知识点归类 → 本地 JSON → 检索/复习 → 导出 Markdown。
"""
import argparse, json, os, re, sys
from datetime import date

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "wrongbook.json")

# ---------- 知识点归类：关键词规则（可扩展） ----------
RULES = [
    ("高等数学/微积分", ["极限", "导数", "微分", "积分", "定积分", "不定积分", "级数", "泰勒", "洛必达", "偏导", "二重积分", "微分方程"]),
    ("线性代数", ["矩阵", "行列式", "特征值", "特征向量", "线性方程组", "秩", "向量组", "二次型"]),
    ("概率统计", ["概率", "随机变量", "期望", "方差", "分布", "贝叶斯", "假设检验", "大数定律"]),
    ("计算机网络", ["TCP", "UDP", "子网", "IP", "路由", "DNS", "HTTP", "握手", "挥手", "CSMA", "MAC", "ARP", "拥塞", "滑动窗口"]),
    ("数据结构", ["二叉树", "链表", "栈", "队列", "排序", "查找", "哈希", "图", "堆", "遍历"]),
    ("操作系统", ["进程", "线程", "死锁", "分页", "虚拟内存", "调度", "信号量", "文件系统"]),
    ("计算机组成原理", ["Cache", "流水线", "指令", "浮点", "补码", "总线", "存储器", "CPU"]),
    ("英语", ["阅读理解", "完形", "翻译", "写作", "单词", "长难句", "语法"]),
]

def classify(text):
    scores = []
    for topic, kws in RULES:
        hits = [k for k in kws if k.lower() in text.lower()]
        if hits:
            scores.append((len(hits), topic, hits))
    if not scores:
        return "未分类", []
    scores.sort(reverse=True)
    return scores[0][1], scores[0][2]

# ---------- OCR 可插拔层 ----------
def ocr_image(path):
    """有 PaddleOCR 环境则识别图片；没有则返回 None，由上层降级。"""
    try:
        from paddleocr import PaddleOCR  # type: ignore
    except Exception:
        return None
    ocr = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)
    result = ocr.ocr(path, cls=True)
    lines = []
    for page in result or []:
        for item in page or []:
            lines.append(item[1][0])
    return "\n".join(lines)

# ---------- 存储 ----------
def load():
    if os.path.exists(DB):
        with open(DB, encoding="utf-8") as f:
            return json.load(f)
    return []

def save(items):
    with open(DB, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)

def add(text, source="manual", answer="", note=""):
    topic, hits = classify(text)
    items = load()
    item = {"id": len(items) + 1, "date": str(date.today()), "topic": topic,
            "keywords": hits, "question": text.strip(), "answer": answer,
            "note": note, "source": source, "review_count": 0}
    items.append(item); save(items)
    return item

# ---------- 导出 ----------
def export_md(path):
    items = load()
    by_topic = {}
    for it in items:
        by_topic.setdefault(it["topic"], []).append(it)
    out = ["# 雪乃错题集\n", f"> 共 {len(items)} 道错题，导出于 {date.today()}\n"]
    for topic, group in by_topic.items():
        out.append(f"\n## {topic}（{len(group)} 道）\n")
        for it in group:
            out.append(f"### #{it['id']} · {it['date']} · 复习 {it['review_count']} 次\n")
            out.append(f"**题目**：{it['question']}\n")
            if it["answer"]: out.append(f"**正解**：{it['answer']}\n")
            if it["note"]: out.append(f"**错因**：{it['note']}\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return len(items)

# ---------- 演示 ----------
SAMPLES = [
    ("求极限 lim(x→0) (sin x - x)/x^3，用洛必达或泰勒展开", "泰勒展开 sin x = x - x^3/6 + o(x^3)，结果 -1/6", "忘了泰勒展开系数"),
    ("192.168.1.130/26 的网络地址和广播地址分别是多少？子网掩码是什么？", "网络 .128，广播 .191，掩码 255.255.255.192", "主机位算错"),
    ("TCP 三次握手为什么不能是两次？SYN 消耗序号吗？", "防止旧 SYN 延迟造成资源浪费；SYN 消耗一个序号", "概念混淆"),
    ("矩阵 A 的特征值与特征向量如何求？行列式 |λE-A|=0", "先解特征方程再代回求特征向量", "计算粗心"),
]

def demo():
    if os.path.exists(DB): os.remove(DB)
    print("=== 雪乃错题本演示（零依赖模式）===\n")
    print("[1] OCR 层检测：", "已装 PaddleOCR，可识别图片" if ocr_image.__doc__ and _has_paddle() else "未装 PaddleOCR → 降级为文本录入（链路照常完整）")
    print("\n[2] 录入 4 道示例错题并自动归类：")
    for q, a, n in SAMPLES:
        it = add(q, source="demo", answer=a, note=n)
        print(f"  #{it['id']} [{it['topic']}] 命中关键词 {it['keywords']} ← {q[:28]}…")
    print("\n[3] 按知识点检索「计算机网络」：")
    for it in load():
        if it["topic"] == "计算机网络":
            print(f"  #{it['id']} {it['question']}（正解：{it['answer']}）")
    print("\n[4] 复习列表（按复习次数升序，优先复习没看过的）：")
    for it in sorted(load(), key=lambda x: x["review_count"]):
        print(f"  #{it['id']} [{it['topic']}] 复习{it['review_count']}次 {it['question'][:30]}…")
    out = os.path.join(BASE, "错题集.md")
    n = export_md(out)
    print(f"\n[5] 已导出 Markdown 错题集：{out}（{n} 道）")
    print("\n演示完成。真实使用：python3 wrongbook.py add \"题目文本\" 或 add --image 照片.jpg")

def _has_paddle():
    try:
        import paddleocr  # noqa
        return True
    except Exception:
        return False

def main():
    p = argparse.ArgumentParser(description="雪乃错题本")
    sub = p.add_subparsers(dest="cmd")
    pa = sub.add_parser("add"); pa.add_argument("text", nargs="?", default="")
    pa.add_argument("--image"); pa.add_argument("--answer", default=""); pa.add_argument("--note", default="")
    ps = sub.add_parser("search"); ps.add_argument("topic")
    sub.add_parser("review"); sub.add_parser("list")
    pe = sub.add_parser("export"); pe.add_argument("path", nargs="?", default=os.path.join(BASE, "错题集.md"))
    sub.add_parser("demo")
    a = p.parse_args()
    if a.cmd == "demo" or a.cmd is None:
        demo()
    elif a.cmd == "add":
        text = a.text
        if a.image:
            text = ocr_image(a.image)
            if text is None:
                print("未检测到 PaddleOCR 环境，无法识别图片。请安装（见 README）或改用文本录入：add \"题目文本\"")
                sys.exit(1)
            print("OCR 识别结果：\n", text)
        if not text:
            print("请提供题目文本或 --image 图片路径"); sys.exit(1)
        it = add(text, source=a.image or "manual", answer=a.answer, note=a.note)
        print(f"已录入 #{it['id']}，归类为【{it['topic']}】，关键词 {it['keywords']}")
    elif a.cmd == "search":
        hits = [i for i in load() if a.topic in i["topic"] or a.topic in i["question"]]
        print(f"找到 {len(hits)} 道：")
        for i in hits: print(f"  #{i['id']} [{i['topic']}] {i['question']}")
    elif a.cmd in ("review", "list"):
        for i in sorted(load(), key=lambda x: x["review_count"]):
            print(f"  #{i['id']} [{i['topic']}] 复习{i['review_count']}次 {i['question'][:40]}")
    elif a.cmd == "export":
        print(f"已导出 {export_md(a.path)} 道错题到 {a.path}")

if __name__ == "__main__":
    main()
