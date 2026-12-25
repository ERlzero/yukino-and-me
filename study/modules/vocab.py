#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单词陪背（考研核心词 62 个 + 错词本）
用法：
  python3 modules/vocab.py            # 交互抽背（随机 10 个，错词加权）
  python3 modules/vocab.py --demo     # 自动演示（预设作答，验证错词记录）
  python3 modules/vocab.py --list     # 查看词表
错词记录到同目录 wrong_words.json（本地文件，不建议提交到公开仓库）。
"""
import json
import random
import sys
from pathlib import Path

# 考研核心高频词：英文 -> 中文释义（62 词）
WORDS = {
    "abandon": "放弃；抛弃", "abstract": "抽象的；摘要", "academic": "学术的",
    "access": "通道；访问", "accommodate": "容纳；适应", "accompany": "陪伴；伴随",
    "accomplish": "完成；实现", "account": "账户；解释；占比", "accumulate": "积累",
    "accurate": "准确的", "achieve": "实现；达到", "acknowledge": "承认；致谢",
    "acquire": "获得；习得", "adapt": "适应；改编", "adequate": "足够的",
    "adjust": "调整", "administration": "管理；行政", "adopt": "采纳；收养",
    "advance": "前进；进步；预先", "advantage": "优势", "advocate": "提倡；拥护者",
    "affect": "影响", "afford": "负担得起；提供", "agency": "机构；代理",
    "agenda": "议程", "allocate": "分配", "allowance": "津贴；允许",
    "alternative": "可替代的；选择", "ambiguous": "模棱两可的", "ambitious": "有雄心的",
    "analysis": "分析", "ancient": "古代的", "annual": "每年的",
    "anticipate": "预期；预料", "apparent": "明显的", "appeal": "呼吁；吸引力",
    "approach": "方法；接近", "appropriate": "适当的", "approve": "批准；赞成",
    "approximate": "大约的；近似", "architecture": "建筑；架构", "argument": "论点；争论",
    "arise": "出现；产生", "aspect": "方面", "assess": "评估",
    "assign": "分配；指派", "assist": "协助", "associate": "联系；伙伴",
    "assume": "假设；承担", "assure": "保证；使确信", "attach": "附上；依恋",
    "attempt": "尝试", "attitude": "态度", "attribute": "属性；归因于",
    "audience": "观众；听众", "authority": "权威；当局", "available": "可获得的；有空的",
    "average": "平均的", "avoid": "避免", "aware": "意识到的",
    "benefit": "益处；受益", "crucial": "至关重要的",
}

WRONG_FILE = Path(__file__).resolve().parent / "wrong_words.json"


def load_wrong():
    if WRONG_FILE.exists():
        try:
            return json.loads(WRONG_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_wrong(wrong):
    WRONG_FILE.write_text(json.dumps(wrong, ensure_ascii=False, indent=2),
                          encoding="utf-8")


def pick_words(n=10, seed=None):
    """错词加权抽样：错过越多次，被抽中概率越高（简易间隔重复）。"""
    rng = random.Random(seed)
    wrong = load_wrong()
    pool = list(WORDS)
    weights = [1 + 2 * wrong.get(w, {}).get("count", 0) for w in pool]
    picked = []
    while len(picked) < min(n, len(pool)):
        w = rng.choices(pool, weights=weights, k=1)[0]
        if w not in picked:
            picked.append(w)
    return picked


def check(word, user_meaning):
    """释义包含任一关键词即算对（宽松判定，重在回忆）。"""
    keys = [k for k in WORDS[word].replace("；", " ").split() if k]
    return any(k in user_meaning or user_meaning in k for k in keys) and bool(user_meaning.strip())


def run(answers=None, seed=42):
    words = pick_words(10, seed=seed)
    wrong = load_wrong()
    correct = 0
    print(f"📚 单词抽背开始：共 {len(words)} 个（词表 {len(WORDS)} 词，错词加权）")
    for i, w in enumerate(words):
        if answers is not None:
            ans = answers[i] if i < len(answers) else ""
            print(f"\n{i+1}. {w} -> 你的回答：{ans}（演示预设）")
        else:
            try:
                ans = input(f"\n{i+1}. {w} 的中文释义：").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n抽背中断。")
                break
        if check(w, ans):
            correct += 1
            print(f"✅ 对啦！{w}：{WORDS[w]}")
            if w in wrong:  # 答对后错词计数减一，清零移出
                wrong[w]["count"] -= 1
                if wrong[w]["count"] <= 0:
                    del wrong[w]
        else:
            print(f"❌ 记一下：{w}：{WORDS[w]}（已记入错词本）")
            entry = wrong.setdefault(w, {"meaning": WORDS[w], "count": 0})
            entry["count"] += 1
    save_wrong(wrong)
    print(f"\n🏁 本轮 {correct}/{len(words)} 正确；错词本现有 {len(wrong)} 个词："
          f"{'、'.join(wrong) if wrong else '（空）'}")
    return correct


if __name__ == "__main__":
    if "--list" in sys.argv:
        for w, m in WORDS.items():
            print(f"{w}: {m}")
        print(f"共 {len(WORDS)} 词")
    elif "--demo" in sys.argv:
        # 演示：先看抽中哪些词，前 7 个答对、后 3 个故意答错
        demo_words = pick_words(10, seed=42)
        answers = [WORDS[w].split("；")[0] for w in demo_words[:7]] + ["不知道"] * 3
        run(answers=answers, seed=42)
    else:
        run(seed=None)
