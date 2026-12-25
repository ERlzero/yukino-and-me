#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
计网闯关（命令行版，6 关）
用法：
  python3 modules/quiz_network.py          # 交互闯关
  python3 modules/quiz_network.py --demo   # 自动演示（用预设答案跑通全流程）
"""
import sys

LEVELS = [
    {
        "title": "第1关 · 子网划分",
        "card": "CIDR 前缀长度 = 掩码中 1 的个数；主机位全 0 是网络地址，全 1 是广播地址。",
        "q": "192.168.1.130/26 的网络地址是？\nA. 192.168.1.0  B. 192.168.1.128  C. 192.168.1.130  D. 192.168.1.192",
        "answer": "B",
        "explain": "/26 每块 64 个地址，130 落在 128~191 块，网络地址 192.168.1.128，广播 192.168.1.191。",
    },
    {
        "title": "第2关 · 子网规划",
        "card": "借 k 位主机位可划出 2^k 个子网，每子网可用主机 2^(主机位)-2。",
        "q": "把 192.168.10.0/24 划成 4 个子网、每网至少 50 台主机，新掩码是？\nA. /25  B. /26  C. /27  D. /28",
        "answer": "B",
        "explain": "借 2 位得 4 个子网，掩码 /26，每网可用主机 2^6-2=62 台 ≥ 50。",
    },
    {
        "title": "第3关 · 最长前缀匹配",
        "card": "路由表多条匹配时，选前缀最长（最具体）的；默认路由 0.0.0.0/0 优先级最低。",
        "q": "路由表：0.0.0.0/0→A，192.168.0.0/16→B，192.168.10.0/24→C，192.168.10.128/25→D。\n目的 192.168.10.200 走哪条？\nA. A  B. B  C. C  D. D",
        "answer": "D",
        "explain": "四条全匹配，/25 前缀最长，选 D。",
    },
    {
        "title": "第4关 · TCP 三次握手",
        "card": "SYN 消耗一个序号，确认号 = 对方序号 + 1。口诀：我来了→我听到了我也来了→我也听到了。",
        "q": "客户端 SYN 的 seq=100，服务端 SYN+ACK 的 ack 应为？服务端 seq=300，客户端第三次 ACK 的 ack 应为？\nA. 100, 300  B. 101, 301  C. 101, 300  D. 100, 301",
        "answer": "B",
        "explain": "SYN 占一个序号，ack = seq+1，故 101 与 301。",
    },
    {
        "title": "第5关 · 四次挥手与 TIME_WAIT",
        "card": "主动关闭方最后进入 TIME_WAIT，等待 2MSL 再关闭。",
        "q": "TIME_WAIT 等待 2MSL 的作用不包括？\nA. 保证最后 ACK 到达  B. 让旧报文消失  C. 加快传输速度  D. 避免旧报文干扰新连接",
        "answer": "C",
        "explain": "TIME_WAIT 是为可靠性与避免旧报文干扰，与速度无关。",
    },
    {
        "title": "第6关 · CSMA/CD",
        "card": "以太网：先听后发、边发边听、冲突停发、随机等待重发；最短帧长 64 字节。",
        "q": "以太网最短帧长 64 字节的目的是？\nA. 节省带宽  B. 保证发送完前能检测到冲突  C. 方便校验  D. 匹配 IP 分组",
        "answer": "B",
        "explain": "帧太短会在冲突信号传回前发完，检测不到冲突；64 字节与争用期对应。",
    },
]


def run(answers=None):
    score = 0
    print("🏰 计网闯关开始！共 6 关，答对过关。")
    for i, lv in enumerate(LEVELS):
        print(f"\n=== {lv['title']} ===")
        print(f"📖 讲解卡：{lv['card']}")
        print(lv["q"])
        if answers is not None:
            choice = answers[i]
            print(f"你的选择：{choice}（演示预设）")
        else:
            try:
                choice = input("你的选择（A/B/C/D）：").strip().upper()
            except (EOFError, KeyboardInterrupt):
                print("\n闯关中断。")
                break
        if choice == lv["answer"]:
            score += 1
            print(f"✅ 过关！{lv['explain']}")
        else:
            print(f"❌ 答错了，正确答案 {lv['answer']}。{lv['explain']}")
    print(f"\n🏁 闯关结束：{score}/{len(LEVELS)} 关通过。"
          + ("全部通关，弟弟厉害！" if score == len(LEVELS) else "错题回笔记再看看，下次全过。"))
    return score


if __name__ == "__main__":
    if "--demo" in sys.argv:
        # 演示：故意第 5 关答错，展示判分与解析
        run(answers=["B", "B", "D", "B", "A", "B"])
    else:
        run()
