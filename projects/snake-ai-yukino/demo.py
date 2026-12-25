"""演示模式：看智能体玩雪乃贪吃蛇（文字版）。

用法：
    python3 demo.py                 # Q-learning 智能体（需先运行 train.py）
    python3 demo.py --agent rule    # BFS 规则算法
    python3 demo.py --fast          # 不清屏、不等待，快速跑完并只报结果
    python3 demo.py --seed 7 --speed 0.2
"""
import argparse
import os
import time

from agents import QLearningAgent, RuleAgent
from snake_env import SnakeEnv

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description='演示雪乃贪吃蛇智能体')
    parser.add_argument('--agent', choices=['rl', 'rule'], default='rl')
    parser.add_argument('--seed', type=int, default=20261225)
    parser.add_argument('--speed', type=float, default=0.15, help='每步间隔秒数')
    parser.add_argument('--fast', action='store_true', help='快速模式，只报结果')
    args = parser.parse_args()

    env = SnakeEnv(seed=args.seed)
    if args.agent == 'rl':
        agent = QLearningAgent()
        q_path = os.path.join(HERE, 'q_table.json')
        if not os.path.exists(q_path):
            print('还没有 q_table.json，请先运行 python3 train.py 训练。')
            return
        agent.load(q_path)
        act = lambda state: agent.act(state, greedy=True)
        name = 'Q-learning 智能体（雪乃）'
    else:
        rule = RuleAgent()
        act = lambda state: rule.act_env(env)
        name = 'BFS 规则算法'

    state = env.state()
    while not env.done:
        if not args.fast:
            os.system('cls' if os.name == 'nt' else 'clear')
            print(f'=== {name} ===')
            print(env.render())
            time.sleep(args.speed)
        state, _, _ = env.step(act(state))

    print(env.render())
    print(f'{name} 本局吃到 {env.score} 颗莲子，存活 {env.steps} 步。')


if __name__ == '__main__':
    main()
