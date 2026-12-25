"""训练 Q-learning 智能体，并与规则基线、未训练智能体做公平对比。

用法：
    python3 train.py                # 默认训练 20000 局
    python3 train.py --episodes 5000

输出：
    learning_curve.csv  每 500 局的平均分/最高分/epsilon（学习曲线数据）
    q_table.json        训练好的 Q 表（demo.py 加载）
    results.txt         对比结果文本
"""
import argparse
import csv
import os
import time

from agents import QLearningAgent, RuleAgent, evaluate
from snake_env import SnakeEnv

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description='训练雪乃贪吃蛇 Q-learning 智能体')
    parser.add_argument('--episodes', type=int, default=20000)
    parser.add_argument('--eval-episodes', type=int, default=200)
    args = parser.parse_args()

    # ---- 训练前评测：未训练（Q 全零，贪心即永远直行）与随机策略 ----
    untrained = QLearningAgent()
    pre_avg, pre_max, pre_steps = evaluate(
        lambda env, s: untrained.act(s, greedy=True), args.eval_episodes)
    print(f'[训练前] 未训练智能体: 平均 {pre_avg:.2f} 莲子, 最高 {pre_max}, '
          f'平均存活 {pre_steps:.1f} 步')

    # ---- 训练 ----
    agent = QLearningAgent(alpha=0.1, gamma=0.9, epsilon=1.0,
                           epsilon_min=0.01, epsilon_decay=0.9995, seed=42)
    curve_rows = []
    window = []
    t0 = time.time()
    for ep in range(1, args.episodes + 1):
        env = SnakeEnv(seed=ep)
        state = env.state()
        while not env.done:
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state
        agent.decay_epsilon()
        window.append(env.score)
        if ep % 500 == 0:
            avg = sum(window) / len(window)
            curve_rows.append({'episode': ep, 'avg_score_500': round(avg, 3),
                               'max_score_500': max(window),
                               'epsilon': round(agent.epsilon, 4)})
            print(f'第 {ep:>6} 局: 近500局平均 {avg:.2f} 莲子, '
                  f'最高 {max(window)}, epsilon={agent.epsilon:.3f}')
            window = []
    train_seconds = time.time() - t0
    print(f'训练完成: {args.episodes} 局用时 {train_seconds:.1f} 秒')

    # ---- 训练后评测（与训练前同一批种子）----
    rl_avg, rl_max, rl_steps = evaluate(
        lambda env, s: agent.act(s, greedy=True), args.eval_episodes)
    rule = RuleAgent()
    rule_avg, rule_max, rule_steps = evaluate(
        lambda env, s: rule.act_env(env), args.eval_episodes)

    print(f'[训练后] Q-learning:   平均 {rl_avg:.2f} 莲子, 最高 {rl_max}, '
          f'平均存活 {rl_steps:.1f} 步')
    print(f'[基线]   BFS 规则算法: 平均 {rule_avg:.2f} 莲子, 最高 {rule_max}, '
          f'平均存活 {rule_steps:.1f} 步')

    # ---- 保存产物 ----
    with open(os.path.join(HERE, 'learning_curve.csv'), 'w', newline='',
              encoding='utf-8') as f:
        writer = csv.DictWriter(
            f, fieldnames=['episode', 'avg_score_500', 'max_score_500', 'epsilon'])
        writer.writeheader()
        writer.writerows(curve_rows)
    agent.save(os.path.join(HERE, 'q_table.json'))

    results = (
        f'评测局数: {args.eval_episodes}（固定种子集, 12x12 棋盘）\n'
        f'训练局数: {args.episodes}, 训练用时: {train_seconds:.1f} 秒\n'
        f'未训练智能体: 平均 {pre_avg:.2f} 莲子, 最高 {pre_max}, 平均存活 {pre_steps:.1f} 步\n'
        f'Q-learning:   平均 {rl_avg:.2f} 莲子, 最高 {rl_max}, 平均存活 {rl_steps:.1f} 步\n'
        f'BFS 规则算法: 平均 {rule_avg:.2f} 莲子, 最高 {rule_max}, 平均存活 {rule_steps:.1f} 步\n'
    )
    with open(os.path.join(HERE, 'results.txt'), 'w', encoding='utf-8') as f:
        f.write(results)
    print('已保存 learning_curve.csv / q_table.json / results.txt')


if __name__ == '__main__':
    main()
