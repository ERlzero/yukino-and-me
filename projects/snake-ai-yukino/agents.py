"""两种智能体：表格型 Q-learning（强化学习）与 BFS 规则算法（基线）。

纯标准库实现。Q 表为 2048 状态 x 3 动作，训练在普通电脑上数秒完成。
"""
import json
import random
from collections import deque

from snake_env import DIRS, SnakeEnv

N_STATES = 2048
N_ACTIONS = 3


class QLearningAgent:
    """表格型 Q-learning：Q(s,a) += alpha * (r + gamma*max Q(s') - Q(s,a))"""

    def __init__(self, alpha=0.1, gamma=0.9, epsilon=1.0,
                 epsilon_min=0.01, epsilon_decay=0.9995, seed=0):
        self.q = [[0.0] * N_ACTIONS for _ in range(N_STATES)]
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(seed)

    def act(self, state, greedy=False):
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.randrange(N_ACTIONS)
        row = self.q[state]
        return max(range(N_ACTIONS), key=lambda a: row[a])

    def learn(self, state, action, reward, next_state, done):
        target = reward if done else reward + self.gamma * max(self.q[next_state])
        self.q[state][action] += self.alpha * (target - self.q[state][action])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'q_table': self.q}, f)

    def load(self, path):
        with open(path, encoding='utf-8') as f:
            self.q = json.load(f)['q_table']
        self.epsilon = self.epsilon_min


class RuleAgent:
    """规则基线：BFS 找去莲子的最短路；无路时选活动空间最大的安全方向。"""

    def act_env(self, env: SnakeEnv):
        head = env.snake[0]
        blocked = set(env.snake[:-1])  # 尾巴会移走
        path = self._bfs(env, head, env.food, blocked)
        if path:
            nxt = path[0]
        else:
            nxt = self._safest(env, blocked)
            if nxt is None:
                return 0  # 无路可走，直行赴死
        # 把目标格换算成相对动作
        dx, dy = nxt[0] - head[0], nxt[1] - head[1]
        target_dir = DIRS.index((dx, dy))
        diff = (target_dir - env.direction) % 4
        return {0: 0, 1: 1, 3: 2}.get(diff, 0)  # diff=2 是掉头，不应发生

    def _bfs(self, env, start, goal, blocked):
        if goal is None:
            return None
        queue = deque([start])
        prev = {start: None}
        while queue:
            cur = queue.popleft()
            if cur == goal:
                path = []
                while prev[cur] is not None:
                    path.append(cur)
                    cur = prev[cur]
                return list(reversed(path))
            for dx, dy in DIRS:
                nxt = (cur[0] + dx, cur[1] + dy)
                if nxt in prev or nxt in blocked:
                    continue
                if not (0 <= nxt[0] < env.width and 0 <= nxt[1] < env.height):
                    continue
                prev[nxt] = cur
                queue.append(nxt)
        return None

    def _safest(self, env, blocked):
        head = env.snake[0]
        best, best_space = None, -1
        for dx, dy in DIRS:
            nxt = (head[0] + dx, head[1] + dy)
            if nxt in blocked:
                continue
            if not (0 <= nxt[0] < env.width and 0 <= nxt[1] < env.height):
                continue
            # 洪泛填充估算活动空间，空间越大越不容易把自己堵死
            space = self._flood(env, nxt, blocked)
            if space > best_space:
                best, best_space = nxt, space
        return best

    def _flood(self, env, start, blocked):
        seen = {start}
        queue = deque([start])
        while queue:
            cur = queue.popleft()
            for dx, dy in DIRS:
                nxt = (cur[0] + dx, cur[1] + dy)
                if nxt in seen or nxt in blocked:
                    continue
                if not (0 <= nxt[0] < env.width and 0 <= nxt[1] < env.height):
                    continue
                seen.add(nxt)
                queue.append(nxt)
        return len(seen)


def evaluate(agent_act, episodes=200, seed_start=10000, width=12, height=12):
    """用固定种子集评测，返回 (平均分, 最高分, 平均步数)。

    agent_act(env, state) -> action。所有智能体用同一批种子，保证对比公平。
    """
    scores, steps_list = [], []
    for i in range(episodes):
        env = SnakeEnv(width, height, seed=seed_start + i)
        state = env.state()
        while not env.done:
            state, _, _ = env.step(agent_act(env, state))
        scores.append(env.score)
        steps_list.append(env.steps)
    return (sum(scores) / len(scores), max(scores),
            sum(steps_list) / len(steps_list))
