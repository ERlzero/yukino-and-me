"""雪乃贪吃蛇环境（纯标准库）。

主题：蛇头是「雪」，食物是「莲」（莲子），蛇身是雪花轨迹。
动作空间为相对动作：0=直行，1=右转，2=左转。
状态为 11 个布尔特征（经典贪吃蛇 RL 特征设计）：
  危险（直/右/左前方一格是否会撞）、当前方向（4）、食物相对方位（4）
共 2^11 = 2048 个离散状态，适合表格型 Q-learning 在弱电脑上秒级训练。
"""
import random

# 方向向量：上、右、下、左
DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]


class SnakeEnv:
    def __init__(self, width=12, height=12, seed=None, max_steps=400):
        self.width = width
        self.height = height
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.rng = random.Random(seed)
        cx, cy = self.width // 2, self.height // 2
        # 蛇身从头到尾，初始朝右，长度 3
        self.snake = [(cx, cy), (cx - 1, cy), (cx - 2, cy)]
        self.direction = 1  # 右
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.done = False
        self._place_food()
        return self.state()

    def _place_food(self):
        empty = [(x, y) for x in range(self.width) for y in range(self.height)
                 if (x, y) not in self.snake]
        self.food = self.rng.choice(empty) if empty else None

    def _is_collision(self, point):
        x, y = point
        if x < 0 or y < 0 or x >= self.width or y >= self.height:
            return True
        # 尾巴下一格会移走，所以不算身体（吃食时除外，近似处理可接受）
        return point in self.snake[:-1]

    def state(self):
        """11 位布尔特征编码为 0..2047 的整数。"""
        head = self.snake[0]
        d = self.direction
        # 相对方向：直、右、左
        rel = [d, (d + 1) % 4, (d - 1) % 4]
        danger = []
        for rd in rel:
            dx, dy = DIRS[rd]
            danger.append(self._is_collision((head[0] + dx, head[1] + dy)))
        dir_onehot = [d == i for i in range(4)]
        fx, fy = self.food if self.food else head
        food_dir = [fy < head[1], fx > head[0], fy > head[1], fx < head[0]]
        bits = danger + dir_onehot + food_dir
        code = 0
        for b in bits:
            code = (code << 1) | int(b)
        return code

    def step(self, action):
        """action: 0 直行 / 1 右转 / 2 左转。返回 (state, reward, done)。"""
        if self.done:
            return self.state(), 0.0, True
        if action == 1:
            self.direction = (self.direction + 1) % 4
        elif action == 2:
            self.direction = (self.direction - 1) % 4
        dx, dy = DIRS[self.direction]
        head = self.snake[0]
        new_head = (head[0] + dx, head[1] + dy)
        self.steps += 1
        self.steps_since_food += 1

        # 撞墙/撞身
        if self._is_collision(new_head):
            self.done = True
            return self.state(), -10.0, True

        old_dist = abs(head[0] - self.food[0]) + abs(head[1] - self.food[1])
        self.snake.insert(0, new_head)

        if new_head == self.food:
            self.score += 1
            self.steps_since_food = 0
            self._place_food()
            if self.food is None:  # 填满棋盘
                self.done = True
            return self.state(), 10.0, self.done

        self.snake.pop()
        new_dist = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])
        # 靠近食物 +1，远离 -1，再加一点步数惩罚鼓励速战速决
        reward = (1.0 if new_dist < old_dist else -1.0) - 0.05

        # 太久没吃到莲子判定饿死，防止原地绕圈刷分
        if self.steps_since_food > 100 or self.steps >= self.max_steps:
            self.done = True
        return self.state(), reward, self.done

    def render(self):
        """文字版画面：雪=蛇头，o=蛇身，莲=莲子，.=空地。"""
        grid = [['.'] * self.width for _ in range(self.height)]
        if self.food:
            grid[self.food[1]][self.food[0]] = '莲'
        for i, (x, y) in enumerate(self.snake):
            grid[y][x] = '雪' if i == 0 else 'o'
        border = '+' + '--' * self.width + '+'
        lines = [border]
        for row in grid:
            lines.append('|' + ' '.join(row) + '|')
        lines.append(border)
        lines.append(f'莲子: {self.score}  步数: {self.steps}')
        return '\n'.join(lines)
