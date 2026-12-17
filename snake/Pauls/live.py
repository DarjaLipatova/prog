import random
import sys
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snake_env import ACTIONS, SEED, SnakeEnv, basic_features, is_deadly, next_cell


class LiveTraining:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Čūskas mācīšanās")
        self.map_name = "karte_1"
        self.env = SnakeEnv(self.map_name, SEED)
        self.view = self.env.reset()
        self.episode = 0
        self.best = 0
        self.delay = 20
        self.running = True
        self.q_table = {}
        self.rng = random.Random(SEED)
        self.scores = []
        self.epsilon = 1.0

        control = tk.Frame(self.root)
        control.pack(side=tk.TOP, fill=tk.X)
        tk.Label(control, text="Karte:").pack(side=tk.LEFT)
        self.map_var = tk.StringVar(value=self.map_name)
        tk.OptionMenu(control, self.map_var, "karte_1", "karte_2", "karte_3",
                      command=self.change_map).pack(side=tk.LEFT)
        tk.Button(control, text="Lēni", command=lambda: setattr(self, "delay", 150)).pack(side=tk.LEFT)
        tk.Button(control, text="Ātri", command=lambda: setattr(self, "delay", 5)).pack(side=tk.LEFT)

        self.canvas = tk.Canvas(self.root, width=640, height=640, bg="white")
        self.canvas.pack(side=tk.LEFT)
        self.info = tk.Label(self.root, justify=tk.LEFT, font=("Consolas", 12), width=28)
        self.info.pack(side=tk.LEFT, padx=10)
        self.chart = tk.Canvas(self.root, width=280, height=180, bg="white")
        self.chart.place(x=660, y=450)
        self.draw()
        self.root.after(self.delay, self.tick)

    def state_features(self, view):
        features = list(basic_features(view))
        for action in ACTIONS:
            cell = next_cell(view, action)
            distance = 0
            while distance < 6:
                if is_deadly(view, cell):
                    break
                distance += 1
                dr = cell[0] - view.snake[0][0]
                dc = cell[1] - view.snake[0][1]
                if abs(dr) + abs(dc) >= 6:
                    break
                row_delta = 1 if dr > 0 else (-1 if dr < 0 else 0)
                col_delta = 1 if dc > 0 else (-1 if dc < 0 else 0)
                cell = (cell[0] + row_delta, cell[1] + col_delta)
            features.append(min(distance, 6))
        return tuple(features)

    def choose_action(self, state):
        if self.rng.random() < self.epsilon:
            return self.rng.choice(ACTIONS)
        values = self.q_table.setdefault(state, [0.0, 0.0, 0.0])
        best = max(values)
        return self.rng.choice([i for i, value in enumerate(values) if value == best])

    def draw_chart(self):
        self.chart.delete("all")
        if not self.scores:
            return
        width, height = 280, 180
        maximum = max(self.scores)
        maximum = max(maximum, 1)
        points = []
        for i, score in enumerate(self.scores[-50:]):
            x = i * width / 49
            y = height - 20 - score * (height - 30) / maximum
            points.append((x, y))
        for i in range(len(points) - 1):
            self.chart.create_line(points[i][0], points[i][1],
                                   points[i + 1][0], points[i + 1][1],
                                   fill="#1976d2", width=2)

    def change_map(self, name):
        self.map_name = name
        self.env = SnakeEnv(name, SEED + self.episode)
        self.view = self.env.reset()
        self.episode = 0
        self.best = 0

    def draw(self):
        self.canvas.delete("all")
        cell = 640 / self.env.height
        for row in range(self.env.height):
            for col in range(self.env.width):
                x1, y1 = col * cell, row * cell
                x2, y2 = x1 + cell, y1 + cell
                fill = "#333333" if (row, col) in self.env.walls else "#f7f7f7"
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline="#dddddd")
        if self.env.food:
            r, c = self.env.food
            self.canvas.create_oval(c * cell + 4, r * cell + 4,
                                    (c + 1) * cell - 4, (r + 1) * cell - 4,
                                    fill="#e53935")
        for index, (r, c) in enumerate(self.env.snake):
            color = "#43a047" if index else "#1b5e20"
            self.canvas.create_rectangle(c * cell + 2, r * cell + 2,
                                         (c + 1) * cell - 2, (r + 1) * cell - 2,
                                         fill=color)

    def tick(self):
        if self.running:
            state = self.state_features(self.view)
            action = self.choose_action(state)
            next_view, reward, done = self.env.step(action)
            next_state = self.state_features(next_view)
            values = self.q_table.setdefault(state, [0.0, 0.0, 0.0])
            next_values = self.q_table.setdefault(next_state, [0.0, 0.0, 0.0])
            target = reward if done else reward + 0.97 * max(next_values)
            values[action] += 0.15 * (target - values[action])
            self.view = next_view
            self.draw()
            self.best = max(self.best, self.env.score)
            self.info.config(
                text=f"Spēle: {self.episode + 1}\n"
                     f"Āboli: {self.env.score}\n"
                     f"Labākais: {self.best}\n"
                     f"Karte: {self.map_name}\n"
                     f"epsilon: {self.epsilon:.3f}"
            )
            if done:
                self.scores.append(self.env.score)
                self.draw_chart()
                self.episode += 1
                self.epsilon = max(0.03, 1.0 - self.episode / 3000)
                self.env = SnakeEnv(self.map_name, SEED + self.episode)
                self.view = self.env.reset()
        self.root.after(self.delay, self.tick)

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    LiveTraining().run()
