"""Tkinter logs īsam, animētam Q-learning treniņam; palaist bez argumentiem."""
import random
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from snake_env import ACTIONS, DIRECTIONS, SnakeEnv, basic_features, next_cell  # noqa: E402
from train import choose_action, q_values, state_key  # noqa: E402

SEED = 42
TOTAL_GAMES = 500
CELL = 25
BG = "#171d25"
FLOOR = "#222b35"
WALL = "#536273"
SNAKE = "#48bd78"
APPLE = "#ff5d63"


class LiveTrainer:
    def __init__(self, root):
        self.root = root
        root.title("Enia — čūskas Q-learning demonstrācija")
        root.configure(bg=BG)
        self.rng = random.Random(SEED)
        self.table = {}
        self.game_no = 0
        self.epsilon = 0.9
        self.best = 0
        self.scores = []
        self.paused = False
        self.map_label = tk.StringVar(value="karte_1")
        self.speed_label = tk.StringVar(value="Ātri")
        self.map_names = ["karte_1", "karte_2", "karte_3", "karte_4", "karte_5", "Mana karte"]
        self.map_paths = {name: name for name in self.map_names[:-1]}
        self.map_paths["Mana karte"] = str((HERE / "karte").resolve())
        self.env = SnakeEnv(self.map_paths[self.map_label.get()], seed=10_000)
        self._build()
        self._draw()
        root.after(100, self._tick)

    def _build(self):
        controls = tk.Frame(self.root, bg=BG, padx=10, pady=8)
        controls.pack(fill="x")
        tk.Label(controls, text="Karte:", fg="white", bg=BG).pack(side="left")
        maps = ttk.Combobox(controls, textvariable=self.map_label, values=self.map_names,
                            width=14, state="readonly")
        maps.pack(side="left", padx=(4, 14))
        maps.bind("<<ComboboxSelected>>", self._map_changed)
        tk.Label(controls, text="Ātrums:", fg="white", bg=BG).pack(side="left")
        speeds = ttk.Combobox(controls, textvariable=self.speed_label,
                              values=("Lēni", "Vidēji", "Ātri"), width=10, state="readonly")
        speeds.pack(side="left", padx=(4, 14))
        ttk.Button(controls, text="Pauze / turpināt", command=self._toggle).pack(side="left")
        self.status = tk.Label(controls, text="", fg="#e7edf4", bg=BG, font=("Segoe UI", 10, "bold"))
        self.status.pack(side="right", padx=8)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.board = tk.Canvas(body, width=400, height=400, bg=FLOOR,
                               highlightthickness=0)
        self.board.pack(side="left", padx=(0, 12))
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)
        self.chart = tk.Canvas(right, width=610, height=400, bg="#202832",
                               highlightthickness=0)
        self.chart.pack(fill="both", expand=True)
        self.note = tk.Label(right, text="Q-learning: apbalvojums par ābolu, sods par sadursmi.",
                             fg="#bdc8d4", bg=BG, wraplength=600, justify="left")
        self.note.pack(anchor="w", pady=(8, 0))

    def _map_changed(self, _event=None):
        self.env = SnakeEnv(self.map_paths[self.map_label.get()], seed=10_000 + self.game_no)
        self._draw()

    def _toggle(self):
        self.paused = not self.paused

    def _speed(self):
        return {"Lēni": (1, 120), "Vidēji": (12, 45), "Ātri": (160, 12)}[self.speed_label.get()]

    def _step(self):
        view = self.env.view()
        feature_set = "distance"
        key = state_key(view, feature_set)
        action = choose_action(self.table, key, self.epsilon, self.rng)
        old_phi = self._potential(view)
        next_view, reward, done = self.env.step(action)
        reward += 0.92 * self._potential(next_view) - old_phi
        values = q_values(self.table, key)
        future = 0.0 if done else max(q_values(self.table, state_key(next_view, feature_set)))
        values[action] += 0.12 * (reward + 0.92 * future - values[action])
        if done:
            self.scores.append(self.env.score)
            self.best = max(self.best, self.env.score)
            self.game_no += 1
            self.epsilon = max(0.08, 0.9 - 0.82 * self.game_no / TOTAL_GAMES)
            self.env = SnakeEnv(self.map_paths[self.map_label.get()], seed=10_000 + self.game_no)

    @staticmethod
    def _potential(view):
        if view.food is None:
            return 0.0
        hr, hc = view.snake[0]
        fr, fc = view.food
        return -(abs(hr - fr) + abs(hc - fc)) / (view.height + view.width)

    def _tick(self):
        steps, delay = self._speed()
        if not self.paused and self.game_no < TOTAL_GAMES:
            for _ in range(steps):
                self._step()
                if self.game_no >= TOTAL_GAMES:
                    break
        self._draw()
        if self.game_no >= TOTAL_GAMES:
            self.note.configure(text="Ātrais treniņš pabeigts. Q tabula ir tikai demonstrācijai; "
                                      "pilnā tabula tiek trenēta ar train.py.")
            return
        self.root.after(delay, self._tick)

    def _draw(self):
        self.board.delete("all")
        view = self.env.view()
        offset = 0
        for r in range(view.height):
            for c in range(view.width):
                x0, y0 = offset + c * CELL, offset + r * CELL
                x1, y1 = x0 + CELL, y0 + CELL
                color = WALL if (r, c) in view.walls else FLOOR
                self.board.create_rectangle(x0, y0, x1, y1, fill=color,
                                            outline="#2d3742", width=1)
        if view.food is not None:
            r, c = view.food
            pad = 5
            self.board.create_oval(c * CELL + pad, r * CELL + pad,
                                   (c + 1) * CELL - pad, (r + 1) * CELL - pad,
                                   fill=APPLE, outline="")
        for i, (r, c) in enumerate(view.snake):
            pad = 2 if i == 0 else 4
            color = "#8df0ad" if i == 0 else SNAKE
            self.board.create_rectangle(c * CELL + pad, r * CELL + pad,
                                        (c + 1) * CELL - pad, (r + 1) * CELL - pad,
                                        fill=color, outline="")
        average = sum(self.scores[-50:]) / len(self.scores[-50:]) if self.scores else 0.0
        self.status.configure(text=f"Spēle {min(self.game_no + 1, TOTAL_GAMES)}/{TOTAL_GAMES}   "
                                   f"ε={self.epsilon:.2f}   Āboli={self.env.score}   "
                                   f"Labākais={self.best}   Vidējais(50)={average:.1f}")
        self._draw_curve()

    def _draw_curve(self):
        self.chart.delete("all")
        width = max(500, self.chart.winfo_width())
        height = max(300, self.chart.winfo_height())
        left, right, top, bottom = 48, width - 18, 30, height - 38
        self.chart.create_text(width / 2, 14, text="Āboli spēlē un slīdošais vidējais (50)",
                               fill="#e6edf5", font=("Segoe UI", 11, "bold"))
        self.chart.create_line(left, top, left, bottom, fill="#758394")
        self.chart.create_line(left, bottom, right, bottom, fill="#758394")
        if not self.scores:
            return
        maximum = max(1, max(self.scores))
        averaged = [sum(self.scores[max(0, i - 49):i + 1]) / len(self.scores[max(0, i - 49):i + 1])
                    for i in range(len(self.scores))]
        def points(values):
            output = []
            for i, value in enumerate(values):
                x = left + i / max(1, TOTAL_GAMES - 1) * (right - left)
                y = bottom - value / maximum * (bottom - top)
                output.extend((x, y))
            return output
        self.chart.create_line(*points(self.scores), fill="#8190a0", width=1)
        self.chart.create_line(*points(averaged), fill="#57d39b", width=2)
        self.chart.create_text(left, height - 12, text="1", fill="#aeb9c4", anchor="w")
        self.chart.create_text(right, height - 12, text=str(len(self.scores)),
                               fill="#aeb9c4", anchor="e")


def main():
    random.seed(SEED)
    root = tk.Tk()
    LiveTrainer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
