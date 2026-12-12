"""Open an animated, genuinely learning Snake policy."""

import tkinter as tk
from collections import deque
from tkinter import ttk

from train import CONFIGS, CUSTOM, MAPS
from snake_env import SEED, SnakeEnv

BG = "#142028"
PANEL = "#21323b"
STAGE = "#101a20"
FG = "#eaf6ef"
MUTED = "#b0c5c6"
MINT = "#9ce3b8"
APPLE = "#ec9879"
ROUNDS = 1000
MAP_NAMES = dict(zip(MAPS, ("1 · Brīvs laukums", "2 · Viena siena", "3 · Šķēršļi", "4 · Četras istabas", "5 · Serpentīns")))
MAP_NAMES[CUSTOM] = "Mana karte"


class Window:
    def __init__(self, root):
        self.root = root
        root.title("Circuit Q | Čūska, kas mācās")
        root.geometry("1000x685")
        root.minsize(790, 560)
        root.configure(bg=BG)
        self.map = tk.StringVar(value=MAP_NAMES[MAPS[0]])
        self.speed = tk.IntVar(value=9)
        self.paused = False
        self.timer = None
        self.progress = tk.IntVar()
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Snake.TCombobox", fieldbackground=PANEL, background=PANEL, arrowcolor=MINT, padding=6)
        style.map("Snake.TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", FG)])
        style.configure("Snake.Horizontal.TProgressbar", background=MINT, troughcolor=STAGE, bordercolor=PANEL)
        header = tk.Frame(root, bg=BG)
        header.pack(fill="x", padx=22, pady=14)
        tk.Label(header, text="Čūska, kas mācās", bg=BG, fg=FG, font=("Georgia", 27)).pack(side="left")
        self.button(header, "Sākt no jauna", self.reset).pack(side="right", padx=(7, 0))
        self.pause_button = self.button(header, "Pauze", self.toggle, primary=True)
        self.pause_button.pack(side="right", padx=7)
        select = ttk.Combobox(header, textvariable=self.map, values=tuple(MAP_NAMES.values()),
                              style="Snake.TCombobox", state="readonly", width=19)
        select.pack(side="right")
        select.bind("<<ComboboxSelected>>", lambda _: self.reset())

        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=22, pady=(0, 20))
        panel = tk.Frame(body, bg=PANEL, width=260)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        self.board = tk.Canvas(body, bg=STAGE, highlightthickness=0, takefocus=True)
        self.board.pack(side="left", fill="both", expand=True, padx=(0, 12))
        self.board.bind("<Configure>", lambda _: self.draw())
        self.board.bind("<Button-1>", lambda _: self.board.focus_set())
        self.board.bind("<space>", lambda _: self.toggle())
        self.label(panel, "Mācīšanās gaita", font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=14, pady=(13, 2))
        self.stats = self.label(panel, justify="left", font=("Consolas", 11), fg=MUTED)
        self.stats.pack(anchor="w", padx=14, pady=7)
        self.chart = tk.Canvas(panel, width=232, height=123, bg=STAGE, highlightthickness=0)
        self.chart.pack(padx=13, pady=5)
        self.label(panel, "Āboli spēlē · pēdējo 20 vidējais", fg=MUTED).pack(anchor="w", padx=14)
        tk.Scale(panel, from_=1, to=10, orient="horizontal", variable=self.speed,
                 label="Treniņa ātrums", bg=PANEL, fg=FG, troughcolor=STAGE, highlightthickness=0).pack(fill="x", padx=13, pady=8)
        ttk.Progressbar(panel, maximum=ROUNDS, variable=self.progress,
                        style="Snake.Horizontal.TProgressbar").pack(fill="x", padx=14, pady=(2, 5))
        self.status = self.label(panel, fg=MINT, wraplength=230, justify="left")
        self.status.pack(anchor="w", padx=14)
        self.reset()
        self.tick()
        root.protocol("WM_DELETE_WINDOW", self.close)

    @staticmethod
    def label(parent, text="", *, fg=FG, font=("Segoe UI", 10), **options):
        return tk.Label(parent, text=text, bg=PANEL, fg=fg, font=font, **options)

    @staticmethod
    def button(parent, text, command, *, primary=False):
        return tk.Button(parent, text=text, command=command, bg=MINT if primary else PANEL,
                         fg=BG if primary else FG, activebackground="#c9f3da" if primary else "#37535c",
                         activeforeground=BG if primary else FG, highlightthickness=1,
                         highlightbackground=PANEL, highlightcolor=MINT, padx=11, pady=6, bd=0)

    def reset(self):
        self.model = CONFIGS[-1].learner(ROUNDS)
        self.scores = deque(maxlen=150)
        self.best = 0
        self.paused = False
        self.new_episode()
        self.sync()
        self.draw()

    def new_episode(self):
        selected = next(key for key, label in MAP_NAMES.items() if label == self.map.get())
        self.env = SnakeEnv(selected, SEED * 1000 + self.model.count)

    def toggle(self):
        if self.model.count < ROUNDS:
            self.paused = not self.paused
            self.sync()

    def tick(self):
        self.timer = None
        speed = self.speed.get()
        if not self.paused and self.model.count < ROUNDS:
            steps = 1 if speed <= 4 else (speed - 4) ** 3
            for _ in range(steps):
                before = self.env.view()
                action = self.model.action(before, True)
                after, reward, done = self.env.step(action)
                self.model.update(before, action, after, reward, done)
                if done:
                    self.scores.append(self.env.score)
                    self.best = max(self.best, self.env.score)
                    self.model.count += 1
                    if self.model.count == ROUNDS:
                        break
                    self.new_episode()
            self.sync()
            self.draw()
        self.timer = self.root.after(max(20, 260 // speed) if speed < 5 else 22, self.tick)

    def sync(self):
        count = self.model.count
        self.progress.set(count)
        state = "Pabeigts" if count == ROUNDS else "Pauze" if self.paused else "Trenējas"
        self.status.configure(text=f"{state} · {count} / {ROUNDS} spēles")
        self.pause_button.configure(text="Pabeigts" if count == ROUNDS else "Turpināt" if self.paused else "Pauze",
                                    state="disabled" if count == ROUNDS else "normal")

    def draw(self):
        self.board.delete("all")
        env = self.env
        w, h = self.board.winfo_width(), self.board.winfo_height()
        size = min((w - 30) // env.width, (h - 30) // env.height)
        if size < 4:
            return
        x0, y0 = (w - size * env.width) // 2, (h - size * env.height) // 2
        for row in range(env.height):
            for col in range(env.width):
                x, y = x0 + col * size, y0 + row * size
                fill = "#425662" if (row, col) in env.walls else "#20303a" if (row + col) % 2 else "#263b44"
                self.board.create_rectangle(x, y, x + size, y + size, fill=fill, width=0)
        for index, (row, col) in enumerate(env.snake):
            x, y = x0 + col * size, y0 + row * size
            self.board.create_rectangle(x+2, y+2, x+size-2, y+size-2, fill=MINT if index == 0 else "#63a893", width=0)
        if env.food:
            row, col = env.food
            x, y = x0 + col * size, y0 + row * size
            inset = max(1, size // 5)
            self.board.create_oval(x+inset, y+inset, x+size-inset, y+size-inset, fill=APPLE, width=0)
        self.stats.configure(text=f"Āboli    {env.score:>5}\nRekords  {self.best:>5}\nIzpēte ε {self.model.epsilon:>5.2f}")
        self.chart.delete("all")
        scores = list(self.scores)
        scale = max(scores, default=1) or 1
        if not scores:
            self.chart.create_text(116, 61, text="Gaida pirmo rezultātu…", fill=MUTED)
            return
        for y in (16, 63, 110):
            self.chart.create_line(19, y, 223, y, fill="#344951")
        self.chart.create_text(10, 16, text=str(scale), fill=MUTED)
        self.chart.create_text(10, 110, text="0", fill=MUTED)
        points = []
        for index, score in enumerate(scores):
            x = 20 + index * 202 / max(29, len(scores) - 1)
            self.chart.create_line(x, 110, x, 110 - 94 * score / scale, fill="#648881")
            sample = scores[max(0, index - 19):index + 1]
            points.extend((x, 110 - 94 * sum(sample) / len(sample) / scale))
        if len(points) > 2:
            self.chart.create_line(*points, fill=MINT, width=2)

    def close(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    Window(root)
    root.mainloop()
