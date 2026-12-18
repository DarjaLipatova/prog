"""Animēta mācīšanās: čūska mācās redzamā logā.   Palaišana:  python live.py"""
import tkinter as tk
from tkinter import ttk

from train import MAPS, Learner, label

EPISODES = 2500
BG, FLOOR, WALL = "#0f1420", "#000000", "#2340d8"
HEAD, BODY, APPLE = "#ffd400", "#2fa84f", "#e8364f"
NAMES = [label(m) for m in MAPS]


class App:
    def __init__(self, root):
        self.root = root
        root.title("Čūska mācās (Q-learning)")
        root.configure(bg=BG)
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        ttk.Label(bar, text="Karte:").pack(side="left")
        self.map_var = tk.StringVar(value="karte_2")
        box = ttk.Combobox(bar, textvariable=self.map_var, values=NAMES, state="readonly", width=11)
        box.pack(side="left", padx=4)
        box.bind("<<ComboboxSelected>>", lambda e: self.restart())
        self.btn = ttk.Button(bar, text="Pauze", width=9, command=self.toggle)
        self.btn.pack(side="left", padx=4)
        ttk.Button(bar, text="No jauna", command=self.restart).pack(side="left")
        ttk.Label(bar, text="   Ātrums (lēni ... ātri):").pack(side="left")
        self.speed = tk.DoubleVar(value=80)
        ttk.Scale(bar, from_=0, to=100, variable=self.speed, length=180).pack(side="left", padx=4)
        self.info = ttk.Label(root, padding=(8, 0, 8, 6))
        self.info.pack(fill="x")
        body = ttk.Frame(root)
        body.pack(padx=8, pady=(0, 8))
        self.board = tk.Canvas(body, bg=FLOOR, highlightthickness=0)
        self.board.pack(side="left")
        self.chart = tk.Canvas(body, width=430, height=300, bg="#101826", highlightthickness=0)
        self.chart.pack(side="left", padx=(8, 0), anchor="n")
        self.running = True
        self.restart()
        self.tick()

    def restart(self):
        self.learner = L = Learner([MAPS[NAMES.index(self.map_var.get())]], "own",
                                   alpha=0.05, gamma=0.95, eps=(0.5, 0.01), episodes=EPISODES)
        env = L.env
        self.cell = max(6, min(30, 560 // max(env.height, env.width)))
        c = self.cell
        self.board.config(width=env.width * c, height=env.height * c)
        self.board.delete("all")
        for r, k in env.walls:
            self.board.create_rectangle(k * c, r * c, (k + 1) * c, (r + 1) * c, fill=WALL, outline="")
        self.running = True
        self.btn.config(text="Pauze")
        self.draw()

    def toggle(self):
        self.running = not self.running
        self.btn.config(text="Turpināt" if not self.running else "Pauze")

    def tick(self):
        L = self.learner
        if self.running and len(L.curve) < L.episodes:
            for _ in range(max(1, int(1.07 ** self.speed.get()))):
                L.step()
                if len(L.curve) >= L.episodes:
                    break
            self.draw()
        self.root.after(30, self.tick)

    def draw(self):
        L, c = self.learner, self.cell
        env = L.env
        self.board.delete("dyn")
        if env.food:
            r, k = env.food
            self.board.create_oval(k * c + 2, r * c + 2, (k + 1) * c - 2, (r + 1) * c - 2,
                                   fill=APPLE, outline="", tags="dyn")
        for i, (r, k) in enumerate(env.snake):
            self.board.create_rectangle(k * c + 1, r * c + 1, (k + 1) * c - 1, (r + 1) * c - 1,
                                        fill=HEAD if i == 0 else BODY, outline="", tags="dyn")
        n = len(L.curve)
        w = 50
        avg = [sum(L.curve[max(0, i - w + 1):i + 1]) / len(L.curve[max(0, i - w + 1):i + 1])
               for i in range(0, n, max(1, n // 300))]
        last = sum(L.curve[-w:]) / max(1, len(L.curve[-w:]))
        status = "pabeigts" if n >= L.episodes else ("pauze" if not self.running else "mācās")
        self.info.config(text=f"Spēle {n}/{L.episodes} · ε = {L.epsilon:.2f} · labākais: {L.best} āboli · "
                              f"pēdējo {w} spēļu vidējais: {last:.1f} · šajā spēlē: {env.score} · {status}")
        ch = self.chart
        ch.delete("all")
        ch.create_text(10, 10, anchor="nw", fill="#9fb3c8", text="Mācīšanās līkne: āboli spēlē (slīdošais vidējais)")
        top = max(1.0, max(avg, default=1.0)) * 1.1
        ch.create_line(40, 30, 40, 270, 420, 270, fill="#52627a")
        ch.create_text(36, 30, anchor="e", fill="#9fb3c8", text=f"{top:.0f}")
        ch.create_text(36, 270, anchor="e", fill="#9fb3c8", text="0")
        ch.create_text(420, 284, anchor="e", fill="#9fb3c8", text="spēles")
        if len(avg) > 1:
            pts = []
            for i, v in enumerate(avg):
                pts += [40 + 380 * i / (len(avg) - 1), 270 - 240 * v / top]
            ch.create_line(*pts, fill="#ffd400", width=2)


if __name__ == "__main__":
    tk_root = tk.Tk()
    App(tk_root)
    tk_root.mainloop()
