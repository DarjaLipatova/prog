
# QUEEN Z Snake | Live training
# Autore: Zanete Zunda

import sys
import time
import tkinter as tk

from pathlib import Path

BASE = Path(__file__).resolve().parent

sys.path.insert(0, str(BASE.parent))

from snake_env import (
    SnakeEnv,
    map_names
)

from agent import QLearner

BG = "#FFF0F5"
WHITE = "#FFFFFF"
LIGHT = "#FCE4EE"
PINK = "#D85A94"
DARK = "#B83E77"
WALL = "#87345D"
RED = "#E44259"
GREEN = "#248A50"

EPISODES = 1000


class SnakeApp:

    def __init__(self, root):

        self.root = root

        root.title("QUEEN Z | Learning Snake")
        root.geometry("1000x850")
        root.configure(bg=BG)

        self.job = None
        self.running = False

        self.available_maps = map_names()

        self.selected_map = tk.StringVar(
            value="karte_1"
        )

        self.speed = tk.StringVar(
            value="Ātri"
        )

        self.create_interface()
        self.reset()


    def label(
        self,
        parent,
        text,
        size,
        bg=BG
    ):

        return tk.Label(
            parent,
            text=text,
            font=("Arial", size, "bold"),
            bg=bg,
            fg=DARK
        )


    def button(
        self,
        parent,
        text,
        command
    ):

        return tk.Button(
            parent,
            text=text,
            command=command,
            font=("Arial", 12, "bold"),
            bg=WHITE,
            fg=DARK,
            activebackground=LIGHT,
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2"
        )


    # Grafiskais interfeiss
    def create_interface(self):

        self.label(
            self.root,
            "♛ QUEEN Z SNAKE",
            32
        ).pack(pady=(15, 0))

        self.label(
            self.root,
            "REINFORCEMENT LEARNING | Q-LEARNING",
            12
        ).pack(pady=5)

        stats = tk.Frame(
            self.root,
            bg=BG
        )

        stats.pack(pady=10)

        self.stat_labels = []

        for name in [
            "SPĒLE",
            "ĀBOLI",
            "LABĀKAIS",
            "EPSILON"
        ]:

            frame = tk.Frame(
                stats,
                bg=WHITE,
                width=210,
                height=70
            )

            frame.pack(
                side="left",
                padx=4
            )

            frame.pack_propagate(False)

            self.label(
                frame,
                name,
                10,
                WHITE
            ).pack(pady=(7, 0))

            result = self.label(
                frame,
                "0",
                23,
                WHITE
            )

            result.pack()

            self.stat_labels.append(result)

        # Vadības panelis
        controls = tk.Frame(
            self.root,
            bg=BG
        )

        controls.pack(pady=8)

        self.label(
            controls,
            "Karte:",
            12
        ).pack(side="left", padx=5)

        menu = tk.OptionMenu(
            controls,
            self.selected_map,
            *self.available_maps,
            command=lambda _: self.reset()
        )

        menu.pack(side="left")

        self.label(
            controls,
            "Ātrums:",
            12
        ).pack(side="left", padx=5)

        tk.OptionMenu(
            controls,
            self.speed,
            "Lēni",
            "Vidēji",
            "Ātri"
        ).pack(side="left")

        self.button(
            controls,
            "Sākt / turpināt",
            self.start
        ).pack(side="left", padx=5)

        self.button(
            controls,
            "Pauze",
            self.stop
        ).pack(side="left", padx=5)

        self.button(
            controls,
            "No jauna",
            self.reset
        ).pack(side="left", padx=5)

        # Spēles laukums
        self.canvas = tk.Canvas(
            self.root,
            width=850,
            height=390,
            bg=WHITE,
            highlightthickness=0
        )

        self.canvas.pack(
            fill="both",
            expand=True,
            padx=30,
            pady=5
        )

        self.canvas.bind(
            "<Configure>",
            lambda event: self.draw_game()
        )

        # Mācīšanās līkne
        self.label(
            self.root,
            "MĀCĪŠANĀS LĪKNE",
            15
        ).pack(pady=5)

        self.chart = tk.Canvas(
            self.root,
            width=850,
            height=180,
            bg=WHITE,
            highlightthickness=0
        )

        self.chart.pack(
            fill="x",
            padx=30
        )

        self.status = self.label(
            self.root,
            "",
            12
        )

        self.status.pack(pady=8)

        self.label(
            self.root,
            "Designed by Žanete Zunda ♡",
            10
        ).pack(pady=5)


    # Apturēt animāciju
    def stop(self):

        self.running = False

        if self.job is not None:

            self.root.after_cancel(
                self.job
            )

            self.job = None

        self.status.config(
            text="Apmācība apturēta"
        )


    # Jauna apmācība
    def reset(self):

        self.stop()

        self.agent = QLearner(
            mode="extended",
            alpha=0.15,
            gamma=0.95,
            epsilon=1.0,
            decay=0.995
        )

        self.episode = 0
        self.best = 0
        self.history = []

        self.new_episode()

        self.draw_game()
        self.draw_chart()
        self.update_stats()

        self.start()


    def new_episode(self):

        self.env = SnakeEnv(
            self.selected_map.get(),
            seed=10000 + self.episode
        )

        self.view = self.env.view()


    # Sākt apmācību
    def start(self):

        if self.running:
            return

        if self.episode >= EPISODES:
            return

        self.running = True

        self.status.config(
            text="Čūska mācās..."
        )

        self.tick()


    # Veic vienu Q-learning soli
    def train_step(self):

        action = self.agent.choose(
            self.view
        )

        next_view, reward, done = (
            self.env.step(action)
        )

        self.agent.learn(
            self.view,
            action,
            reward,
            next_view,
            done
        )

        self.view = next_view

        if done:

            self.episode += 1

            score = self.env.score

            self.history.append(score)

            self.best = max(
                self.best,
                score
            )

            self.agent.end_episode()

            if self.episode < EPISODES:

                self.new_episode()


    # Animācijas cikls
    def tick(self):

        self.job = None

        if not self.running:
            return

        speed = self.speed.get()

        if speed == "Lēni":

            self.train_step()
            delay = 150

        elif speed == "Vidēji":

            for _ in range(10):

                if self.episode >= EPISODES:
                    break

                self.train_step()

            delay = 40

        else:

            deadline = (
                time.perf_counter() + 0.025
            )

            while (
                time.perf_counter() < deadline
                and self.episode < EPISODES
            ):

                self.train_step()

            delay = 5

        self.update_stats()
        self.draw_game()
        self.draw_chart()

        if self.episode >= EPISODES:

            self.running = False

            self.status.config(
                text=(
                    "APMĀCĪBA PABEIGTA! "
                    f"Labākais: {self.best} āboli."
                )
            )

            return

        self.job = self.root.after(
            delay,
            self.tick
        )


    # Spēles statistika
    def update_stats(self):

        values = [
            f"{min(self.episode + 1, EPISODES)}"
            f"/{EPISODES}",
            str(self.env.score),
            str(self.best),
            f"{self.agent.epsilon:.3f}"
        ]

        for label, value in zip(
            self.stat_labels,
            values
        ):

            label.config(text=value)


    # Spēles laukuma zīmēšana
    def draw_game(self):

        if not hasattr(self, "view"):
            return

        self.canvas.delete("all")

        view = self.view

        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()

        if width < 50 or height < 50:

            width = 850
            height = 390

        cell = min(
            (width - 20) / view.width,
            (height - 20) / view.height
        )

        ox = (
            width - cell * view.width
        ) / 2

        oy = (
            height - cell * view.height
        ) / 2

        def bounds(r, c):

            x = ox + c * cell
            y = oy + r * cell

            return (
                x + 1,
                y + 1,
                x + cell - 1,
                y + cell - 1
            )

        for r in range(view.height):

            for c in range(view.width):

                color = (
                    WALL
                    if (r, c) in view.walls
                    else LIGHT
                )

                self.canvas.create_rectangle(
                    *bounds(r, c),
                    fill=color,
                    outline=""
                )

        # Čūskas ķermenis
        for i, (r, c) in enumerate(
            view.snake
        ):

            self.canvas.create_rectangle(
                *bounds(r, c),
                fill=DARK if i == 0 else PINK,
                outline=WHITE
            )

        # Ābols
        if view.food is not None:

            r, c = view.food

            x1, y1, x2, y2 = bounds(r, c)

            margin = cell * 0.15

            self.canvas.create_oval(
                x1 + margin,
                y1 + margin,
                x2 - margin,
                y2 - margin,
                fill=RED,
                outline=""
            )

        # Čūskas acis
        r, c = view.snake[0]

        x = ox + (c + 0.5) * cell
        y = oy + (r + 0.5) * cell

        eye = max(1, cell * 0.08)

        self.canvas.create_oval(
            x - eye * 3,
            y - eye,
            x - eye,
            y + eye,
            fill=WHITE,
            outline=""
        )

        self.canvas.create_oval(
            x + eye,
            y - eye,
            x + eye * 3,
            y + eye,
            fill=WHITE,
            outline=""
        )


    # Mācīšanās grafiks
    def draw_chart(self):

        self.chart.delete("all")

        width = self.chart.winfo_width()
        height = self.chart.winfo_height()

        if width < 100:
            width = 850

        if height < 100:
            height = 180

        left = 40
        right = width - 15
        top = 10
        bottom = height - 30

        maximum = max(
            5,
            max(self.history, default=0)
        )

        # Režģa līnijas
        for i in range(5):

            y = bottom - (
                bottom - top
            ) * i / 4

            self.chart.create_line(
                left, y,
                right, y,
                fill="#F0DBE5"
            )

            self.chart.create_text(
                20, y,
                text=f"{maximum*i/4:.0f}",
                fill=DARK,
                font=("Arial", 9)
            )

        self.chart.create_text(
            width / 2,
            height - 10,
            text="Spēles numurs",
            fill=DARK
        )

        if len(self.history) < 2:
            return

        denominator = max(
            1,
            len(self.history) - 1
        )

        points = []
        averages = []

        for i, score in enumerate(
            self.history
        ):

            x = left + (
                right - left
            ) * i / denominator

            y = bottom - (
                bottom - top
            ) * score / maximum

            points.extend([x, y])

            window = self.history[
                max(0, i - 49):i + 1
            ]

            average = sum(window) / len(window)

            ay = bottom - (
                bottom - top
            ) * average / maximum

            averages.extend([x, ay])

        self.chart.create_line(
            *points,
            fill="#E9A0C2",
            width=1
        )

        self.chart.create_line(
            *averages,
            fill=DARK,
            width=3
        )

        self.chart.create_text(
            right - 120,
            top + 8,
            text="Vidējais pēdējās 50 spēlēs",
            fill=DARK,
            font=("Arial", 9)
        )


if __name__ == "__main__":

    root = tk.Tk()

    app = SnakeApp(root)

    root.mainloop()
