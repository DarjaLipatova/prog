import random

from time import perf_counter

import matplotlib.pyplot as plt

from matplotlib.widgets import RadioButtons

from train import MAPS, SEED, learn, SnakeEnv

from report import board, average


COUNT = 1000


class Live:

    def __init__(self):

        self.fig = plt.figure(
            figsize=(11, 6),
            facecolor="#edf3f7"
        )

        self.fig.canvas.manager.set_window_title(
            "Raivo Nerets - Q-learning"
        )

        # Speles laukums

        ax = self.fig.add_axes(
            [0.03, 0.15, 0.41, 0.76]
        )

        ax.axis("off")

        self.img = ax.imshow(
            board(
                SnakeEnv(
                    MAPS[0],
                    SEED + 1001
                ).view()
            )
        )

        # Macisanas grafiks

        self.chart = self.fig.add_axes(
            [0.52, 0.16, 0.45, 0.44]
        )

        self.raw, = self.chart.plot(
            [],
            [],
            color="#94bdda",
            label="Āboli"
        )

        self.avg, = self.chart.plot(
            [],
            [],
            color="#00775c",
            lw=2,
            label="Vidēji (līdz 30)"
        )

        self.chart.legend(
            loc="upper left",
            ncols=2
        )

        self.chart.set_xlabel("Spēle")
        self.chart.set_ylabel("Āboli")

        self.title = self.fig.suptitle(
            "",
            fontsize=14
        )

        # Kartes izvele

        self.maps = RadioButtons(
            self.fig.add_axes(
                [0.52, 0.66, 0.2, 0.24]
            ),
            MAPS[:-1]
        )

        # Atruma izvele

        self.speed = RadioButtons(
            self.fig.add_axes(
                [0.75, 0.66, 0.22, 0.24]
            ),
            ["Lēni", "Ātri"],
            active=1
        )

        self.maps.on_clicked(
            self.reset
        )

        self.reset(MAPS[0])

        self.timer = self.fig.canvas.new_timer(
            interval=30
        )

        self.timer.add_callback(
            self.tick
        )

        self.timer.start()

    def reset(self, name):

        self.name = name

        self.q = {}

        self.points = []

        self.steps = None

        self.rng = random.Random(SEED)

        self.record = 0

    def tick(self):

        if len(self.points) == COUNT:
            return

        end = perf_counter() + 0.018

        for _ in range(500):

            n = len(self.points) + 1

            if self.steps is None:

                self.steps = learn(
                    self.q,
                    3,
                    n,
                    self.name,
                    self.rng,
                    COUNT
                )

            v, p, eps, done = next(
                self.steps
            )

            self.record = max(
                self.record,
                p
            )

            if done:

                self.points.append(p)

                self.steps = None

                if n == COUNT:
                    break

            if (
                self.speed.value_selected == "Lēni"
                or perf_counter() >= end
            ):
                break

        self.img.set_data(
            board(v)
        )

        status = (
            "Pabeigts"
            if len(self.points) == COUNT
            else "Spēle"
        )

        self.title.set_text(
            f"{status} {n}/{COUNT}"
            f"   •   ε {eps:.3f}"
            f"   •   Āboli {p}"
            f"   •   Rekords {self.record}"
        )

        k = len(self.points)

        self.raw.set_data(
            range(1, k + 1),
            self.points
        )

        y = (
            average(self.points)
            if k
            else []
        )

        self.avg.set_data(
            range(k - len(y) + 1, k + 1),
            y
        )

        self.chart.set(
            xlim=(0, max(50, k)),
            ylim=(
                0,
                max(6, self.record * 1.35)
            )
        )

        self.fig.canvas.draw_idle()


if __name__ == "__main__":

    app = Live()

    plt.show()