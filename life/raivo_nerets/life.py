import tkinter as tk

from collections import Counter, deque
from random import random


# ==========================================
# GAME OF LIFE
# Raivo Nerets
# ==========================================

# Laukuma platums, augstums un sunas izmers

W = 60
H = 34
S = 13


# ==========================================
# 1. GATAVAS FIGURAS
# ==========================================

GLIDER = {
    (1, 0),
    (2, 1),
    (0, 2),
    (1, 2),
    (2, 2)
}

BLINKER = {
    (0, 0),
    (1, 0),
    (2, 0)
}


# ==========================================
# 2. KONVEJA SIMULACIJAS NOTEIKUMI
# ==========================================

def evolve(alive):

    counts = Counter()

    # Saskaita dzivos kaiminus

    for x, y in alive:

        for dx in (-1, 0, 1):

            for dy in (-1, 0, 1):

                if dx or dy:

                    nx = (x + dx) % W
                    ny = (y + dy) % H

                    counts[(nx, ny)] += 1

    # Izveido nakamo paaudzi

    return {
        p for p, n in counts.items()
        if n == 3 or (n == 2 and p in alive)
    }


# ==========================================
# 3. GALVENA PROGRAMMA
# ==========================================

class Life:

    def __init__(self, root):

        self.root = root

        root.title("Game of Life | Raivo Nerets")
        root.configure(bg="#101c30")

        self.job = None

        # Saglaba pedejas 150 paaudzes

        self.history = deque(maxlen=150)

        # Vadibas panelis

        bar = tk.Frame(
            root,
            bg="#101c30"
        )

        bar.pack(pady=10)

        # Sakt un apturet simulaciju

        self.play = tk.Button(
            bar,
            text="Sākt",
            width=8,
            bg="#51e3bd",
            command=self.toggle
        )

        self.play.pack(side="left")

        # Parejas vadibas pogas

        for label, fn in [
            ("Atpakaļ", self.back),
            ("Solis", self.step),
            ("Glider", lambda: self.pattern(GLIDER)),
            ("Blinker", lambda: self.pattern(BLINKER)),
            ("Nejauši", self.shuffle),
            ("Tīrīt", lambda: self.reset(set()))
        ]:

            tk.Button(
                bar,
                text=label,
                command=fn
            ).pack(
                side="left",
                padx=3
            )

        # ==================================
        # 4. SIMULACIJAS LAUKUMS
        # ==================================

        self.board = tk.Canvas(
            root,
            width=W * S,
            height=H * S,
            bg="#0b1322",
            highlightthickness=0
        )

        self.board.pack(padx=12)

        # Vertikalas rezga linijas

        for x in range(W):

            self.board.create_line(
                x * S,
                0,
                x * S,
                H * S,
                fill="#203149"
            )

        # Horizontalas rezga linijas

        for y in range(H):

            self.board.create_line(
                0,
                y * S,
                W * S,
                y * S,
                fill="#203149"
            )

        # ==================================
        # 5. STATISTIKA
        # ==================================

        self.info = tk.Label(
            root,
            bg="#101c30",
            fg="white",
            font=("Arial", 11)
        )

        self.info.pack(pady=6)

        # ==================================
        # 6. ATRUMA REGULESANA
        # ==================================

        self.speed = tk.Scale(
            root,
            from_=1,
            to=25,
            length=320,
            orient="horizontal",
            label="Paaudzes sekundē",
            bg="#101c30",
            fg="white",
            highlightthickness=0,
            troughcolor="#334965",
            activebackground="#51e3bd"
        )

        self.speed.set(6)

        self.speed.pack(pady=5)

        # ==================================
        # 7. PELES VADIBA
        # ==================================

        # Kreisa peles poga - zimesana

        for event in (
            "<Button-1>",
            "<B1-Motion>"
        ):

            self.board.bind(
                event,
                lambda e: self.paint(e, True)
            )

        # Laba peles poga - dzesana

        for event in (
            "<Button-3>",
            "<B3-Motion>"
        ):

            self.board.bind(
                event,
                lambda e: self.paint(e, False)
            )

        # Sakuma figura

        self.pattern(GLIDER)

    # ======================================
    # 8. PAUZE
    # ======================================

    def pause(self):

        if self.job is not None:

            self.root.after_cancel(self.job)

            self.job = None

        self.play.config(text="Sākt")

    # ======================================
    # 9. LAUKUMA ATIESTATISANA
    # ======================================

    def reset(self, cells):

        self.pause()

        self.cells = cells

        self.history.clear()

        self.generation = 0

        self.draw()

    # ======================================
    # 10. GATAVO FIGURU IEVIETOSANA
    # ======================================

    def pattern(self, shape):

        self.reset({
            (
                x + W // 2 - 1,
                y + H // 2 - 1
            )
            for x, y in shape
        })

    # ======================================
    # 11. NEJAUSA LAUKUMA GENERESANA
    # ======================================

    def shuffle(self):

        self.reset({
            (x, y)
            for x in range(W)
            for y in range(H)
            if random() < 0.28
        })

    # ======================================
    # 12. SUNU ZIMESANA UN DZESANA
    # ======================================

    def paint(self, event, add):

        x = event.x // S
        y = event.y // S

        if 0 <= x < W and 0 <= y < H:

            self.pause()

            if add:

                self.cells.add((x, y))

            else:

                self.cells.discard((x, y))

            self.draw()

    # ======================================
    # 13. NAKAMA PAAUDZE
    # ======================================

    def advance(self):

        # Saglaba ieprieksejo paaudzi

        self.history.append(self.cells)

        # Aprekina jauno paaudzi

        self.cells = evolve(self.cells)

        self.generation += 1

        self.draw()

    # ======================================
    # 14. VIENS SOLIS UZ PRIEKSU
    # ======================================

    def step(self):

        self.pause()

        self.advance()

    # ======================================
    # 15. ATGRIESANAS ATPAKAL LAIKA
    # ======================================

    def back(self):

        self.pause()

        if self.history:

            self.cells = self.history.pop()

            self.generation -= 1

            self.draw()

    # ======================================
    # 16. AUTOMATISKA SIMULACIJA
    # ======================================

    def tick(self):

        self.advance()

        self.job = self.root.after(
            1000 // self.speed.get(),
            self.tick
        )

    # ======================================
    # 17. SAKT UN APTURET
    # ======================================

    def toggle(self):

        if self.job is None:

            self.play.config(text="Pauze")

            self.tick()

        else:

            self.pause()

    # ======================================
    # 18. SUNU ATTĒLOŠANA
    # ======================================

    def draw(self):

        self.board.delete("cell")

        # Iepriekseja paaudze

        old = (
            self.history[-1]
            if self.history
            else self.cells
        )

        # Katrai sunai pieskir krasu

        for x, y in self.cells:

            if (x, y) in old:

                color = "#51e3bd"

            else:

                color = "#ffbd59"

            self.board.create_rectangle(
                x * S + 1,
                y * S + 1,
                (x + 1) * S,
                (y + 1) * S,
                fill=color,
                outline="",
                tags="cell"
            )

        # Statistikas atjaunosana

        self.info.config(
            text=(
                f"Paaudze {self.generation}     "
                f"Dzīvas {len(self.cells)}     "
                f"Jaunas {len(self.cells - old)}     "
                f"Mirušas {len(old - self.cells)}"
            )
        )


# ==========================================
# 19. PROGRAMMAS PALAISANA
# ==========================================

if __name__ == "__main__":

    window = tk.Tk()

    Life(window)

    window.mainloop()
