"""Game of Life — Konveja šūnu automāts ar grafisko saskarni (tkinter).

Papildinājumi:
* zīmēšana un dzēšana ar peli;
* krāsas pēc šūnas vecuma un izdzisušo šūnu pēdas;
* gatavu figūru bibliotēka ar priekšskatījumu un pagriešanu;
* citi dzimšanas/izdzīvošanas noteikumi (B3/S23, HighLife, Seeds, ...);
* tors (malas savienotas) vai ierobežots laukums;
* saglabāšana un ielāde .cells formātā (der arī figūras no LifeWiki);
* populācijas grafiks;
* divu spēlētāju režīms un duelis.

Palaišana:  python life.py   (vajadzīga tikai standarta bibliotēka)
"""

import random
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# ---------------------------------------------------------------- iestatījumi
ROWS, COLS = 72, 120      # laukuma izmērs šūnās
CELL = 9                  # šūnas izmērs pikseļos
FADE = 6                  # cik paaudzes redzamas izdzisušo šūnu pēdas
DENSITY = 0.25            # nejaušas aizpildīšanas blīvums
CHART_LEN = 220           # cik paaudzes rāda populācijas grafiks
DUEL_CELLS = 40           # cik šūnas duelī drīkst novietot katrs spēlētājs
DUEL_GENS = 300           # cik paaudzes ilgst duelis

GRID_BG = "#1b1d22"
DEAD = "#0e0f12"
DRAW = "— zīmēšana ar peli —"

RULE_PRESETS = [
    ("Konveja Life", "B3/S23"),
    ("HighLife", "B36/S23"),
    ("Seeds", "B2/S"),
    ("Day & Night", "B3678/S34678"),
    ("Labirints", "B3/S12345"),
    ("Life bez nāves", "B3/S012345678"),
    ("2x2", "B36/S125"),
]

_RAW_PATTERNS = {
    "Glaiders": [
        ".O.",
        "..O",
        "OOO",
    ],
    "Vieglais kosmosa kuģis": [
        ".O..O",
        "O....",
        "O...O",
        "OOOO.",
    ],
    "Mirgotājs": ["OOO"],
    "Bāka": [
        "OO..",
        "OO..",
        "..OO",
        "..OO",
    ],
    "Pulsārs": [
        "..OOO...OOO..",
        ".............",
        "O....O.O....O",
        "O....O.O....O",
        "O....O.O....O",
        "..OOO...OOO..",
        ".............",
        "..OOO...OOO..",
        "O....O.O....O",
        "O....O.O....O",
        "O....O.O....O",
        ".............",
        "..OOO...OOO..",
    ],
    "Pentadekatlons": [
        "..O....O..",
        "OO.OOOO.OO",
        "..O....O..",
    ],
    "Gospera lielgabals": [
        "........................O...........",
        "......................O.O...........",
        "............OO......OO............OO",
        "...........O...O....OO............OO",
        "OO........O.....O...OO..............",
        "OO........O...O.OO....O.O...........",
        "..........O.....O.......O...........",
        "...........O...O....................",
        "............OO......................",
    ],
    "R-pentomino": [
        ".OO",
        "OO.",
        ".O.",
    ],
    "Zīle (acorn)": [
        ".O.....",
        "...O...",
        "OO..OOO",
    ],
    "Diehard": [
        "......O.",
        "OO......",
        ".O...OOO",
    ],
}


def _pad(rows):
    width = max(len(row) for row in rows)
    return [row.ljust(width, ".") for row in rows]


PATTERNS = {name: _pad(rows) for name, rows in _RAW_PATTERNS.items()}


# ---------------------------------------------------------------- krāsas
def blend(a, b, t):
    """Krāsa starp a un b (t=0 -> a, t=1 -> b)."""
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


def gradient(stops, n):
    out = []
    for i in range(n):
        pos = i / (n - 1) * (len(stops) - 1)
        j = min(int(pos), len(stops) - 2)
        out.append(blend(stops[j], stops[j + 1], pos - j))
    return out


# 0 — viens spēlētājs, 1 — sarkanais, 2 — zilais. Indekss sarakstā = šūnas vecums.
PALETTE = {
    0: gradient(["#fff3a0", "#8be38a", "#33a7e8", "#7b61ff"], 48),
    1: gradient(["#ffd6cf", "#ff5b4f", "#b0202a"], 24),
    2: gradient(["#d4e8ff", "#4a90ff", "#2340a8"], 24),
}
DIM = {0: "#2f6b45", 1: "#7a2a2a", 2: "#2a3f7a"}
FADE_PALETTE = {p: [DEAD] + [blend(DEAD, DIM[p], s / FADE) for s in range(1, FADE + 1)] for p in DIM}
CHART_COLORS = {0: "#8be38a", 1: "#ff5b4f", 2: "#4a90ff"}


# ---------------------------------------------------------------- noteikumi
def parse_rule(text):
    """'B3/S23' (vai 'S/B' pierakstu '23/3') -> (dzimšana, izdzīvošana)."""
    t = text.replace(" ", "").upper()
    m = re.fullmatch(r"B([0-8]*)/S([0-8]*)", t)
    if m:
        born, stay = m.groups()
    else:
        m = re.fullmatch(r"([0-8]*)/([0-8]*)", t)
        if not m:
            raise ValueError("Noteikumu raksti formā B3/S23: B — cik kaimiņu vajag dzimšanai, "
                             "S — cik kaimiņu vajag izdzīvošanai.")
        stay, born = m.groups()
    birth = {int(ch) for ch in born}
    survive = {int(ch) for ch in stay}
    if 0 in birth:
        raise ValueError("Dzimšana ar 0 kaimiņiem (B0) netiek atbalstīta.")
    return birth, survive


def rule_name(birth, survive):
    return "B" + "".join(map(str, sorted(birth))) + "/S" + "".join(map(str, sorted(survive)))


def line_cells(a, b):
    """Šūnas no a (neieskaitot) līdz b, lai, ātri velkot peli, līnijā nepaliek caurumi."""
    (r0, c0), (r1, c1) = a, b
    n = max(abs(r1 - r0), abs(c1 - c0))
    return [(round(r0 + (r1 - r0) * i / n), round(c0 + (c1 - c0) * i / n)) for i in range(1, n + 1)]


# ---------------------------------------------------------------- lietotne
class App:
    def __init__(self, root):
        self.root = root
        root.title("Game of Life")

        self.live = {}       # (rinda, kolonna) -> spēlētājs (1 vai 2)
        self.age = {}        # (rinda, kolonna) -> cik paaudzes šūna dzīvo
        self.fade = {}       # (rinda, kolonna) -> (atlikušās pēdu paaudzes, spēlētājs)
        self.shown = {}      # kas šobrīd uzzīmēts: (rinda, kolonna) -> krāsa
        self.birth, self.survive = {3}, {2, 3}
        self.generation = 0
        self.history = []    # (kopā, sarkanie, zilie) katrā paaudzē
        self.running = False
        self.after_id = None
        self.duel = None     # {"started": bool, "start": paaudze}
        self.rotation = 0
        self.paint = None    # "draw" / "erase" kamēr tur peles pogu
        self.last_cell = None
        self.ghost_at = None

        self.wrap = tk.BooleanVar(value=True)
        self.trails = tk.BooleanVar(value=True)
        self.two_players = tk.BooleanVar(value=False)
        self.player = tk.IntVar(value=1)
        self.speed = tk.IntVar(value=12)
        self.rule_text = tk.StringVar(value="B3/S23")
        self.pattern = tk.StringVar(value=DRAW)
        self.status = tk.StringVar()

        self.build_ui()
        self.randomize()
        self.canvas.focus_set()

    # ------------------------------------------------------------ saskarne
    def build_ui(self):
        side = ttk.Frame(self.root, padding=8)
        side.grid(row=0, column=0, sticky="ns")

        self.canvas = tk.Canvas(self.root, width=COLS * CELL, height=ROWS * CELL,
                                bg=GRID_BG, highlightthickness=0)
        self.canvas.grid(row=0, column=1)
        ttk.Label(self.root, textvariable=self.status, anchor="w", padding=(8, 4)).grid(
            row=1, column=0, columnspan=2, sticky="we")

        self.rects = [[self.canvas.create_rectangle(c * CELL, r * CELL, c * CELL + CELL - 1,
                                                    r * CELL + CELL - 1, fill=DEAD, width=0)
                       for c in range(COLS)] for r in range(ROWS)]

        def section(text):
            ttk.Label(side, text=text, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 2))

        def row():
            frame = ttk.Frame(side)
            frame.pack(fill="x", pady=1)
            return frame

        section("Simulācija")
        r = row()
        self.run_btn = ttk.Button(r, text="▶ Sākt [Space]", command=self.toggle_run)
        self.run_btn.pack(side="left", fill="x", expand=True)
        ttk.Button(r, text="Solis [N]", command=self.single_step).pack(side="left", fill="x", expand=True)
        r = row()
        ttk.Button(r, text="Nejauši [R]", command=self.randomize).pack(side="left", fill="x", expand=True)
        ttk.Button(r, text="Notīrīt [C]", command=self.clear).pack(side="left", fill="x", expand=True)
        tk.Scale(side, from_=1, to=60, orient="horizontal", variable=self.speed,
                 label="Ātrums, paaudzes sekundē", length=220).pack(fill="x")

        section("Figūras")
        cb = ttk.Combobox(side, textvariable=self.pattern, values=[DRAW] + list(PATTERNS),
                          state="readonly", width=30)
        cb.pack(fill="x")
        cb.bind("<<ComboboxSelected>>", lambda e: self.on_pattern())
        ttk.Button(side, text="Pagriezt figūru [E]", command=self.rotate).pack(fill="x", pady=1)

        section("Noteikumi")
        presets = ttk.Combobox(side, values=[f"{name}  {rule}" for name, rule in RULE_PRESETS],
                               state="readonly", width=30)
        presets.current(0)
        presets.pack(fill="x")
        presets.bind("<<ComboboxSelected>>", lambda e: self.on_preset(presets.current()))
        r = row()
        entry = ttk.Entry(r, textvariable=self.rule_text, width=18)
        entry.pack(side="left", fill="x", expand=True)
        entry.bind("<Return>", lambda e: self.apply_rule())
        ttk.Button(r, text="Lietot", command=self.apply_rule).pack(side="left")
        ttk.Checkbutton(side, text="Malas savienotas (tors)", variable=self.wrap).pack(anchor="w")
        ttk.Checkbutton(side, text="Rādīt pēdas", variable=self.trails, command=self.render).pack(anchor="w")

        section("Spēlētāji")
        ttk.Checkbutton(side, text="Divi spēlētāji", variable=self.two_players,
                        command=self.on_two_players).pack(anchor="w")
        r = row()
        ttk.Radiobutton(r, text="Sarkanais", variable=self.player, value=1).pack(side="left")
        ttk.Radiobutton(r, text="Zilais", variable=self.player, value=2).pack(side="left", padx=8)
        ttk.Button(side, text="Jauns duelis", command=self.new_duel).pack(fill="x", pady=1)

        section("Fails")
        r = row()
        ttk.Button(r, text="Saglabāt", command=self.save).pack(side="left", fill="x", expand=True)
        ttk.Button(r, text="Ielādēt", command=self.load).pack(side="left", fill="x", expand=True)

        section("Populācija")
        self.chart = tk.Canvas(side, width=CHART_LEN, height=70, bg=DEAD, highlightthickness=0)
        self.chart.pack()

        ttk.Label(side, justify="left", foreground="#666", text=(
            "Kreisā poga — zīmēt / dzēst\n"
            "Labā poga — dzēst, atcelt figūru\n"
            "Esc — atpakaļ uz zīmēšanu")).pack(anchor="w", pady=(10, 0))

        c = self.canvas
        c.bind("<Button-1>", self.on_left)
        c.bind("<B1-Motion>", self.on_drag)
        c.bind("<ButtonRelease-1>", self.on_release)
        for button in ("2", "3"):            # macOS labā poga ir Button-2
            c.bind(f"<Button-{button}>", self.on_right)
            c.bind(f"<B{button}-Motion>", self.on_drag)
            c.bind(f"<ButtonRelease-{button}>", self.on_release)
        c.bind("<Motion>", self.on_motion)
        c.bind("<Leave>", self.on_leave)
        self.root.bind("<Key>", self.on_key)

    def on_key(self, e):
        if isinstance(e.widget, ttk.Entry):  # rakstot noteikumu, taustiņi nav komandas
            return None
        actions = {"space": self.toggle_run, "n": self.single_step, "r": self.randomize,
                   "c": self.clear, "e": self.rotate, "escape": self.cancel_pattern}
        action = actions.get(e.keysym.lower())
        if action:
            action()
            return "break"
        return None

    # ------------------------------------------------------------ simulācija
    def step(self):
        counts = {}
        reds = {}
        wrap = self.wrap.get()
        for (r, c), owner in self.live.items():
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if wrap:
                        nr, nc = nr % ROWS, nc % COLS
                    elif not (0 <= nr < ROWS and 0 <= nc < COLS):
                        continue
                    k = (nr, nc)
                    counts[k] = counts.get(k, 0) + 1
                    if owner == 1:
                        reds[k] = reds.get(k, 0) + 1

        new, new_age = {}, {}
        for k, n in counts.items():
            if k in self.live:
                if n in self.survive:
                    new[k] = self.live[k]
                    new_age[k] = self.age.get(k, 0) + 1
            elif n in self.birth:
                # jaunā šūna pieder tam, kuram vairāk kaimiņu (neizšķirts — nejauši)
                red = reds.get(k, 0)
                blue = n - red
                new[k] = 1 if red > blue else 2 if blue > red else random.choice((1, 2))
                new_age[k] = 0
        if 0 in self.survive:                # šūnas bez kaimiņiem nav sarakstā counts
            for k, owner in self.live.items():
                if k not in counts:
                    new[k] = owner
                    new_age[k] = self.age.get(k, 0) + 1

        fade = {k: (s - 1, p) for k, (s, p) in self.fade.items() if s > 1 and k not in new}
        for k, owner in self.live.items():
            if k not in new:
                fade[k] = (FADE, owner)

        self.live, self.age, self.fade = new, new_age, fade

    def advance(self):
        self.step()
        self.generation += 1
        red = self.count(1)
        self.history.append((len(self.live), red, len(self.live) - red))
        del self.history[:-CHART_LEN]
        self.refresh()
        self.check_duel()

    def tick(self):
        self.after_id = None
        if not self.running:
            return
        self.advance()
        if self.running:
            self.after_id = self.root.after(max(1, 1000 // self.speed.get()), self.tick)

    def toggle_run(self):
        if self.running:
            self.stop()
            return
        if not self.start_duel_if_needed():
            return
        self.running = True
        self.run_btn.config(text="⏸ Apturēt [Space]")
        self.tick()

    def stop(self):
        self.running = False
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self.run_btn.config(text="▶ Sākt [Space]")

    def single_step(self):
        self.stop()
        if self.start_duel_if_needed():
            self.advance()

    def reset(self):
        self.live.clear()
        self.age.clear()
        self.fade.clear()
        self.generation = 0
        self.history.clear()
        if self.duel:
            self.duel["started"] = False

    def clear(self):
        self.stop()
        self.reset()
        self.refresh()

    def randomize(self):
        if self.duel:
            messagebox.showinfo("Duelis", "Duelī šūnas jānovieto pašiem.")
            return
        self.stop()
        self.reset()
        two = self.two_players.get()
        for r in range(ROWS):
            for c in range(COLS):
                if random.random() < DENSITY:
                    self.live[(r, c)] = random.choice((1, 2)) if two else 1
                    self.age[(r, c)] = 0
        self.refresh()

    # ------------------------------------------------------------ šūnu labošana
    def count(self, owner):
        return sum(1 for p in self.live.values() if p == owner)

    def wrap_cell(self, r, c):
        if self.wrap.get():
            return r % ROWS, c % COLS
        return (r, c) if 0 <= r < ROWS and 0 <= c < COLS else None

    def side_of(self, cell):
        return 1 if cell[1] < COLS // 2 else 2

    def owner_for(self, cell):
        if self.duel:
            return self.side_of(cell)
        return self.player.get() if self.two_players.get() else 1

    def set_cell(self, cell, owner):
        """owner = 1/2 — uzlikt šūnu, None — nodzēst. Duelī ievēro laukuma pusi un limitu."""
        if self.duel:
            if self.duel["started"]:
                return
            side = self.side_of(cell)
            if owner is not None and (owner != side or
                                      (cell not in self.live and self.count(side) >= DUEL_CELLS)):
                return
        if owner is None:
            self.live.pop(cell, None)
            self.age.pop(cell, None)
        else:
            if self.live.get(cell) != owner:
                self.age[cell] = 0
            self.live[cell] = owner
        self.fade.pop(cell, None)

    def cell_at(self, e):
        r, c = e.y // CELL, e.x // CELL
        return (r, c) if 0 <= r < ROWS and 0 <= c < COLS else None

    def paint_cell(self, cell):
        self.set_cell(cell, None if self.paint == "erase" else self.owner_for(cell))

    def on_left(self, e):
        self.canvas.focus_set()
        cell = self.cell_at(e)
        if cell is None:
            return
        if self.pattern.get() != DRAW:
            self.paint = None
            self.place_pattern(cell)
            return
        # klikšķis uz savas dzīvas šūnas — dzēšam, citādi zīmējam
        self.paint = "erase" if self.live.get(cell) == self.owner_for(cell) else "draw"
        self.last_cell = cell
        self.paint_cell(cell)
        self.refresh()

    def on_right(self, e):
        self.canvas.focus_set()
        if self.pattern.get() != DRAW:
            self.paint = None
            self.cancel_pattern()
            return
        cell = self.cell_at(e)
        if cell is None:
            return
        self.paint = "erase"
        self.last_cell = cell
        self.paint_cell(cell)
        self.refresh()

    def on_drag(self, e):
        if self.paint is None:
            return
        cell = self.cell_at(e)
        if cell is None or cell == self.last_cell:
            return
        for k in line_cells(self.last_cell, cell):
            self.paint_cell(k)
        self.last_cell = cell
        self.refresh()

    def on_release(self, e):
        self.paint = None

    # ------------------------------------------------------------ figūras
    def pattern_rows(self):
        rows = PATTERNS[self.pattern.get()]
        for _ in range(self.rotation):
            rows = ["".join(t) for t in zip(*rows[::-1])]   # 90° pulksteņrādītāja virzienā
        return rows

    def pattern_cells(self, center):
        rows = self.pattern_rows()
        top = center[0] - len(rows) // 2
        left = center[1] - len(rows[0]) // 2
        for i, line in enumerate(rows):
            for j, ch in enumerate(line):
                if ch == "O":
                    cell = self.wrap_cell(top + i, left + j)
                    if cell:
                        yield cell

    def place_pattern(self, center):
        owner = self.owner_for(center)
        for cell in self.pattern_cells(center):
            self.set_cell(cell, owner)
        self.refresh()

    def on_pattern(self):
        self.rotation = 0
        self.canvas.focus_set()

    def rotate(self):
        self.rotation = (self.rotation + 1) % 4
        self.draw_ghost()

    def cancel_pattern(self):
        self.pattern.set(DRAW)
        self.draw_ghost()

    def on_motion(self, e):
        cell = self.cell_at(e)
        if cell != self.ghost_at:
            self.ghost_at = cell
            self.draw_ghost()

    def on_leave(self, e):
        self.ghost_at = None
        self.draw_ghost()

    def draw_ghost(self):
        self.canvas.delete("ghost")
        if self.ghost_at is None or self.pattern.get() == DRAW:
            return
        for r, c in self.pattern_cells(self.ghost_at):
            self.canvas.create_rectangle(c * CELL, r * CELL, c * CELL + CELL - 1, r * CELL + CELL - 1,
                                         outline="#e0e0e0", width=1, tags="ghost")

    # ------------------------------------------------------------ noteikumi
    def on_preset(self, index):
        self.rule_text.set(RULE_PRESETS[index][1])
        self.apply_rule()

    def apply_rule(self):
        try:
            self.birth, self.survive = parse_rule(self.rule_text.get())
        except ValueError as err:
            messagebox.showerror("Noteikums", str(err))
            return
        self.rule_text.set(rule_name(self.birth, self.survive))
        self.update_status()
        self.canvas.focus_set()

    # ------------------------------------------------------------ divi spēlētāji
    def on_two_players(self):
        if not self.two_players.get():
            self.end_duel()
            for k in self.live:
                self.live[k] = 1
            self.fade = {k: (s, 1) for k, (s, _) in self.fade.items()}
        self.refresh()

    def new_duel(self):
        self.stop()
        self.end_duel()
        self.reset()
        self.two_players.set(True)
        self.duel = {"started": False, "start": 0}
        x = COLS // 2 * CELL - 1
        self.canvas.create_line(x, 0, x, ROWS * CELL, fill="#9a9a9a", dash=(4, 3), tags="divider")
        self.refresh()
        messagebox.showinfo("Duelis", (
            f"Katrs spēlētājs savā laukuma pusē novieto līdz {DUEL_CELLS} šūnām:\n"
            "sarkanais — kreisajā, zilais — labajā (var lietot arī figūras).\n\n"
            "Jaunā šūna pieder tam, kuram ap to ir vairāk šūnu.\n"
            f"Pēc {DUEL_GENS} paaudzēm uzvar tas, kuram ir vairāk šūnu."))

    def end_duel(self):
        self.duel = None
        self.canvas.delete("divider")

    def start_duel_if_needed(self):
        if not self.duel or self.duel["started"]:
            return True
        if self.count(1) == 0 or self.count(2) == 0:
            messagebox.showwarning("Duelis", "Abiem spēlētājiem jānovieto vismaz viena šūna.")
            return False
        self.duel["started"] = True
        self.duel["start"] = self.generation
        return True

    def check_duel(self):
        if not self.duel or not self.duel["started"]:
            return
        red = self.count(1)
        blue = len(self.live) - red
        if self.generation - self.duel["start"] < DUEL_GENS and red and blue:
            return
        self.stop()
        self.end_duel()
        self.update_status()
        if red > blue:
            text = f"Uzvar sarkanais: {red} pret {blue}."
        elif blue > red:
            text = f"Uzvar zilais: {blue} pret {red}."
        else:
            text = f"Neizšķirts: {red} pret {blue}."
        messagebox.showinfo("Duelis beidzies", text)

    # ------------------------------------------------------------ fails
    def save(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".cells",
            filetypes=[("Life figūras", "*.cells"), ("Teksts", "*.txt"), ("Visi faili", "*.*")])
        if not path:
            return
        two = self.two_players.get()
        lines = ["!Name: Game of Life", f"!Rule: {rule_name(self.birth, self.survive)}"]
        if self.live:
            rs = [r for r, _ in self.live]
            cs = [c for _, c in self.live]
            for r in range(min(rs), max(rs) + 1):
                chars = []
                for c in range(min(cs), max(cs) + 1):
                    owner = self.live.get((r, c))
                    chars.append("." if owner is None else "X" if two and owner == 2 else "O")
                lines.append("".join(chars).rstrip("."))
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError as err:
            messagebox.showerror("Saglabāšana", str(err))

    def load(self):
        path = filedialog.askopenfilename(
            filetypes=[("Life figūras", "*.cells *.txt"), ("Visi faili", "*.*")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError) as err:
            messagebox.showerror("Ielāde", str(err))
            return

        rule, rows = None, []
        for line in text.splitlines():
            if line.startswith("!"):
                if line.lower().startswith("!rule:"):
                    rule = line.split(":", 1)[1].strip()
                continue
            rows.append(line.rstrip())
        while rows and not rows[-1]:
            rows.pop()
        if not rows:
            messagebox.showerror("Ielāde", "Failā nav šūnu.")
            return
        h, w = len(rows), max(len(row) for row in rows)
        if h > ROWS or w > COLS:
            messagebox.showerror("Ielāde", f"Figūra {w}×{h} neietilpst laukumā {COLS}×{ROWS}.")
            return

        self.stop()
        self.end_duel()
        self.reset()
        if any("X" in row for row in rows):
            self.two_players.set(True)
        top, left = (ROWS - h) // 2, (COLS - w) // 2
        for i, row in enumerate(rows):
            for j, ch in enumerate(row):
                if ch in "O*X":
                    self.live[(top + i, left + j)] = 2 if ch == "X" else 1
                    self.age[(top + i, left + j)] = 0
        if rule:
            self.rule_text.set(rule)
            self.apply_rule()
        self.refresh()

    # ------------------------------------------------------------ zīmēšana
    def refresh(self):
        self.render()
        self.update_status()
        self.draw_chart()

    def render(self):
        two = self.two_players.get()
        want = {}
        if self.trails.get():
            for k, (s, owner) in self.fade.items():
                want[k] = FADE_PALETTE[owner if two else 0][s]
        for k, owner in self.live.items():
            pal = PALETTE[owner if two else 0]
            want[k] = pal[min(self.age.get(k, 0), len(pal) - 1)]

        config = self.canvas.itemconfigure
        for (r, c) in self.shown:
            if (r, c) not in want:
                config(self.rects[r][c], fill=DEAD)
        for (r, c), color in want.items():
            if self.shown.get((r, c)) != color:
                config(self.rects[r][c], fill=color)
        self.shown = want

    def update_status(self):
        total = len(self.live)
        red = self.count(1)
        parts = [f"Paaudze: {self.generation}", f"Šūnas: {total}"]
        if self.two_players.get():
            parts.append(f"Sarkanie: {red}   Zilie: {total - red}")
        parts.append(f"Noteikums: {rule_name(self.birth, self.survive)}")
        if self.duel:
            if self.duel["started"]:
                parts.append(f"Duelis: {self.generation - self.duel['start']}/{DUEL_GENS} paaudzes")
            else:
                parts.append(f"Duelis — atlikušas šūnas: sarkanajam {DUEL_CELLS - red}, "
                             f"zilajam {DUEL_CELLS - (total - red)}")
        self.status.set("     ".join(parts))

    def draw_chart(self):
        ch = self.chart
        ch.delete("all")
        if len(self.history) < 2:
            return
        w, h = int(ch["width"]), int(ch["height"])
        series = (1, 2) if self.two_players.get() else (0,)
        top = max(max(entry[i] for i in series) for entry in self.history) or 1
        for i in series:
            points = []
            for x, entry in enumerate(self.history):
                points += [x * (w - 1) / (CHART_LEN - 1), h - 2 - entry[i] * (h - 6) / top]
            ch.create_line(*points, fill=CHART_COLORS[i])
        ch.create_text(4, 2, anchor="nw", text=str(top), fill="#777", font=("Segoe UI", 7))


def main():
    root = tk.Tk()
    App(root)
    root.resizable(False, False)
    root.mainloop()


if __name__ == "__main__":
    main()
