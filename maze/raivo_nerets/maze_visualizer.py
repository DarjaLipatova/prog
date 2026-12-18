"""Maze Explorer - Raivo Nerets."""

from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from pathlib import Path
from time import perf_counter

import random
import sys
import tkinter as tk

from tkinter import (
    ttk,
    filedialog,
    messagebox,
    simpledialog
)


# ==========================================
# SETTINGS
# ==========================================

HERE = Path(__file__).resolve().parent
HOME = HERE / "raivo.txt"

ALGORITHMS = ("BFS", "DFS", "A*")

DIRECTIONS = (
    (0, 1),
    (1, 0),
    (0, -1),
    (-1, 0)
)

COLORS = {
    "#": "#172940",
    " ": "#f1f5fa",
    "A": "#00a47c",
    "B": "#e24958",
    ".": "#ffb532"
}


# ==========================================
# MAZE VALIDATION
# ==========================================

def parse(text):

    rows = text.splitlines()

    if not rows or not rows[0]:
        raise ValueError("Empty maze.")

    if len(set(map(len, rows))) != 1:
        raise ValueError("Rows must have equal length.")

    cells = "".join(rows)

    if set(cells) - set("# AB"):
        raise ValueError("Invalid maze symbols.")

    if cells.count("A") != 1:
        raise ValueError("Maze must have one A.")

    if cells.count("B") != 1:
        raise ValueError("Maze must have one B.")

    return rows


# ==========================================
# AUTOMATIC MAP DISCOVERY
# ==========================================

def maps(folder):

    if folder.parent.name.lower() == "maze":
        root = folder.parent
    else:
        root = folder

    found = {}

    for file in sorted(root.rglob("*.txt")):

        try:
            text = file.read_text(
                encoding="utf-8-sig"
            )

            parse(text)

            name = str(file.relative_to(root))
            found[name] = file

        except (OSError, ValueError):
            continue

    return found


# ==========================================
# RANDOM MAZE GENERATOR
# ==========================================

def generate(h, w, seed=None):

    rng = random.Random(seed)

    grid = [
        ["#"] * w
        for _ in range(h)
    ]

    grid[1][1] = " "

    stack = [(1, 1)]

    while stack:

        r, c = stack[-1]

        options = []

        for i, j in DIRECTIONS:

            y = r + 2 * i
            x = c + 2 * j

            if (
                0 < y < h - 1
                and 0 < x < w - 1
                and grid[y][x] == "#"
            ):
                options.append((y, x))

        if not options:
            stack.pop()
            continue

        y, x = rng.choice(options)

        grid[(y + r) // 2][(x + c) // 2] = " "
        grid[y][x] = " "

        stack.append((y, x))

    # Additional alternative paths

    for _ in range(h * w // 25):

        r = rng.randrange(1, h - 1)
        c = rng.randrange(1, w - 1)

        if (r + c) % 2:
            grid[r][c] = " "

    grid[1][1] = "A"

    goal_y = h - 2 - (h % 2 == 0)
    goal_x = w - 2 - (w % 2 == 0)

    grid[goal_y][goal_x] = "B"

    return [
        "".join(row)
        for row in grid
    ]


# ==========================================
# FIND START AND FINISH
# ==========================================

def locate(rows, mark):

    for r, row in enumerate(rows):

        if mark in row:
            return r, row.index(mark)

    raise ValueError("Missing endpoint.")


# ==========================================
# SEARCH RESULTS
# ==========================================

@dataclass
class Result:

    order: list
    parent: dict
    distance: dict
    goal: tuple
    milliseconds: float

    def path(self, end):

        route = []

        if end in self.parent:

            while end is not None:

                route.append(end)
                end = self.parent[end]

        return route[::-1]


# ==========================================
# BFS / DFS / A* ALGORITHMS
# ==========================================

def solve(rows, algorithm="BFS", exhaustive=False):

    start_time = perf_counter()

    start = locate(rows, "A")
    goal = locate(rows, "B")

    parent = {start: None}
    distance = {start: 0}

    order = []

    queue = deque([start])

    heap = [(0, 0, start)]

    astar = algorithm == "A*"

    while (heap if astar else queue):

        if astar:

            _, cost, cell = heappop(heap)

            if distance[cell] != cost:
                continue

        elif algorithm == "BFS":

            cell = queue.popleft()

        else:

            cell = queue.pop()

        order.append(cell)

        if cell == goal and not exhaustive:
            break

        r, c = cell

        for dr, dc in DIRECTIONS:

            y = r + dr
            x = c + dc

            nxt = (y, x)

            if not (
                0 <= y < len(rows)
                and 0 <= x < len(rows[0])
            ):
                continue

            if rows[y][x] == "#":
                continue

            cost = distance[cell] + 1

            if nxt in distance:

                if not astar or distance[nxt] <= cost:
                    continue

            parent[nxt] = cell
            distance[nxt] = cost

            if astar:

                estimate = (
                    abs(goal[0] - y)
                    + abs(goal[1] - x)
                )

                heappush(
                    heap,
                    (cost + estimate, cost, nxt)
                )

            else:

                queue.append(nxt)

    elapsed = (perf_counter() - start_time) * 1000

    return Result(
        order,
        parent,
        distance,
        goal,
        elapsed
    )


# ==========================================
# EXPORT SOLUTION
# ==========================================

def solution(rows, result, svg=False):

    route = result.path(result.goal)

    if not route:
        raise ValueError("No route to export.")

    grid = list(map(list, rows))

    for r, c in route[1:-1]:
        grid[r][c] = "."

    if not svg:

        return "\n".join(
            map("".join, grid)
        ) + "\n"

    width = len(rows[0])
    height = len(rows)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {width} {height}" '
        f'shape-rendering="crispEdges">'
    ]

    for r, row in enumerate(grid):

        for c, mark in enumerate(row):

            color = COLORS[mark]

            parts.append(
                f'<rect x="{c}" y="{r}" '
                f'width="1" height="1" '
                f'fill="{color}"/>'
            )

            if mark in "AB":

                parts.append(
                    f'<text x="{c + 0.5}" '
                    f'y="{r + 0.76}" '
                    f'font-size=".75" '
                    f'text-anchor="middle" '
                    f'fill="white">{mark}</text>'
                )

    return "\n".join(parts + ["</svg>"])


# ==========================================
# GRAPHICAL INTERFACE
# ==========================================

class Explorer:

    def __init__(self, root, source=HOME):

        self.root = root

        root.title("Maze Explorer | Raivo Nerets")
        root.geometry("1100x720")
        root.minsize(800, 530)

        self.job = None
        self.editing = False

        self.compare = tk.BooleanVar()
        self.all = tk.BooleanVar()
        self.shade = tk.BooleanVar()

        self.alg = tk.StringVar(value="BFS")
        self.tool = tk.StringVar(value="Wall")
        self.speed = tk.IntVar(value=2)
        self.step = tk.IntVar()

        self.create_menu()
        self.create_interface()

        self.load(source)

    # ======================================
    # MENU
    # ======================================

    def create_menu(self):

        bar = tk.Menu(self.root)

        self.root.config(menu=bar)

        file_menu = tk.Menu(bar, tearoff=False)
        search_menu = tk.Menu(bar, tearoff=False)
        maze_menu = tk.Menu(bar, tearoff=False)

        bar.add_cascade(
            label="File",
            menu=file_menu
        )

        bar.add_cascade(
            label="Search",
            menu=search_menu
        )

        bar.add_cascade(
            label="Maze",
            menu=maze_menu
        )

        file_menu.add_command(
            label="Open maze",
            command=self.open
        )

        file_menu.add_command(
            label="Save maze",
            command=self.save
        )

        file_menu.add_separator()

        file_menu.add_command(
            label="Export solution SVG",
            command=lambda: self.save("svg")
        )

        file_menu.add_command(
            label="Export solution TXT",
            command=lambda: self.save("txt")
        )

        search_menu.add_checkbutton(
            label="Explore all branches",
            variable=self.all,
            command=self.restart
        )

        search_menu.add_checkbutton(
            label="Compare algorithms",
            variable=self.compare,
            command=self.restart
        )

        search_menu.add_checkbutton(
            label="Shade by distance",
            variable=self.shade,
            command=self.restart
        )

        maze_menu.add_command(
            label="Generate maze",
            command=self.new
        )

        maze_menu.add_command(
            label="Edit maze",
            command=self.edit
        )

    # ======================================
    # BUTTONS AND CONTROLS
    # ======================================

    def create_interface(self):

        header = tk.Frame(
            self.root,
            bg="#172940"
        )

        header.pack(fill="x")

        tk.Label(
            header,
            text="MAZE   /   EXPLORER",
            font=("Arial", 16, "bold"),
            bg="#172940",
            fg="white",
            padx=18,
            pady=15
        ).pack(side="left")

        self.library = maps(HERE)

        self.select = ttk.Combobox(
            header,
            values=list(self.library),
            state="readonly",
            width=35
        )

        self.select.pack(
            side="right",
            padx=16
        )

        self.select.bind(
            "<<ComboboxSelected>>",
            lambda e: self.load(
                self.library[self.select.get()]
            )
        )

        self.controls = ttk.Frame(
            self.root,
            padding=8
        )

        self.controls.pack(fill="x")

        self.editor = ttk.Frame(
            self.root,
            padding=8
        )

        for name in (
            "Wall",
            "Erase",
            "Move A",
            "Move B"
        ):

            ttk.Radiobutton(
                self.editor,
                text=name,
                value=name,
                variable=self.tool
            ).pack(side="left", padx=8)

        ttk.Button(
            self.editor,
            text="Done",
            command=self.restart
        ).pack(side="right")

        alg = ttk.Combobox(
            self.controls,
            textvariable=self.alg,
            values=ALGORITHMS,
            width=6,
            state="readonly"
        )

        alg.pack(side="left")

        alg.bind(
            "<<ComboboxSelected>>",
            lambda e: self.restart()
        )

        self.play = ttk.Button(
            self.controls,
            text="Play",
            command=self.toggle
        )

        self.play.pack(side="left", padx=6)

        ttk.Button(
            self.controls,
            text="Reset",
            command=lambda: self.seek(0)
        ).pack(side="left", padx=2)

        ttk.Button(
            self.controls,
            text="Edit",
            command=self.edit
        ).pack(side="left", padx=2)

        ttk.Button(
            self.controls,
            text="Generate",
            command=self.new
        ).pack(side="left", padx=2)

        ttk.Checkbutton(
            self.controls,
            text="Compare",
            variable=self.compare,
            command=self.restart
        ).pack(side="left", padx=8)

        ttk.Combobox(
            self.controls,
            values=(
                1, 2, 5, 10, 25, 50,
                100, 250, 500, 1000
            ),
            textvariable=self.speed,
            width=6,
            state="readonly"
        ).pack(side="right")

        ttk.Label(
            self.controls,
            text="Speed: "
        ).pack(side="right")

        self.table = ttk.Frame(self.root)
        self.table.pack(fill="x")

        self.status = ttk.Label(
            self.root,
            padding=10,
            anchor="center"
        )

        self.status.pack(
            side="bottom",
            fill="x"
        )

        self.line = tk.Scale(
            self.root,
            orient="horizontal",
            variable=self.step,
            showvalue=False,
            highlightthickness=0,
            command=self.seek
        )

        self.line.pack(
            side="bottom",
            fill="x",
            padx=14
        )

        self.area = tk.Frame(
            self.root,
            bg="#e3eaf3"
        )

        self.area.pack(
            fill="both",
            expand=True
        )

        self.area.bind(
            "<Configure>",
            lambda e: self.draw()
        )

        self.root.bind(
            "<Left>",
            lambda e: self.key(-1)
        )

        self.root.bind(
            "<Right>",
            lambda e: self.key(1)
        )

        self.root.bind(
            "<space>",
            lambda e: self.key(0)
        )

    # ======================================
    # OPEN AND SAVE FILES
    # ======================================

    def load(self, path):

        try:

            text = path.read_text(
                encoding="utf-8-sig"
            )

            self.rows = parse(text)

        except (ValueError, OSError) as exc:

            messagebox.showerror(
                "Cannot open maze",
                str(exc)
            )

            if not hasattr(self, "rows"):
                self.rows = generate(17, 31)
                self.select.set("Generated")

        else:

            name = next(
                (
                    k for k, v in self.library.items()
                    if v == path
                ),
                path.name
            )

            self.select.set(name)

        self.restart()

    def open(self):

        self.pause()

        path = filedialog.askopenfilename(
            filetypes=[("Maze", "*.txt")]
        )

        if path:
            self.load(Path(path))

    def save(self, ext=None):

        self.pause()

        try:

            if ext:

                result = solve(
                    self.rows,
                    self.alg.get()
                )

                data = solution(
                    self.rows,
                    result,
                    ext == "svg"
                )

            else:

                data = "\n".join(self.rows) + "\n"

            name = filedialog.asksaveasfilename(
                defaultextension="." + (ext or "txt"),
                initialfile=(
                    "solution." + ext
                    if ext else "maze.txt"
                )
            )

            if name:

                Path(name).write_text(
                    data,
                    encoding="utf-8"
                )

                self.library = maps(HERE)

                self.select.config(
                    values=list(self.library)
                )

        except (OSError, ValueError) as exc:

            messagebox.showerror(
                "Cannot save",
                str(exc)
            )

    # ======================================
    # GENERATE NEW MAZE
    # ======================================

    def new(self):

        self.pause()

        size = simpledialog.askstring(
            "Generate maze",
            "Rows x columns (5-301 each)",
            initialvalue="21x35"
        )

        if not size:
            return

        try:

            h, w = map(
                int,
                size.lower().split("x")
            )

            if not (
                5 <= min(h, w)
                and max(h, w) <= 301
            ):
                raise ValueError

        except ValueError:

            messagebox.showerror(
                "Invalid size",
                "Enter a size such as 21x35."
            )

            return

        self.rows = generate(h, w)

        self.select.set("Generated")

        self.restart()

    # ======================================
    # RUN ALGORITHMS
    # ======================================

    def restart(self):

        self.pause()

        self.editing = False

        self.editor.pack_forget()

        self.controls.pack(
            before=self.table,
            fill="x"
        )

        self.line.config(state="normal")

        if self.compare.get():
            names = ALGORITHMS
        else:
            names = [self.alg.get()]

        self.results = {
            name: solve(
                self.rows,
                name,
                self.all.get()
            )
            for name in names
        }

        if self.shade.get():

            self.dist = solve(
                self.rows,
                "BFS",
                True
            ).distance

        else:

            self.dist = {}

        self.farthest = max(
            self.dist.values(),
            default=1
        ) or 1

        self.limit = max(
            len(result.order)
            for result in self.results.values()
        )

        self.line.config(to=self.limit)

        self.step.set(0)

        self.inspect = None

        self.boards()

    # ======================================
    # CREATE VISUAL BOARDS
    # ======================================

    def boards(self):

        for frame in (self.table, self.area):

            for child in frame.winfo_children():
                child.destroy()

        self.views = {}

        for name, result in self.results.items():

            steps = result.distance.get(
                result.goal,
                "No path"
            )

            if isinstance(steps, int):
                steps = f"{steps} steps"

            title = (
                f"{name}  |  {steps}  |  "
                f"{len(result.order)} visited  |  "
                f"{result.milliseconds:.2f} ms"
            )

            ttk.Label(
                self.table,
                text=(
                    "Draw on the grid"
                    if self.editing else title
                ),
                anchor="center",
                padding=6
            ).pack(
                side="left",
                expand=True,
                fill="x"
            )

            view = tk.Canvas(
                self.area,
                bg="#e3eaf3",
                highlightthickness=0,
                width=1,
                height=1
            )

            view.pack(
                side="left",
                fill="both",
                expand=True
            )

            view.bind(
                "<Button-1>",
                lambda e, a=name: self.click(e, a)
            )

            view.bind(
                "<B1-Motion>",
                lambda e, a=name: self.click(e, a, True)
            )

            self.views[name] = view

        self.root.update_idletasks()

        self.draw()

    # ======================================
    # MAZE EDITOR
    # ======================================

    def edit(self):

        if self.editing:
            return

        self.pause()

        self.editing = True

        self.controls.pack_forget()

        self.editor.pack(
            before=self.table,
            fill="x"
        )

        self.line.config(state="disabled")

        name = self.alg.get()

        self.results = {
            name: self.results[name]
        }

        self.inspect = None

        self.boards()

    def click(self, event, name, drag=False):

        ox, oy, size = event.widget.grid_info_px

        r = (event.y - oy) // size
        c = (event.x - ox) // size

        if not (
            0 <= r < len(self.rows)
            and 0 <= c < len(self.rows[0])
        ):
            return

        if self.editing:

            if self.rows[r][c] in "AB":
                return

            tool = self.tool.get()

            marks = {
                "Wall": "#",
                "Erase": " ",
                "Move A": "A",
                "Move B": "B"
            }

            mark = marks[tool]

            if mark in "AB":

                if drag:
                    return

                y, x = locate(self.rows, mark)

                self.rows[y] = (
                    self.rows[y][:x]
                    + " "
                    + self.rows[y][x + 1:]
                )

            self.rows[r] = (
                self.rows[r][:c]
                + mark
                + self.rows[r][c + 1:]
            )

            self.draw()

        elif not drag:

            visited = self.results[name].order[
                :self.step.get()
            ]

            if (r, c) in visited:

                self.pause()

                self.inspect = name, (r, c)

                self.draw()

    # ======================================
    # PLAYBACK
    # ======================================

    def key(self, delta):

        if not self.editing:

            if delta:
                self.seek(self.step.get() + delta)
            else:
                self.toggle()

        return "break"

    def pause(self):

        if self.job is not None:

            self.root.after_cancel(self.job)
            self.job = None

        self.play.config(text="Play")

    def seek(self, pos):

        self.pause()

        self.inspect = None

        self.step.set(
            max(0, min(self.limit, int(pos)))
        )

        self.draw()

    def toggle(self):

        if self.job is not None:

            self.pause()

        else:

            self.inspect = None

            if self.step.get() >= self.limit:
                self.step.set(0)

            self.play.config(text="Pause")

            self.tick()

    def tick(self):

        self.job = None

        position = min(
            self.limit,
            self.step.get() + self.speed.get()
        )

        self.step.set(position)

        self.draw()

        if self.step.get() < self.limit:

            self.job = self.root.after(
                32,
                self.tick
            )

        else:

            self.pause()

    # ======================================
    # DRAW MAZE
    # ======================================

    def draw(self):

        if not hasattr(self, "views"):
            return

        h = len(self.rows)
        w = len(self.rows[0])

        pos = self.step.get()

        status = (
            f"Event {pos} / {self.limit}     |     "
            "Blue: visited     |     Gold: route     |     "
            "Click a visited cell to inspect"
        )

        if self.editing:

            status = (
                "Draw walls or move endpoints. "
                "Click Done to finish."
            )

        for name, view in self.views.items():

            result = self.results[name]

            width = view.winfo_width()
            height = view.winfo_height()

            size = max(
                1,
                min(
                    (width - 12) // w,
                    (height - 12) // h
                )
            )

            ox = (width - w * size) // 2
            oy = (height - h * size) // 2

            view.grid_info_px = ox, oy, size

            pixels = [
                [COLORS[ch] for ch in row]
                for row in self.rows
            ]

            if not self.editing:

                # Distance shading

                for (r, c), d in self.dist.items():

                    f = d / self.farthest

                    pixels[r][c] = (
                        "#%02x%02x%02x"
                        % (
                            int(224 - 162 * f),
                            int(246 - 148 * f),
                            int(249 - 67 * f)
                        )
                    )

                # Visited cells

                for r, c in result.order[:pos]:

                    if not self.dist:
                        pixels[r][c] = "#83c6ed"

                # Final route

                if pos >= len(result.order):
                    end = result.goal
                else:
                    end = None

                if (
                    self.inspect
                    and self.inspect[0] == name
                ):

                    end = self.inspect[1]

                    status = (
                        f"{name} | "
                        f"Row {end[0] + 1}, "
                        f"column {end[1] + 1} | "
                        f"{result.distance[end]} steps from A"
                    )

                for r, c in result.path(end):
                    pixels[r][c] = COLORS["."]

                # Current position

                if pos and pos < len(result.order):

                    r, c = result.order[pos - 1]

                    pixels[r][c] = "#9844cd"

            # Start and finish

            for mark in "AB":

                r, c = locate(self.rows, mark)

                pixels[r][c] = COLORS[mark]

            img = tk.PhotoImage(
                width=w,
                height=h
            )

            img.put(
                " ".join(
                    "{" + " ".join(row) + "}"
                    for row in pixels
                )
            )

            view.image = img.zoom(size)

            view.delete("all")

            view.create_image(
                ox,
                oy,
                image=view.image,
                anchor="nw"
            )

            if size >= 10:

                for mark in "AB":

                    r, c = locate(
                        self.rows,
                        mark
                    )

                    view.create_text(
                        ox + (c + 0.5) * size,
                        oy + (r + 0.5) * size,
                        text=mark,
                        fill="white",
                        font=(
                            "Arial",
                            -int(size * 0.72),
                            "bold"
                        )
                    )

        if (
            self.shade.get()
            and not self.inspect
            and not self.editing
        ):

            status = (
                f"Event {pos} / {self.limit} | "
                "Darker blue: farther from A | "
                "Gold: route"
            )

        self.status.config(text=status)


# ==========================================
# START PROGRAM
# ==========================================

if __name__ == "__main__":

    window = tk.Tk()

    if len(sys.argv) > 1:
        source = Path(sys.argv[1])
    else:
        source = HOME

    app = Explorer(window, source)

    window.mainloop()