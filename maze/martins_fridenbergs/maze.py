# Labirints: atrod ceļu no A līdz B un parāda to kā PacMan.
#
# Palaišana: python maze.py
#   - kreisajā pusē izvēlies karti;
#   - spied "BFS" vai "DFS", lai redzētu, kā ceļš tiek meklēts;
#   - "Salīdzināt" izdrukā konsolē soļu skaitu un laiku visām kartēm.
#
# Kartes simboli: # = siena, atstarpe = eja, A = sākums, B = mērķis.

import glob
import os
import time
import tkinter as tk

# Mape maze/ (viena mape virs šī faila mapes).
MAZE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


# ---------------------------------------------------------------
# 1. Kartes nolasīšana
# Atgriež trīs lietas: karti (rindu saraksts), sākumu A un mērķi B.
# Ja fails nav derīga karte, atgriež None.
# ---------------------------------------------------------------
def load_maze(filename):
    file = open(filename, encoding="utf-8", errors="ignore")
    lines = []
    for line in file:
        line = line.rstrip("\n")   # noņemam rindas beigu simbolu
        if line.strip() != "":     # tukšās rindas izlaižam
            lines.append(line)
    file.close()

    if len(lines) == 0:
        return None

    # Visām rindām jābūt vienā garumā. Īsās papildinām ar sienām "#".
    width = 0
    for line in lines:
        width = max(width, len(line))
    grid = []
    for line in lines:
        grid.append(line.ljust(width, "#"))

    # Meklējam A un B. Katram jābūt tieši vienam.
    start = None
    goal = None
    a_count = 0
    b_count = 0
    for r in range(len(grid)):
        for c in range(width):
            if grid[r][c] == "A":
                start = (r, c)
                a_count = a_count + 1
            if grid[r][c] == "B":
                goal = (r, c)
                b_count = b_count + 1
    if a_count != 1 or b_count != 1:
        return None
    return grid, start, goal


# ---------------------------------------------------------------
# 2. Visu karšu atrašana
# glob ar "**" meklē .txt failus mapē maze/ un VISĀS tās apakšmapēs,
# tāpēc automātiski atrod arī kursa biedru kartes.
# ---------------------------------------------------------------
def find_maps():
    maps = []
    pattern = os.path.join(MAZE_DIR, "**", "*.txt")
    for filename in sorted(glob.glob(pattern, recursive=True)):
        if load_maze(filename) is not None:   # ņemam tikai derīgās kartes
            maps.append(filename)
    return maps


# ---------------------------------------------------------------
# 3. Ceļa meklēšana (BFS un DFS)
#
# Abiem algoritmiem ir saraksts "todo" ar šūnām, kas vēl jāapskata.
#   BFS ņem šūnu no saraksta SĀKUMA -> vispirms apskata tuvās šūnas,
#       tāpēc vienmēr atrod ĪSĀKO ceļu.
#   DFS ņem šūnu no saraksta BEIGĀM -> iet dziļi vienā virzienā,
#       ceļš var būt garāks.
#
# came_from atceras, no kuras šūnas mēs atnācām uz katru šūnu.
# Atgriež: (ceļš no A līdz B, visas apmeklētās šūnas).
# ---------------------------------------------------------------
def search(grid, start, goal, algorithm):
    came_from = {start: None}   # sākumā neviens uz A nav atvedis
    todo = [start]
    visited = []

    while len(todo) > 0:
        if algorithm == "BFS":
            cell = todo.pop(0)    # pirmā šūna sarakstā
        else:
            cell = todo.pop()     # pēdējā šūna sarakstā
        visited.append(cell)

        if cell == goal:          # mērķis atrasts
            break

        # Četri kaimiņi: augšā, lejā, pa kreisi, pa labi.
        r = cell[0]
        c = cell[1]
        neighbors = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        for n in neighbors:
            nr = n[0]
            nc = n[1]
            inside = 0 <= nr < len(grid) and 0 <= nc < len(grid[0])
            if inside and grid[nr][nc] != "#" and n not in came_from:
                came_from[n] = cell   # atcerēsimies, no kurienes atnācām
                todo.append(n)

    # Ceļu saliekam, ejot atpakaļ no B līdz A pa came_from.
    path = []
    if goal in came_from:
        cell = goal
        while cell is not None:
            path.append(cell)
            cell = came_from[cell]
        path.reverse()            # lai ceļš būtu no A līdz B
    return path, visited


# ---------------------------------------------------------------
# 4. Salīdzināšana: soļi un laiks visām kartēm un abiem algoritmiem
# ---------------------------------------------------------------
def compare():
    print("Karte".ljust(45), "Alg.", "Soļi".rjust(6), "Laiks ms".rjust(9))
    for filename in find_maps():
        grid, start, goal = load_maze(filename)
        for algorithm in ["BFS", "DFS"]:
            t0 = time.time()
            path, visited = search(grid, start, goal, algorithm)
            ms = (time.time() - t0) * 1000
            name = os.path.relpath(filename, MAZE_DIR)
            steps = len(path) - 1   # 5 šūnas ceļā = 4 soļi
            print(name.ljust(45), algorithm.ljust(4), str(steps).rjust(6), str(round(ms, 2)).rjust(9))


# ---------------------------------------------------------------
# 5. Zīmēšana
# ---------------------------------------------------------------
def square(r, c, color):
    # Uzzīmē vienu kvadrātiņu rindā r un kolonnā c.
    x = c * size
    y = r * size
    canvas.create_rectangle(x, y, x + size, y + size, fill=color, outline="")


def show_map(event=None):
    # Nolasa sarakstā izvēlēto karti un uzzīmē to.
    global grid, start, goal, size
    selected = listbox.curselection()
    if len(selected) == 0:
        return
    grid, start, goal = load_maze(maps[selected[0]])

    # Šūnas izmēru izvēlamies tā, lai visa karte ietilpst logā (900 x 650).
    size = min(900 // len(grid[0]), 650 // len(grid))
    size = max(size, 2)

    canvas.delete("all")
    for r in range(len(grid)):
        for c in range(len(grid[0])):
            if grid[r][c] == "#":
                square(r, c, "blue")
    square(start[0], start[1], "green")
    square(goal[0], goal[1], "red")


# ---------------------------------------------------------------
# 6. Animācija
# ---------------------------------------------------------------
def solve(algorithm):
    show_map()
    path, visited = search(grid, start, goal, algorithm)
    result.config(text=algorithm + ": " + str(len(path) - 1) + " soļi, apmeklētas "
                  + str(len(visited)) + " šūnas")
    for cell in visited:            # pelēks = šūnas, ko algoritms apskatīja
        square(cell[0], cell[1], "gray25")
    move_pacman(path, 0)


def move_pacman(path, i):
    # PacMan uzzīmē i-tajā ceļa šūnā, tad ar window.after
    # pēc brīža izsauc šo pašu funkciju ar nākamo šūnu.
    if i >= len(path):
        return
    r = path[i][0]
    c = path[i][1]
    square(r, c, "yellow")          # dzeltena taka aiz PacMan
    canvas.delete("pacman")         # izdzēšam veco PacMan
    # PacMan ir aplis ar izgrieztu "muti" (arc ar 300 grādiem).
    canvas.create_arc((c - 1) * size, (r - 1) * size, (c + 2) * size, (r + 2) * size,
                      start=30, extent=300, fill="gold", tags="pacman")
    delay = max(1, 3000 // len(path))   # viss ceļš aizņem ~3 sekundes
    window.after(delay, move_pacman, path, i + 1)


def solve_bfs():
    solve("BFS")


def solve_dfs():
    solve("DFS")


# ---------------------------------------------------------------
# 7. Logs
# ---------------------------------------------------------------
window = tk.Tk()
window.title("Labirints")
maps = find_maps()

side = tk.Frame(window)             # kreisā puse: saraksts un pogas
side.pack(side="left", fill="y")

listbox = tk.Listbox(side, width=40, height=25, exportselection=False)
for filename in maps:
    listbox.insert("end", os.path.relpath(filename, MAZE_DIR))
listbox.pack()
listbox.bind("<<ListboxSelect>>", show_map)   # izvēloties karti, to uzzīmē

tk.Button(side, text="BFS", command=solve_bfs).pack(fill="x")
tk.Button(side, text="DFS", command=solve_dfs).pack(fill="x")
tk.Button(side, text="Salīdzināt (konsolē)", command=compare).pack(fill="x")
result = tk.Label(side)
result.pack()

canvas = tk.Canvas(window, width=900, height=650, bg="black")
canvas.pack(side="left")

listbox.selection_set(0)            # sākumā izvēlēta pirmā karte
show_map()
window.mainloop()
