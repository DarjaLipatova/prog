# Game of Life (Konveja dzīves spēle) ar Tkinter logu.
#
# Palaišana: python game_of_life.py
#
# Noteikumi:
#   - dzīva šūna ar 2 vai 3 dzīviem kaimiņiem paliek dzīva, citādi nomirst;
#   - tukša šūna ar tieši 3 dzīviem kaimiņiem piedzimst.
#
# Vadība: kreisā peles poga uzzīmē šūnu, labā poga izdzēš.

import random
import tkinter as tk

# ---------------------------------------------------------------
# 1. Iestatījumi
# ---------------------------------------------------------------
ROWS = 40   # cik rindu
COLS = 60   # cik kolonnu
SIZE = 14   # vienas šūnas izmērs pikseļos


# ---------------------------------------------------------------
# 2. Režģis
# Režģis ir saraksts ar rindām. Katra rinda ir saraksts ar skaitļiem:
#   1 = dzīva šūna, 0 = tukša šūna.
# Piemēram grid[2][5] ir šūna 2. rindā un 5. kolonnā.
# ---------------------------------------------------------------
def make_empty_grid():
    grid = []
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            row.append(0)
        grid.append(row)
    return grid


grid = make_empty_grid()
running = False   # vai simulācija pašlaik iet


# ---------------------------------------------------------------
# 3. Kaimiņu skaitīšana
# Katrai šūnai ir 8 kaimiņi (augšā, lejā, sānos un pa diagonāli).
# ---------------------------------------------------------------
def count_neighbors(r, c):
    count = 0
    for dr in [-1, 0, 1]:          # rinda virs, tā pati, zem
        for dc in [-1, 0, 1]:      # kolonna pa kreisi, tā pati, pa labi
            if dr == 0 and dc == 0:
                continue           # pati šūna nav savs kaimiņš
            # Atlikums (%) savieno malas: ja ejam ārā pa labo malu,
            # nonākam kreisajā malā (tāpat augšā un apakšā).
            nr = (r + dr) % ROWS
            nc = (c + dc) % COLS
            count = count + grid[nr][nc]   # dzīva šūna pieskaita 1
    return count


# ---------------------------------------------------------------
# 4. Nākamā paaudze
# Taisām JAUNU režģi, lai visas šūnas mainītos vienlaicīgi.
# Ja mainītu veco režģi uzreiz, kaimiņu skaits sajuktu.
# ---------------------------------------------------------------
def next_generation():
    global grid                    # mainīsim mainīgo, kas ir ārpus funkcijas
    new_grid = make_empty_grid()
    for r in range(ROWS):
        for c in range(COLS):
            n = count_neighbors(r, c)
            if grid[r][c] == 1:
                # dzīva šūna izdzīvo ar 2 vai 3 kaimiņiem
                if n == 2 or n == 3:
                    new_grid[r][c] = 1
            else:
                # tukša šūna piedzimst ar tieši 3 kaimiņiem
                if n == 3:
                    new_grid[r][c] = 1
    grid = new_grid


# ---------------------------------------------------------------
# 5. Zīmēšana: izdzēšam visu un uzzīmējam dzīvās šūnas no jauna
# ---------------------------------------------------------------
def draw():
    canvas.delete("all")
    alive = 0
    for r in range(ROWS):
        for c in range(COLS):
            if grid[r][c] == 1:
                alive = alive + 1
                x = c * SIZE       # kolonna nosaka x (pa labi)
                y = r * SIZE       # rinda nosaka y (uz leju)
                canvas.create_rectangle(x, y, x + SIZE, y + SIZE, fill="lime", outline="black")
    info.config(text="Dzīvas šūnas: " + str(alive))


# ---------------------------------------------------------------
# 6. Taimeris
# Funkcija tick izpilda vienu soli un ar window.after
# palūdz Tkinter pēc brīža izsaukt tick atkal. Tā logs nesastingst.
# ---------------------------------------------------------------
def tick():
    if running:
        next_generation()
        draw()
    wait = 1000 // speed.get()     # ātrums 10 = 1000/10 = 100 ms starp soļiem
    window.after(wait, tick)


# ---------------------------------------------------------------
# 7. Pogu funkcijas
# ---------------------------------------------------------------
def start_stop():
    global running
    running = not running          # True kļūst par False un otrādi
    if running:
        start_button.config(text="Pauze")
    else:
        start_button.config(text="Start")


def random_fill():
    for r in range(ROWS):
        for c in range(COLS):
            if random.random() < 0.25:   # 25 % šūnu būs dzīvas
                grid[r][c] = 1
            else:
                grid[r][c] = 0
    draw()


def clear():
    global grid
    grid = make_empty_grid()
    draw()


def add_glider():
    # Glider ir figūra, kas pati "aizslīd" pa laukumu pa diagonāli.
    glider = [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]   # (rinda, kolonna)
    for cell in glider:
        r = cell[0] + 1
        c = cell[1] + 1
        grid[r][c] = 1
    draw()


# ---------------------------------------------------------------
# 8. Pele
# event.x un event.y ir peles pozīcija pikseļos.
# Dalot ar SIZE, iegūstam šūnas kolonnu un rindu.
# ---------------------------------------------------------------
def set_cell(event, value):
    r = event.y // SIZE
    c = event.x // SIZE
    if 0 <= r < ROWS and 0 <= c < COLS:   # vai klikšķis ir laukumā
        grid[r][c] = value
        draw()


def mouse_draw(event):
    set_cell(event, 1)


def mouse_erase(event):
    set_cell(event, 0)


# ---------------------------------------------------------------
# 9. Logs ar pogām un zīmēšanas laukumu
# ---------------------------------------------------------------
window = tk.Tk()
window.title("Game of Life")

bar = tk.Frame(window)             # josla, kurā stāv pogas
bar.pack()

start_button = tk.Button(bar, text="Start", width=6, command=start_stop)
start_button.pack(side="left")
tk.Button(bar, text="Nejauši", command=random_fill).pack(side="left")
tk.Button(bar, text="Glider", command=add_glider).pack(side="left")
tk.Button(bar, text="Notīrīt", command=clear).pack(side="left")

speed = tk.Scale(bar, from_=1, to=30, orient="horizontal", label="Ātrums")
speed.set(10)
speed.pack(side="left")

info = tk.Label(bar)
info.pack(side="left")

canvas = tk.Canvas(window, width=COLS * SIZE, height=ROWS * SIZE, bg="black")
canvas.pack()

# Piesaistām peles darbības funkcijām:
canvas.bind("<Button-1>", mouse_draw)     # kreisais klikšķis
canvas.bind("<B1-Motion>", mouse_draw)    # vilkšana ar kreiso pogu
canvas.bind("<Button-3>", mouse_erase)    # labais klikšķis
canvas.bind("<B3-Motion>", mouse_erase)   # vilkšana ar labo pogu

draw()
tick()
window.mainloop()   # logs paliek atvērts, līdz to aizver
