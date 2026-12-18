# Spēle pret botu. Palaišana: python gui.py
#
# Swap2 vienkāršoti: bots noliek pirmās 3 figūras, tu izvēlies X vai O.
# Tad gājienus izdara pārmaiņus, sāk O.
# Šis fails tikai zīmē laukumu. Gājienus izdomā bot.py.

import tkinter as tk

from bot import get_move, swap2_propose

SIZE = 15     # laukums 15x15
CELL = 36     # rūtiņas izmērs pikseļos
EMPTY = "_"

# Spēles stāvoklis
board = []
for r in range(SIZE):
    board.append([EMPTY] * SIZE)
human = None        # cilvēka simbols ("X" vai "O"); None = vēl nav izvēlēts
turn = "O"          # kuram tagad gājiens
game_over = False


# ---------------------------------------------------------------
# 1. Vai pēdējais akmens (r, c) izveidoja 5 pēc kārtas?
# ---------------------------------------------------------------
def is_win(r, c):
    player = board[r][c]
    for direction in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        dr = direction[0]
        dc = direction[1]
        count = 1
        for step in [1, -1]:        # skaitām uz abām pusēm
            nr = r + step * dr
            nc = c + step * dc
            while 0 <= nr < SIZE and 0 <= nc < SIZE and board[nr][nc] == player:
                count = count + 1
                nr = nr + step * dr
                nc = nc + step * dc
        if count >= 5:
            return True
    return False


# ---------------------------------------------------------------
# 2. Zīmēšana: līnijas un akmeņi
# ---------------------------------------------------------------
def draw():
    canvas.delete("all")
    half = CELL // 2
    for i in range(SIZE):
        p = i * CELL + half
        canvas.create_line(half, p, SIZE * CELL - half, p)   # horizontālā līnija
        canvas.create_line(p, half, p, SIZE * CELL - half)   # vertikālā līnija
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == "X":
                color = "black"
            elif board[r][c] == "O":
                color = "white"
            else:
                continue            # tukša rūtiņa - nezīmējam
            x = c * CELL + 4
            y = r * CELL + 4
            canvas.create_oval(x, y, x + CELL - 8, y + CELL - 8, fill=color)


# ---------------------------------------------------------------
# 3. Nolikt akmeni, pārbaudīt uzvaru un nodot gājienu otram
# ---------------------------------------------------------------
def play(r, c):
    global turn, game_over
    board[r][c] = turn
    draw()

    if is_win(r, c):
        if turn == human:
            status.config(text="Tu uzvarēji!")
        else:
            status.config(text="Bots uzvarēja.")
        game_over = True
        return

    # gājiens otram spēlētājam
    if turn == "O":
        turn = "X"
    else:
        turn = "O"

    if turn == human:
        status.config(text="Tavs gājiens (" + human + ")")
    else:
        status.config(text="Bots domā...")
        window.after(200, bot_turn)   # mazs pārtraukums, lai redz tavu gājienu


def bot_turn():
    # Botam dodam laukuma KOPIJU, lai tas nevarētu sabojāt īsto laukumu.
    copy = []
    for row in board:
        copy.append(row[:])
    move = get_move(copy, turn)
    play(move[0], move[1])


# ---------------------------------------------------------------
# 4. Cilvēks izvēlas krāsu
# ---------------------------------------------------------------
def choose(symbol):
    global human
    human = symbol
    buttons.pack_forget()           # krāsas pogas vairs nav vajadzīgas
    if turn == human:
        status.config(text="Tavs gājiens (" + human + ")")
    else:
        bot_turn()


def choose_x():
    choose("X")


def choose_o():
    choose("O")


# ---------------------------------------------------------------
# 5. Klikšķis uz laukuma
# ---------------------------------------------------------------
def click(event):
    r = event.y // CELL             # pikseļi -> rūtiņas numurs
    c = event.x // CELL
    if human is None or game_over or turn != human:
        return                      # tagad nav tavs gājiens
    if 0 <= r < SIZE and 0 <= c < SIZE and board[r][c] == EMPTY:
        play(r, c)


# ---------------------------------------------------------------
# 6. Logs
# ---------------------------------------------------------------
window = tk.Tk()
window.title("Tic-Tac-Toe pret botu")

status = tk.Label(window, text="Bots nolika 3 figūras. Izvēlies krāsu!", font=("Arial", 12))
status.pack()

buttons = tk.Frame(window)
buttons.pack()
tk.Button(buttons, text="Spēlēšu X (melnie)", command=choose_x).pack(side="left")
tk.Button(buttons, text="Spēlēšu O (baltie)", command=choose_o).pack(side="left")

canvas = tk.Canvas(window, width=SIZE * CELL, height=SIZE * CELL, bg="burlywood")
canvas.pack()
canvas.bind("<Button-1>", click)

# Swap2 sākums: bots noliek 3 figūras
for move in swap2_propose(board):
    r = move[0]
    c = move[1]
    symbol = move[2]
    board[r][c] = symbol
draw()
window.mainloop()
