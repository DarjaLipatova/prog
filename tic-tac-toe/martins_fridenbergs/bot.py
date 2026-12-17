# 5-rindu Tic-Tac-Toe bots (laukums 15x15, Swap2 atklātne).
#
# Ideja: katrai brīvai rūtiņai saskaitām punktus:
#   - cik garu līniju TUR uztaisītu es (uzbrukums);
#   - cik garu līniju TUR uztaisītu pretinieks (aizsardzība).
# Bots iet uz rūtiņu, kurai ir visvairāk punktu.
#
# Laukums ir saraksts ar 15 rindām, katrā 15 simboli: "_" tukšs, "X" vai "O".

BOT_NAME = "Martins Fridenbergs"

SIZE = 15
EMPTY = "_"

# Četri virzieni, kuros var būt līnija: (rindas maiņa, kolonnas maiņa)
DIRECTIONS = [(0, 1),    # horizontāli
              (1, 0),    # vertikāli
              (1, 1),    # diagonāle uz leju pa labi
              (1, -1)]   # diagonāle uz leju pa kreisi


def inside(r, c):
    # Vai rūtiņa (r, c) ir laukumā?
    return 0 <= r < SIZE and 0 <= c < SIZE


# ---------------------------------------------------------------
# 1. Līnijas garums
# Iedomājamies, ka player noliek akmeni rūtiņā (r, c).
# Skaitām, cik viņa akmeņu sanāk pēc kārtas vienā virzienā
# un cik līnijas galu paliek brīvi (0, 1 vai 2).
# ---------------------------------------------------------------
def line_length(board, r, c, dr, dc, player):
    count = 1          # pats jaunais akmens
    free_ends = 0
    for step in [1, -1]:            # vispirms uz vienu pusi, tad uz otru
        nr = r + step * dr
        nc = c + step * dc
        # ejam, kamēr redzam savus akmeņus
        while inside(nr, nc) and board[nr][nc] == player:
            count = count + 1
            nr = nr + step * dr
            nc = nc + step * dc
        # vai līnijas galā ir tukša rūtiņa?
        if inside(nr, nc) and board[nr][nc] == EMPTY:
            free_ends = free_ends + 1
    return count, free_ends


# ---------------------------------------------------------------
# 2. Punkti par vienu līniju
# Garāka līnija = vairāk punktu. Ja abi gali brīvi, līnija ir bīstamāka.
# ---------------------------------------------------------------
def line_points(count, free_ends):
    if count >= 5:
        return 1000000          # pieci pēc kārtas = uzvara
    if free_ends == 0:
        return 0                # abi gali aizsprostoti, līnija neder
    if count == 4:
        if free_ends == 2:
            return 100000       # atvērtu četrinieku vairs nevar apturēt
        return 10000
    if count == 3:
        if free_ends == 2:
            return 5000
        return 500
    if count == 2:
        if free_ends == 2:
            return 200
        return 50
    return 1


# ---------------------------------------------------------------
# 3. Punkti par rūtiņu = punktu summa visos 4 virzienos
# ---------------------------------------------------------------
def cell_points(board, r, c, player):
    total = 0
    for direction in DIRECTIONS:
        dr = direction[0]
        dc = direction[1]
        count, free_ends = line_length(board, r, c, dr, dc, player)
        total = total + line_points(count, free_ends)
    return total


# ---------------------------------------------------------------
# 4. Vai blakus (2 rūtiņu attālumā) ir kāds akmens?
# Tālas tukšas rūtiņas nav vērts pārbaudīt, tas tikai tērē laiku.
# ---------------------------------------------------------------
def near_stone(board, r, c):
    for nr in range(r - 2, r + 3):
        for nc in range(c - 2, c + 3):
            if inside(nr, nc) and board[nr][nc] != EMPTY:
                return True
    return False


# ---------------------------------------------------------------
# 5. GALVENĀ FUNKCIJA: izvēlas gājienu
# board netiek mainīts, mēs to tikai lasām.
# ---------------------------------------------------------------
def get_move(board, player):
    if player == "X":
        enemy = "O"
    else:
        enemy = "X"

    best_move = None
    best_points = -1
    for r in range(SIZE):
        for c in range(SIZE):
            # izlaižam aizņemtās un tālās rūtiņas
            if board[r][c] != EMPTY or not near_stone(board, r, c):
                continue
            attack = cell_points(board, r, c, player)    # cik labi man
            defense = cell_points(board, r, c, enemy)    # cik labi pretiniekam
            # Uzbrukumu reizinām ar 1.1: ja abi var uztaisīt piecus,
            # labāk uzvarēt pašam, nevis bloķēt.
            points = attack * 1.1 + defense
            if points > best_points:
                best_points = points
                best_move = (r, c)

    # Ja laukums tukšs, near_stone neatrod neko - ejam centrā.
    if best_move is None:
        if board[7][7] == EMPTY:
            return (7, 7)
        # (ļoti reti) centrs aizņemts - ņemam pirmo brīvo rūtiņu
        for r in range(SIZE):
            for c in range(SIZE):
                if board[r][c] == EMPTY:
                    return (r, c)
    return best_move


# ---------------------------------------------------------------
# 6. Swap2 atklātne
# ---------------------------------------------------------------
def swap2_propose(board):
    # Mēs sākam: noliekam 2 X un 1 O centrā, aptuveni līdzsvaroti.
    return [(7, 7, "X"), (8, 8, "O"), (6, 9, "X")]


def swap2_respond(board):
    # Pretinieks sāka: ņemam O, jo O iet nākamais un var uzreiz bloķēt X.
    return {"action": "TAKE_O"}


def swap2_final_choice(board):
    # Pēc PLACE_TWO ņemam O, jo O iet nākamais.
    return "O"


# ---------------------------------------------------------------
# 7. Pārbaude (palaižas tikai ar komandu: python bot.py)
# ---------------------------------------------------------------
if __name__ == "__main__":
    board = []
    for r in range(SIZE):
        board.append([EMPTY] * SIZE)
    assert get_move(board, "X") == (7, 7)            # tukšs laukums -> centrs

    for c in range(3, 7):
        board[5][c] = "X"                             # X ir četri pēc kārtas
    assert get_move(board, "X") in [(5, 2), (5, 7)]   # X pabeidz piecinieku
    assert get_move(board, "O") in [(5, 2), (5, 7)]   # O bloķē
    print("OK")
