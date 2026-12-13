
# 5-rindu Tic-Tac-Toe ar Swap2
# Autore: Žanete Zunda
# Latvijas Universitāte

import time

BOT_NAME: str = "QUEEN Z"

SIZE = 15
EMPTY = "_"

DIRECTIONS = [
    (0, 1),
    (1, 0),
    (1, 1),
    (1, -1)
]


# Pretinieka simbola noteikšana
def opponent(player):
    return "O" if player == "X" else "X"


# Koordinātu pārbaude
def inside(r, c):
    return 0 <= r < SIZE and 0 <= c < SIZE


# Brīvo rūtiņu atrašana
def empty_cells(board):
    return [
        (r, c)
        for r in range(SIZE)
        for c in range(SIZE)
        if board[r][c] == EMPTY
    ]


# Figūru virknes analīze
def line_info(board, r, c, player, dr, dc):
    count = 1
    ends = 0

    for sign in (1, -1):
        nr = r + dr * sign
        nc = c + dc * sign

        while inside(nr, nc) and board[nr][nc] == player:
            count += 1
            nr += dr * sign
            nc += dc * sign

        if inside(nr, nc) and board[nr][nc] == EMPTY:
            ends += 1

    return count, ends


# Uzvaras gājiena pārbaude
def winning_move(board, r, c, player):
    for dr, dc in DIRECTIONS:
        count, _ = line_info(
            board, r, c, player, dr, dc
        )

        if count >= 5:
            return True

    return False


# Figūru kombināciju novērtēšana
def pattern_score(count, ends):

    if count >= 5:
        return 10000000

    if count == 4:
        return {0: 0, 1: 50000, 2: 500000}[ends]

    if count == 3:
        return {0: 0, 1: 1000, 2: 12000}[ends]

    if count == 2:
        return {0: 0, 1: 80, 2: 500}[ends]

    return ends * 10


# Potenciālā gājiena novērtēšana
def evaluate_move(board, r, c, player):

    score = 0
    threats = 0

    for dr, dc in DIRECTIONS:

        count, ends = line_info(
            board, r, c, player, dr, dc
        )

        score += pattern_score(count, ends)

        if count >= 3 and ends == 2:
            threats += 1

        elif count == 4 and ends == 1:
            threats += 1

    # Vairāki vienlaicīgi draudi
    if threats >= 2:
        score += 100000

    # Kombināciju analīze ar tukšām rūtiņām
    values = [0, 2, 40, 700, 15000, 10000000]
    enemy = opponent(player)

    for dr, dc in DIRECTIONS:

        for offset in range(-4, 1):

            own = 0
            valid = True

            for i in range(5):

                nr = r + (offset + i) * dr
                nc = c + (offset + i) * dc

                if not inside(nr, nc):
                    valid = False
                    break

                if (nr, nc) == (r, c):
                    cell = player
                else:
                    cell = board[nr][nc]

                if cell == enemy:
                    valid = False
                    break

                if cell == player:
                    own += 1

            if valid:
                score += values[own]

    return score


# Potenciālo gājienu atrašana
def candidate_moves(board):

    occupied = [
        (r, c)
        for r in range(SIZE)
        for c in range(SIZE)
        if board[r][c] != EMPTY
    ]

    if not occupied:
        return [(7, 7)]

    candidates = set()

    for r, c in occupied:

        for dr in range(-2, 3):
            for dc in range(-2, 3):

                nr = r + dr
                nc = c + dc

                if inside(nr, nc):
                    if board[nr][nc] == EMPTY:
                        candidates.add((nr, nc))

    # Vispirms pārbauda laukuma centram tuvākās rūtiņas
    return sorted(
        candidates,
        key=lambda p: (
            abs(p[0] - 7) + abs(p[1] - 7),
            p[0],
            p[1]
        )
    )


# Labākā gājiena meklēšana
def choose_move(board, player, deadline):

    enemy = opponent(player)

    candidates = candidate_moves(board)

    if not candidates:
        candidates = empty_cells(board)

    if not candidates:
        raise ValueError("Laukums ir pilns!")

    # Drošs rezerves gājiens
    best_move = candidates[0]

    # 1. Tūlītēja uzvara
    for r, c in candidates:

        if winning_move(board, r, c, player):
            return (r, c)

    # 2. Pretinieka uzvaras bloķēšana
    for r, c in candidates:

        if winning_move(board, r, c, enemy):
            return (r, c)

    # 3. Uzbrukuma un aizsardzības analīze
    best_score = float("-inf")

    for r, c in candidates:

        if time.perf_counter() >= deadline:
            break

        attack = evaluate_move(
            board, r, c, player
        )

        defense = evaluate_move(
            board, r, c, enemy
        )

        center_bonus = (
            14 - abs(r - 7) - abs(c - 7)
        )

        score = (
            attack
            + defense * 1.15
            + center_bonus
        )

        if score > best_score:

            best_score = score
            best_move = (r, c)

    return best_move


# OBLIGĀTĀ FUNKCIJA NR. 1
# Galvenā spēles lēmumu funkcija
def get_move(board, player):

    deadline = time.perf_counter() + 0.75

    return choose_move(
        board, player, deadline
    )


# OBLIGĀTĀ FUNKCIJA NR. 2
# Swap2 sākuma pozīcija
def swap2_propose(board):

    return [
        (7, 7, "X"),
        (7, 8, "O"),
        (8, 8, "X")
    ]


# Krāsas potenciāla novērtēšana
def color_strength(board, player, deadline):

    scores = []

    for r, c in candidate_moves(board):

        if time.perf_counter() >= deadline:
            break

        score = evaluate_move(
            board, r, c, player
        )

        scores.append(score)

    scores.sort(reverse=True)

    return sum(scores[:3])


# OBLIGĀTĀ FUNKCIJA NR. 3
# Swap2 otrā spēlētāja izvēle
def swap2_respond(board):

    start = time.perf_counter()
    deadline = start + 0.75

    x_strength = color_strength(
        board, "X", start + 0.15
    )

    o_strength = color_strength(
        board, "O", start + 0.30
    )

    # O krāsai ir nākamā gājiena priekšrocība
    o_strength *= 1.5

    if x_strength > o_strength * 1.2:
        return {"action": "TAKE_X"}

    if o_strength > x_strength * 1.2:
        return {"action": "TAKE_O"}

    # Līdzvērtīgā situācijā pievieno divas figūras
    # Oriģinālais laukums netiek mainīts
    copy_board = [row[:] for row in board]

    r1, c1 = choose_move(
        copy_board, "X", start + 0.50
    )

    copy_board[r1][c1] = "X"

    r2, c2 = choose_move(
        copy_board, "O", deadline
    )

    return {
        "action": "PLACE_TWO",
        "moves": [
            (r1, c1, "X"),
            (r2, c2, "O")
        ]
    }


# OBLIGĀTĀ FUNKCIJA NR. 4
# Swap2 noslēdzošā krāsas izvēle
def swap2_final_choice(board):

    start = time.perf_counter()

    x_strength = color_strength(
        board, "X", start + 0.30
    )

    o_strength = color_strength(
        board, "O", start + 0.65
    )

    o_strength *= 1.5

    if x_strength > o_strength:
        return "X"

    return "O"
