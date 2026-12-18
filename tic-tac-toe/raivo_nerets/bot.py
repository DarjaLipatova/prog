from functools import lru_cache
from time import perf_counter


# ==========================================
# RAIVO PULSE
# Tic-Tac-Toe 15x15 - Swap2
# Raivo Nerets
# ==========================================

BOT_NAME = "Raivo Pulse"

WIN = 10**8

# Horizontalais, diagonales un vertikalais virziens

DIR = (1, 24, 25, 26)

# Spelejamo sunu indeksi ar aizsargmalam

CELLS = tuple(
    125 + 25 * r + c
    for r in range(15)
    for c in range(15)
)


# ==========================================
# 1. LINIJU ANALIZE
# ==========================================

@lru_cache(60000)
def line(s):

    # 0 = tuksa vieta
    # 1 = savs simbols
    # 2 = pretinieka simbols
    # 3 = laukuma mala

    # Pieci simboli pec kartas

    if b"11111" in s:
        return WIN

    gaps = set()

    value = 0

    # Parbauda visus piecu sunu posmus

    for i in range(5):

        w = s[i:i + 5]

        if b"2" in w or b"3" in w:
            continue

        n = w.count(b"1")

        if n == 4:

            gaps.add(
                i + w.index(b"0")
            )

        value += (
            0,
            1,
            15,
            150,
            500,
            0
        )[n]

    # Divas iespejas uzvaret nakamaja gajiena

    if len(gaps) >= 2:
        return 800000

    # Viena iespeja uzvaret nakamaja gajiena

    if gaps:
        return 30000

    # Atvertie trijnieki

    if any(
        p in s
        for p in (
            b"01110",
            b"011010",
            b"010110"
        )
    ):
        return 4000

    return value


# ==========================================
# 2. POZICIJAS NOVERTEJUMS
# ==========================================

def score(lines):

    best = max(lines)

    if best >= 800000:
        return best

    threes = sum(
        v >= 4000
        for v in lines
    )

    bonus = 0

    # Dubultie draudi

    if threes >= 2:

        if best >= 30000:
            bonus = 150000

        else:
            bonus = 60000

    return sum(lines) + bonus


# ==========================================
# 3. GALVENA DOMASANAS FUNKCIJA
# ==========================================

def think(board, player, budget):

    end = perf_counter() + budget

    # Izveido savu laukuma kopiju
    # Originalais board netiek mainits

    data = (
        b"3" * 125
        + b"".join(
            "".join(row)
            .encode()
            .replace(b"_", b"0")
            .replace(b"X", b"1")
            .replace(b"O", b"2")
            + b"3" * 10
            for row in board
        )
        + b"3" * 125
    )

    # Brivas sunas

    free = [
        i for i in CELLS
        if data[i] == 48
    ]

    if not free:
        return 0, None

    # Tuksa laukuma centrs

    if len(free) == 225:
        return 0, (7, 7)

    side = 49 if player == "X" else 50

    flip = bytes.maketrans(
        b"12",
        b"21"
    )

    # Saglaba ieprieks atrastos labakos gajienus

    hints = {}

    # ======================================
    # 4. NEGAMAX UN ALPHA-BETA
    # ======================================

    def search(
        b,
        me,
        depth,
        alpha,
        beta,
        ply
    ):

        # Laika kontrole

        if perf_counter() >= end:
            raise TimeoutError

        moves = []

        blocks = []

        attack = 0

        danger = 0

        fork = None

        # Apskata iespejamos gajienus

        for i in free:

            if b[i] != 48:
                continue

            # Neapskata vietas talu no figuras

            if all(
                b[i + d] not in (49, 50)
                and b[i - d] not in (49, 50)
                for d in DIR
            ):
                continue

            a = []

            z = []

            # Analize visus cetrus virzienus

            for d in DIR:

                s = (
                    b[i - 4 * d:i:d]
                    + b"1"
                    + b[i + d:i + 4 * d + 1:d]
                )

                # X speka novertejums

                a.append(
                    line(s)
                )

                # O speka novertejums

                z.append(
                    line(
                        s[:4].translate(flip)
                        + b"1"
                        + s[5:].translate(flip)
                    )
                )

            x = score(a)

            o = score(z)

            # Pielago novertejumu speletajam

            if me == 50:

                x, o = o, x

            # TULITEJA UZVARA

            if x >= WIN:
                return WIN - ply, i

            # PRETINIEKA UZVARAS BLOKESANA

            if o >= WIN:

                blocks.append(i)

            # Dubulta uzvaras iespeja

            if x >= 800000:

                fork = i

            attack = max(attack, x)

            danger = max(danger, o)

            # Apvieno uzbrukumu un aizsardzibu

            moves.append(
                (11 * x + 10 * o, i)
            )

        # Nav vairak gajienu

        if not moves:
            return 0, None

        # Pretiniekam ir divas uzvaras vietas

        if len(blocks) > 1:

            return (
                -WIN + ply + 1,
                blocks[0]
            )

        # Kartosana pec gajiena stipruma

        moves.sort(reverse=True)

        # Piespiesta uzvara ar dubultu draudu

        if not blocks and fork is not None:

            return (
                WIN - ply - 2,
                fork
            )

        # Sasniegts meklesanas dzilums

        if depth <= 0 and (
            not blocks or depth <= -6
        ):

            return (
                attack - danger * 3 // 4,
                moves[0][1]
            )

        # Izvelas perspektivakos gajienus

        choices = blocks or [
            i for _, i in moves[
                :12 if not ply else 7
            ]
        ]

        # Iepriekseja iteracija atrasto
        # labako gajienu parbauda pirmo

        first = hints.get(b)

        if first in choices:

            choices.remove(first)

            choices.insert(0, first)

        best = -2 * WIN

        move = choices[0]

        # ==================================
        # 5. PRETINIEKA ATBILZU ANALIZE
        # ==================================

        for i in choices:

            child = (
                b[:i]
                + bytes([me])
                + b[i + 1:]
            )

            val = -search(
                child,
                99 - me,
                depth - 1,
                -beta,
                -alpha,
                ply + 1
            )[0]

            if val > best:

                best = val

                move = i

            alpha = max(
                alpha,
                best
            )

            # Alpha-Beta nogriesana

            if alpha >= beta:

                break

        hints[b] = move

        return best, move

    # ======================================
    # 6. ITERATIVA PADZILINASANA
    # ======================================

    result = 0

    move = free[0]

    for depth in range(1, 10):

        try:

            val, idx = search(
                data,
                side,
                depth,
                -2 * WIN,
                2 * WIN,
                0
            )

        except TimeoutError:

            break

        if idx is not None:

            result = val

            move = idx

        # Atrasta piespiesta uzvara
        # vai zaudejums meklesanas ietvaros

        if abs(val) > WIN // 2:

            break

    return result, divmod(
        move - 125,
        25
    )


# ==========================================
# 7. OBLIGATA GAJIENA FUNKCIJA
# ==========================================

def get_move(board, player):

    return think(
        board,
        player,
        0.48
    )[1]


# ==========================================
# 8. SWAP2 SAKUMA POZICIJA
# ==========================================

def swap2_propose(board):

    return [
        (7, 7, "X"),
        (6, 9, "X"),
        (8, 7, "O")
    ]


# ==========================================
# 9. SWAP2 KRASAS IZVELE
# ==========================================

def swap2_final_choice(board):

    value, _ = think(
        board,
        "O",
        0.28
    )

    if value >= 0:
        return "O"

    return "X"


# ==========================================
# 10. SWAP2 ATBILDE
# ==========================================

def swap2_respond(board):

    return {
        "action": (
            "TAKE_"
            + swap2_final_choice(board)
        )
    }


# ==========================================
# 11. TESTESANA
# ==========================================

if __name__ == "__main__":

    board = [
        ["_"] * 15
        for _ in range(15)
    ]

    print("=" * 50)

    print("BOTS:", BOT_NAME)

    print(
        "Swap2 sakums:",
        swap2_propose(board)
    )

    print("=" * 50)

    # Parbauda uzvaru un blokesanu

    for c in (0, 1, 3, 4):

        board[7][c] = "X"

    for player in "XO":

        start = perf_counter()

        move = get_move(
            board,
            player
        )

        elapsed = perf_counter() - start

        print(
            "Speletajs:",
            player,
            "| Gajiens:",
            move,
            "| Laiks:",
            round(elapsed, 3),
            "s"
        )

        assert move == (7, 2)

    print("=" * 50)

    print("ABI TESTI IZTURETI!")

    print("=" * 50)