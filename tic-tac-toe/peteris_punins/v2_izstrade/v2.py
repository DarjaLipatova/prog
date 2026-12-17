"""
5-rindu Tic-Tac-Toe (Gomoku, 15x15) bots ar Swap2 atklatni - 2. versija.

Ka bots doma
------------
1. Figuras linijas. Laukuma ir 72 linijas (rindas, kolonnas, diagonales),
   kuras ietilpst 5 pec kartas. Katru liniju glaba ka virkni; katrai virknei
   (ar kesu) aprekina figuras abiem speletajiem un, kadu figuru dotu akmens
   katra brivaja rutina. Gajiens maina tikai 4 linijas.
2. Piespiedu uzvaras (draudu telpas meklesana):
     VCF - uzvara tikai ar cetriniekiem (pretiniekam katru reizi jabloke);
     VCT - uzvara ar cetriniekiem un atvertiem trijniekiem.
   Bots mekle savas piespiedu uzvaras UN pretinieka piespiedu uzvaras -
   gajienus, pec kuriem pretiniekam tada ir, izmet; ja pretiniekam draud
   uzvara, kandidatiem pievieno visas sis uzvaras virknes rutinas.
3. Alfa-beta (PVS) ar iterativo padzilinasanu, transpoziciju tabulu,
   "killer" gajieniem un iniciativas (kam gajiens) novertejumu.
4. Swap2: atklatne ar nejausu simetriju (nevar iepriekss sagatavot partiju),
   kraasas izvele pec meklesanas.

Noteikumi: nav input(), importejot nekas nepalaizas, `board` netiek mainits,
laiks < 1.0 s.
"""

import gc
import random
import time
from functools import lru_cache

BOT_NAME = "Peteris Punins"

N = 15
NN = N * N
EMPTY, X, O = "_", "X", "O"
OTHER = {X: O, O: X}
KIDX = {X: 0, O: 1}

TIME_BUDGET = 0.70       # sekundes vienam gajienam (limits 1.0 s)
ROOT_BEAM = 18
VCF_DEPTH = 16            # cetrinieku virknes garums (uzbrucejs gajieni)
VCT_DEPTH = 6
LEAF_VCF_DEPTH = 6
BEAM_HI, BEAM_LO = 11, 8
F_VCF, F_VCT, F_DANGER, F_FILT1, F_FILT2 = 0.08, 0.22, 0.32, 0.42, 0.55
FILTER_VCT = True
T_THREE, T_FOUR, T_DEFEND = 3_000, 1_000, 2_000
MAX_PLY = 40
WIN = 10 ** 8
INF = 10 ** 9

NONE, ONE, TWO, OPEN2, THREE, OPEN3, FOUR, OPEN4, FIVE = range(9)
DOWN = (NONE, NONE, ONE, ONE, TWO, OPEN2, THREE, OPEN3, FOUR)
SHAPE = (0, 10, 60, 400, 600, 5_000, 6_000, 100_000, 10_000_000)
MOVE_ATT = (0, 2, 14, 70, 80, 1_000, 1_300, 30_000, 1_000_000)
MOVE_DEF = (0, 1, 9, 50, 55, 800, 900, 20_000, 500_000)


# ---------------------------------------------------------------- geometrija
def _build_lines():
    lines = [tuple(r * N + c for c in range(N)) for r in range(N)]
    lines += [tuple(r * N + c for r in range(N)) for c in range(N)]
    for d in range(-(N - 5), N - 4):
        lines.append(tuple(r * N + r + d for r in range(N) if 0 <= r + d < N))
    for s in range(4, 2 * N - 5):
        lines.append(tuple(r * N + s - r for r in range(N) if 0 <= s - r < N))
    return tuple(lines)


LINES = _build_lines()
CELL_LINES = [[] for _ in range(NN)]
for _lid, _cells in enumerate(LINES):
    for _pos, _i in enumerate(_cells):
        CELL_LINES[_i].append((_lid, _pos))
CELL_LINES = tuple(tuple(x) for x in CELL_LINES)
NEAR = tuple(tuple(rr * N + cc
                   for rr in range(max(0, i // N - 2), min(N, i // N + 3))
                   for cc in range(max(0, i % N - 2), min(N, i % N + 3))
                   if rr * N + cc != i)
             for i in range(NN))
CENTER = tuple(14 - abs(i // N - 7) - abs(i % N - 7) for i in range(NN))
_zr = random.Random(77123)
ZOB = tuple(tuple(_zr.getrandbits(64) for _ in range(NN)) for _ in range(2))
SIDE = (_zr.getrandbits(64), _zr.getrandbits(64))


# ---------------------------------------------------------------- figuras
def _trim(seg):
    a = seg.find("x")
    return "" if a < 0 else seg[max(0, a - 5):seg.rfind("x") + 6]


@lru_cache(maxsize=None)
def _level(seg):
    """Stiprakaa figura segmenta ar tikai 'x' un '_' (gali blokceti)."""
    if len(seg) < 5 or "x" not in seg:
        return NONE
    if "xxxxx" in seg:
        return FIVE
    wins = 0
    for i, ch in enumerate(seg):
        if ch == "_" and "xxxxx" in seg[max(0, i - 4):i] + "x" + seg[i + 1:i + 5]:
            wins += 1
    if wins:
        return OPEN4 if wins >= 2 else FOUR
    best = NONE
    for i, ch in enumerate(seg):
        if ch == "_" and "x" in seg[max(0, i - 4):i + 5]:
            d = DOWN[_level(_trim(seg[:i] + "x" + seg[i + 1:]))]
            if d > best:
                best = d
                if best == OPEN3:
                    break
    return best


def _analyze(t):
    score = 0
    for seg in t.split("o"):
        if len(seg) >= 5 and "x" in seg:
            score += SHAPE[_level(_trim(seg))]
    n = len(t)
    levels = [NONE] * n
    hot = []
    for i, ch in enumerate(t):
        if ch != "_":
            continue
        lo = max(0, i - 5)
        w = t[lo:i + 6]
        ii = i - lo
        j = w.rfind("o", 0, ii)
        k = w.find("o", ii + 1)
        loc = w[j + 1:k if k >= 0 else len(w)]
        ii -= j + 1
        if len(loc) < 5 or "x" not in loc[max(0, ii - 4):ii + 5]:
            continue
        after = _level(loc[:ii] + "x" + loc[ii + 1:])
        if after > _level(loc):
            levels[i] = after
            if after >= OPEN3:
                hot.append((i, after))
    return score, tuple(levels), tuple(hot)


@lru_cache(maxsize=300_000)
def _line_info(s):
    return (_analyze(s.replace("X", "x").replace("O", "o")),
            _analyze(s.replace("X", "o").replace("O", "x")))


# ---------------------------------------------------------------- stavoklis
class _Game:
    def __init__(self, board):
        cells = []
        for r in range(N):
            row = board[r]
            for c in range(N):
                ch = row[c]
                cells.append(ch if ch in (X, O) else EMPTY)
        self.cells = cells
        self.lines = ["".join(cells[i] for i in cl) for cl in LINES]
        self.info = [_line_info(s) for s in self.lines]
        self.hot = {lid for lid, inf in enumerate(self.info) if inf[0][2] or inf[1][2]}
        self.score = [sum(inf[0][0] for inf in self.info),
                      sum(inf[1][0] for inf in self.info)]
        self.near = [0] * NN
        self.hash = 0
        self.stones = 0
        for i, ch in enumerate(cells):
            if ch != EMPTY:
                self.stones += 1
                self.hash ^= ZOB[KIDX[ch]][i]
                for j in NEAR[i]:
                    self.near[j] += 1
        self._tcache = {}

    def _set(self, i, ch):
        self.cells[i] = ch
        info, lines, score, hot = self.info, self.lines, self.score, self.hot
        for lid, pos in CELL_LINES[i]:
            s = lines[lid]
            s = lines[lid] = s[:pos] + ch + s[pos + 1:]
            old = info[lid]
            new = info[lid] = _line_info(s)
            score[0] += new[0][0] - old[0][0]
            score[1] += new[1][0] - old[1][0]
            if new[0][2] or new[1][2]:
                hot.add(lid)
            else:
                hot.discard(lid)

    def place(self, i, p):
        self.hash ^= ZOB[KIDX[p]][i]
        self._set(i, p)
        self.stones += 1
        near = self.near
        for j in NEAR[i]:
            near[j] += 1

    def undo(self, i):
        self.hash ^= ZOB[KIDX[self.cells[i]]][i]
        self._set(i, EMPTY)
        self.stones -= 1
        near = self.near
        for j in NEAR[i]:
            near[j] -= 1

    def threats(self, k):
        """(pieci, atverts/dubults 4, cetrinieki, atverti 3) rutinas speletajam k."""
        key = self.hash ^ SIDE[k]
        r = self._tcache.get(key)
        if r is not None:
            return r
        wins, strong, fours, threes = set(), set(), set(), set()
        info = self.info
        for lid in self.hot:
            hot = info[lid][k][2]
            if not hot:
                continue
            cl = LINES[lid]
            for pos, lv in hot:
                i = cl[pos]
                if lv == FIVE:
                    wins.add(i)
                elif lv == OPEN4:
                    strong.add(i)
                elif lv == FOUR:
                    if i in fours:
                        strong.add(i)          # dubultais cetrinieks
                    fours.add(i)
                else:
                    threes.add(i)
        r = (wins, strong, fours, threes)
        if len(self._tcache) > 400_000:
            self._tcache.clear()
        self._tcache[key] = r
        return r

    def evaluate(self, k):
        return self.score[k] - self.score[1 - k]

    def move_value(self, i, k):
        v = a_hot = d_hot = a_four = 0
        info = self.info
        for lid, pos in CELL_LINES[i]:
            inf = info[lid]
            a = inf[k][1][pos]
            d = inf[1 - k][1][pos]
            v += MOVE_ATT[a] + MOVE_DEF[d]
            if a >= OPEN3:
                a_hot += 1
                if a >= FOUR:
                    a_four += 1
            if d >= OPEN3:
                d_hot += 1
        if a_hot >= 2:
            v += 40_000 if a_four else 25_000     # 4-3 vai 3-3
        if d_hot >= 2:
            v += 15_000
        return v + CENTER[i]

    def order(self, cells, k):
        cs = self.cells
        return sorted((i for i in cells if cs[i] == EMPTY),
                      key=lambda i: (self.move_value(i, k), i), reverse=True)

    def candidates(self, k, limit):
        near, cs = self.near, self.cells
        mv = self.move_value
        scored = [(mv(i, k), i) for i in range(NN) if near[i] and cs[i] == EMPTY]
        scored.sort(reverse=True)
        return [i for _, i in scored[:limit]]


# ---------------------------------------------------------------- meklesana
class _Timeout(Exception):
    pass


_TT = {}
_FAIL = {}
_WINM = {}


def _clear_caches():
    if len(_TT) > 400_000:
        _TT.clear()
    if len(_FAIL) > 400_000:
        _FAIL.clear()
    if len(_WINM) > 200_000:
        _WINM.clear()


class _Searcher:
    def __init__(self, g, deadline):
        self.g = g
        self.deadline = deadline
        self.nodes = 0
        self.out = False
        self.killers = [[None, None] for _ in range(MAX_PLY + 2)]

    def set_deadline(self, d):
        self.deadline = d
        self.out = False

    # --- piespiedu uzvara ---
    def forced(self, p, depth, threes):
        """Pirmais gajiens piespiedu uzvarai speletajam p (kam gajiens) vai None."""
        self.nodes += 1
        if not self.nodes & 7 and time.perf_counter() > self.deadline:
            self.out = True
        if self.out:
            return None
        g = self.g
        k = KIDX[p]
        key = (g.hash ^ SIDE[k], threes)
        w = _WINM.get(key)
        if w is not None and g.cells[w] == EMPTY:
            return w
        if _FAIL.get(key, -1) >= depth:
            return None
        wins_p, strong_p, fours_p, threes_p = g.threats(k)
        if wins_p:
            return min(wins_p)
        wins_o, strong_o, fours_o, _ = g.threats(1 - k)
        if wins_o:
            if len(wins_o) > 1:
                return None
            c = next(iter(wins_o))
            if c in strong_p:
                return c
            if c not in fours_p and not (threes and not strong_o and c in threes_p):
                return None
            moves = [c]
        elif strong_p:
            return min(strong_p)
        elif threes and not strong_o:
            moves = g.order(fours_p | threes_p, k)
        else:
            moves = g.order(fours_p, k)
        if depth <= 0 or not moves:
            return None
        o = OTHER[p]
        for m in moves:
            g.place(m, p)
            five = g.threats(k)[0]
            if len(five) >= 2:
                g.undo(m)
                _WINM[key] = m
                return m
            if five:
                defenses = five
            else:
                strong_a = g.threats(k)[1]
                if not strong_a:
                    g.undo(m)
                    continue
                _, strong_d, fours_d, _ = g.threats(1 - k)
                defenses = strong_a | strong_d | fours_d | {
                    LINES[lid][q] for lid, _ in CELL_LINES[m]
                    for q, lv in g.info[lid][k][2] if lv >= FOUR}
            lost = True
            for d in defenses:
                g.place(d, o)
                r = self.forced(p, depth - 1, threes)
                g.undo(d)
                if r is None:
                    lost = False
                    break
            g.undo(m)
            if self.out:
                return None
            if lost:
                _WINM[key] = m
                return m
        if not self.out:
            _FAIL[key] = depth
        return None

    def threat_cells(self, p, depth, threes):
        """Ja p (kam gajiens) ir piespiedu uzvara: visas tas virknes rutinas."""
        g = self.g
        k = KIDX[p]
        o = OTHER[p]
        cells = set()
        played = []
        for _ in range(depth + 1):
            m = self.forced(p, depth, threes)
            if m is None or self.out:
                break
            cells.add(m)
            g.place(m, p)
            played.append(m)
            five = g.threats(k)[0]
            if len(five) >= 2 or not five and not g.threats(k)[1]:
                cells |= five
                break
            if five:
                defenses = five
            else:
                _, strong_d, fours_d, _ = g.threats(1 - k)
                defenses = g.threats(k)[1] | strong_d | fours_d
            cells |= defenses
            d = min(defenses, key=lambda c: -g.move_value(c, 1 - k))
            g.place(d, o)
            played.append(d)
        for c in reversed(played):
            g.undo(c)
        return cells

    # --- alfa-beta ---
    def search(self, p, depth, alpha, beta, ply):
        self.nodes += 1
        if time.perf_counter() > self.deadline:
            raise _Timeout
        g = self.g
        k = KIDX[p]
        wins_p, strong_p, fours_p, threes_p = g.threats(k)
        if wins_p:
            return WIN - ply
        wins_o, strong_o, fours_o, threes_o = g.threats(1 - k)
        if len(wins_o) >= 2:
            return -(WIN - ply - 1)
        if strong_p and not wins_o:
            return WIN - ply - 2
        if ply >= MAX_PLY:
            return g.evaluate(k)

        key = g.hash ^ SIDE[k]
        ent = _TT.get(key)
        tt_move = None
        if ent is not None:
            e_depth, e_val, e_flag, tt_move = ent
            if e_depth >= depth:
                if e_flag == 0:
                    return e_val
                if e_flag == 1 and e_val >= beta:
                    return e_val
                if e_flag == 2 and e_val <= alpha:
                    return e_val

        child = depth - 1
        if wins_o:
            moves = list(wins_o)
            child = depth
        elif depth <= 0:
            if fours_p:
                self.out = False
                if self.forced(p, LEAF_VCF_DEPTH, False) is not None:
                    return WIN - ply - 50
                if self.out:
                    raise _Timeout
            return self._leaf(k, fours_p, threes_p, strong_o, fours_o, threes_o)
        elif strong_o:
            moves = g.order(strong_o | fours_o | fours_p, k)
        else:
            moves = g.candidates(k, BEAM_HI if depth >= 3 else BEAM_LO)
        if not moves:
            return 0
        kl = self.killers[ply]
        front = [m for m in (tt_move, kl[0], kl[1]) if m is not None and m in moves]
        if front:
            seen = set()
            front = [m for m in front if not (m in seen or seen.add(m))]
            moves = front + [m for m in moves if m not in seen]

        alpha0 = alpha
        best, best_m = -INF, moves[0]
        o = OTHER[p]
        first = True
        for m in moves:
            g.place(m, p)
            if first:
                v = -self.search(o, child, -beta, -alpha, ply + 1)
                first = False
            else:
                v = -self.search(o, child, -alpha - 1, -alpha, ply + 1)
                if alpha < v < beta:
                    v = -self.search(o, child, -beta, -v, ply + 1)
            g.undo(m)
            if v > best:
                best, best_m = v, m
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        if m != kl[0]:
                            kl[1] = kl[0]
                            kl[0] = m
                        break
        flag = 2 if best <= alpha0 else (1 if best >= beta else 0)
        _TT[key] = (depth, best, flag, best_m)
        return best

    def _leaf(self, k, fours_p, threes_p, strong_o, fours_o, threes_o):
        """Novertejums ar iniciativu: kam gajiens, tas var izveidot savus draudus."""
        v = self.g.evaluate(k)
        if strong_o:
            v -= T_DEFEND                      # jaaizsargajas
        else:
            if threes_p:
                v += T_THREE                   # var izveidot atvertu trijnieku
            if fours_p:
                v += T_FOUR
        return v


# ---------------------------------------------------------------- gajiena izvele
def _think(board, player, budget=TIME_BUDGET):
    start = time.perf_counter()
    _clear_caches()
    g = _Game(board)
    if g.stones == 0:
        return 7 * N + 7, 0
    k = KIDX[player]
    o = OTHER[player]
    wins_p, strong_p, fours_p, threes_p = g.threats(k)
    if wins_p:
        return min(wins_p), WIN
    wins_o, strong_o, fours_o, _ = g.threats(1 - k)
    if wins_o:
        if len(wins_o) > 1:
            return min(wins_o), -WIN
        return next(iter(wins_o)), g.evaluate(k)
    s = _Searcher(g, start + budget * F_VCF)
    if strong_p:
        return g.order(strong_p, k)[0], WIN

    # 1) Musu piespiedu uzvara
    m = s.forced(player, VCF_DEPTH, False)
    if m is None and not strong_o:
        s.set_deadline(start + budget * F_VCT)
        m = s.forced(player, VCT_DEPTH, True)
    if m is not None:
        return m, WIN

    # 2) Kandidati
    if strong_o:
        moves = g.order(strong_o | fours_o | fours_p, k)
    else:
        moves = g.candidates(k, ROOT_BEAM)
        s.set_deadline(start + budget * F_DANGER)
        danger = s.threat_cells(o, VCF_DEPTH, False)
        if not danger and not s.out:
            danger = s.threat_cells(o, VCT_DEPTH, True)
        if danger:
            extra = [c for c in g.order(danger | fours_p, k) if c not in moves]
            moves = moves + extra
    if not moves:
        return next((i for i in range(NN) if g.cells[i] == EMPTY), 0), 0

    # 3) Izmetam gajienus, pec kuriem pretiniekam ir piespiedu uzvara
    for threes, frac in ((False, F_FILT1), (True, F_FILT2)):
        if threes and not FILTER_VCT:
            break
        s.set_deadline(start + budget * frac)
        safe = []
        for n, mv in enumerate(moves):
            g.place(mv, player)
            lost = s.forced(o, VCT_DEPTH if threes else VCF_DEPTH, threes) is not None
            g.undo(mv)
            if s.out:
                safe += moves[n:]
                break
            if not lost:
                safe.append(mv)
        moves = safe or moves
    if len(moves) == 1:
        return moves[0], g.evaluate(k)

    # 4) Alfa-beta ar iterativo padzilinasanu
    s.set_deadline(start + budget)
    best_m, best_v, depth = moves[0], g.evaluate(k), 0
    try:
        while depth < 30 and abs(best_v) < WIN - 1000:
            depth += 1
            alpha, it_m = -INF, None
            for mv in moves:
                g.place(mv, player)
                if it_m is None:
                    v = -s.search(o, depth - 1, -INF, INF, 1)
                else:
                    v = -s.search(o, depth - 1, -alpha - 1, -alpha, 1)
                    if v > alpha:
                        v = -s.search(o, depth - 1, -INF, -alpha, 1)
                g.undo(mv)
                if it_m is None or v > alpha:
                    alpha, it_m = v, mv
                    best_m, best_v = mv, v
            moves.remove(it_m)
            moves.insert(0, it_m)
    except _Timeout:
        pass
    return best_m, best_v


# ---------------------------------------------------------------- API
def _think_safe(board, player, budget=TIME_BUDGET):
    """_think bez atkritumu savaceja (GC) pauzem: tas lielo keshu del var
    apstaties uz 20-50 ms un izraisit laika limita parsniegsanu."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        return _think(board, player, budget)
    finally:
        # Keshu objektus parvieto "pastavigaja" paaudze, lai turpmakas GC
        # savaksanas (ari turnira koda, gajiena laika) tos vairs neskene.
        gc.freeze()
        if was_enabled:
            gc.enable()


def get_move(board, player):
    """Atgriez (rinda, kolonna) brivai rutinai."""
    try:
        r, c = divmod(_think_safe(board, player)[0], N)
        if board[r][c] == EMPTY:
            return (r, c)
    except Exception:
        pass
    for r in range(N):
        for c in range(N):
            if board[r][c] == EMPTY:
                return (r, c)
    return (7, 7)


def _o_value(board, budget=TIME_BUDGET):
    try:
        return _think_safe(board, O, budget)[1]
    except Exception:
        return 0


# Atklatnes (relativi centram): 2 X un 1 O. Katru reizi nejauss pagrieziens /
# atspogulojums un neliela nobide, lai pretinieks nevar iepriekss sagatavot partiju.
OPENINGS = (
    ((0, 0, X), (1, 1, O), (-1, 2, X)),
)
# X uzvar lielako dalu partiju: suite datos X uzvareja 55% pat tad, kad
# _o_value bija 0..2600, un 75%, kad tas bija negativs. O nemam tikai tad,
# ja tas ir skaidri labaks.
OPENING_BIAS = 3000


def _transform(dr, dc, t):
    if t & 1:
        dr, dc = dc, dr
    if t & 2:
        dr = -dr
    if t & 4:
        dc = -dc
    return dr, dc


def swap2_propose(board):
    """Swap2 1. solis: divi X un viens O."""
    rng = random.Random()
    op = rng.choice(OPENINGS)
    t = rng.randrange(8)
    cr, cc = 7 + rng.randint(-1, 1), 7 + rng.randint(-1, 1)
    out = []
    for dr, dc, sym in op:
        a, b = _transform(dr, dc, t)
        out.append((cr + a, cc + b, sym))
    return out


def swap2_respond(board):
    """Swap2 2. solis: nemam kraasu, kura pec meklesanas ir izdevigaka."""
    v = _o_value(board)
    return {"action": "TAKE_O" if v > OPENING_BIAS else "TAKE_X"}


def swap2_final_choice(board):
    """Swap2 3. solis (pec PLACE_TWO)."""
    return O if _o_value(board) > OPENING_BIAS else X


if __name__ == "__main__":
    b = [[EMPTY] * N for _ in range(N)]
    for c in range(4):
        b[7][c + 3] = X
    snap = [row[:] for row in b]
    assert get_move(b, X) in ((7, 2), (7, 7))
    assert get_move(b, O) in ((7, 2), (7, 7))
    assert b == snap
    demo = [[EMPTY] * N for _ in range(N)]
    for r, c, sym in swap2_propose(demo):
        demo[r][c] = sym
    t0 = time.perf_counter()
    print(BOT_NAME, "->", get_move(demo, O), "(%.2f s)" % (time.perf_counter() - t0))
