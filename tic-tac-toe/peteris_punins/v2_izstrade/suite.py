"""Opening-suite arena: fixed openings, both colour assignments, same timeout rules."""
import sys, json, random, time
from multiprocessing import Pool
import arena
from arena import T

def make_openings(n, seed=12345):
    rng = random.Random(seed)
    ops = []
    while len(ops) < n:
        cells = set()
        while len(cells) < 3:
            cells.add((7 + rng.randint(-2, 2), 7 + rng.randint(-2, 2)))
        cells = sorted(cells)
        rng.shuffle(cells)
        op = [(cells[0][0], cells[0][1], "X"), (cells[1][0], cells[1][1], "X"),
              (cells[2][0], cells[2][1], "O")]
        if op not in ops:
            ops.append(op)
    return ops


def play(args):
    a, b, opening, a_is_x, idx = args
    pa, pb = arena.load(a, "a"), arena.load(b, "b")
    bx, bo = (pa, pb) if a_is_x else (pb, pa)
    board = T.create_board()
    for r, c, s in opening:
        board[r][c] = s
    order = [("O", bo), ("X", bx)]
    worst = {a: 0.0, b: 0.0}
    winner, reason = "DRAW", "full"
    for step in range(225 - 3):
        sym, bot = order[step % 2]
        other = order[(step + 1) % 2][1]
        t0 = time.perf_counter()
        try:
            mv = T.run_with_timeout(bot["get_move"], board, sym)
        except Exception as e:
            winner, reason = other["id"], f"{bot['id']} timeout/err {type(e).__name__}"
            break
        worst[bot["id"]] = max(worst[bot["id"]], time.perf_counter() - t0)
        r, c = mv
        if not T.is_valid_coord(r, c) or board[r][c] != "_":
            winner, reason = other["id"], f"{bot['id']} illegal"
            break
        board[r][c] = sym
        if T.check_winner(board, r, c, sym):
            winner, reason = bot["id"], f"five {sym} move {step + 4}"
            break
    return {"a": a, "b": b, "idx": idx, "a_is_x": a_is_x, "winner": winner,
            "reason": reason, "worst": worst}


if __name__ == "__main__":
    me, opps = sys.argv[1], sys.argv[2].split(",")
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    ops = make_openings(n)
    tasks = [(me, o, op, ax, i) for o in opps for i, op in enumerate(ops) for ax in (True, False)]
    res = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(play, tasks):
            res.append(r)
    worst_me = max(r["worst"][me] for r in res)
    for o in opps:
        rs = [r for r in res if r["b"] == o]
        w = sum(r["winner"] == me for r in rs)
        l = sum(r["winner"] == o for r in rs)
        d = len(rs) - w - l
        wx = sum(r["winner"] == me and r["a_is_x"] for r in rs)
        wo = sum(r["winner"] == me and not r["a_is_x"] for r in rs)
        tos = [r["reason"] for r in rs if "timeout" in r["reason"] or "illegal" in r["reason"]]
        print(f"{me} vs {o:12s}: {w}W {d}D {l}L  (as X {wx}/{n}, as O {wo}/{n})  "
              f"score {(w + d / 2) / len(rs):.0%}  {tos if tos else ''}")
    print(f"worst move time {me}: {worst_me:.3f}s")
    json.dump(res, open(f"suite_{me}.json", "w"))
