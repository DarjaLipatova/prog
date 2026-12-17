"""Headless Gomoku arena using tournament.play_match (same rules/timeouts)."""
import importlib.util, sys, time, json
from pathlib import Path
from multiprocessing import Pool

TTT = Path(r"c:\Users\Peteris\Documents\studijas\programmesana\prog\tic-tac-toe")
sys.path.insert(0, str(TTT))
import tournament as T  # noqa: E402

BOTS = {
    "peteris_old": Path(__file__).resolve().parent / "bot_v1.py",
    "kristers": TTT / "kristers_kalnins" / "bot.py",
    "nikita": TTT / "nikita_kotovs" / "bot.py",
    "pauls": TTT / "Pauls" / "bot.py",
    "test1": TTT / "Test1" / "bot.py",
    "test2": TTT / "Test2" / "bot.py",
    "test3": TTT / "Test3" / "bot.py",
    "test4": TTT / "Test4" / "bot.py",
    "ervins": TTT / "ervins_zalva" / "bot.py",
    "sabine": TTT / "Sabine" / "bot.py",
    "gundars": TTT / "Gundars vaivads" / "Gundars.py",
}
SCRATCH = Path(__file__).resolve().parent


def bot_path(name):
    if name in BOTS:
        return BOTS[name]
    return SCRATCH / f"{name}.py"


def load(name, tag):
    spec = importlib.util.spec_from_file_location(f"bot_{name}_{tag}", bot_path(name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return {"id": name, "name": name, "get_move": m.get_move,
            "swap2_propose": m.swap2_propose, "swap2_respond": m.swap2_respond,
            "swap2_final_choice": m.swap2_final_choice}


def match(args):
    a, b, a_first, idx = args
    pa, pb = load(a, "a"), load(b, "b")
    p1, p2 = (pa, pb) if a_first else (pb, pa)
    colors = {}
    boards = []
    t0 = time.perf_counter()
    worst = {a: 0.0, b: 0.0}

    def on_assign(bx, bo):
        colors["X"], colors["O"] = bx["id"], bo["id"]

    def on_timing(bid, el):
        worst[bid] = max(worst[bid], el)

    def on_board(bd, *_):
        boards.append(bd)

    winner, reason = T.play_match(p1, p2, on_board, on_assign, on_timing)
    final = ["".join(r) for r in boards[-1]] if boards else []
    moves = []
    prev = None
    for bd in boards:
        cur = {(r, c): bd[r][c] for r in range(15) for c in range(15) if bd[r][c] != "_"}
        if prev is not None:
            moves += [(r, c, s) for (r, c), s in cur.items() if (r, c) not in prev]
        else:
            moves += [(r, c, s) for (r, c), s in cur.items()]
        prev = cur
    return {"a": a, "b": b, "p1": p1["id"], "winner": winner, "reason": reason,
            "colors": colors, "secs": round(time.perf_counter() - t0, 1),
            "worst": {k: round(v, 3) for k, v in worst.items()}, "final": final, "idx": idx,
            "moves": moves}


if __name__ == "__main__":
    me = sys.argv[1]
    opps = sys.argv[2].split(",")
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    out = sys.argv[5] if len(sys.argv) > 5 else f"res_{me}.json"
    tasks = [(me, o, first, i) for o in opps for i in range(reps) for first in (True, False)]
    results = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(match, tasks):
            results.append(r)
            res = "W" if r["winner"] == me else ("D" if r["winner"] == "DRAW" else "L")
            col = "X" if r["colors"].get("X") == me else "O"
            print(f"{res} vs {r['b']:12s} P{'1' if r['p1']==me else '2'} as {col} "
                  f"{r['secs']:6.1f}s worst={r['worst']} {r['reason']}", flush=True)
    json.dump(results, open(SCRATCH / out, "w"), indent=1)
    tot = {}
    for r in results:
        t = tot.setdefault(r["b"], [0, 0, 0])
        t[0 if r["winner"] == me else (1 if r["winner"] == "DRAW" else 2)] += 1
    print("\nSUMMARY", me, {k: f"{v[0]}W {v[1]}D {v[2]}L" for k, v in tot.items()})
