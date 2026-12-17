"""Atklatnu tests: v2 ka 1. speletajs piedava konkretu atklatni, pretinieks izvelas."""
import sys, json, time
from multiprocessing import Pool
import arena, suite
from arena import T

EXTRA = [[(6,6,"X"),(8,8,"X"),(7,7,"O")], [(7,7,"X"),(6,9,"X"),(8,8,"O")], [(7,7,"X"),(7,8,"X"),(8,7,"O")]]
ALL_OPS = suite.make_openings(24) + EXTRA


def play(args):
    me, opp, oi = args
    pa, pb = arena.load(me, "a"), arena.load(opp, "b")
    op = ALL_OPS[oi]
    pa["swap2_propose"] = lambda board: [tuple(m) for m in op]
    colors = {}
    def on_assign(bx, bo):
        colors["X"], colors["O"] = bx["id"], bo["id"]
    t0 = time.perf_counter()
    winner, reason = T.play_match(pa, pb, None, on_assign)
    return {"op": oi, "opp": opp, "winner": winner, "me_color": "X" if colors.get("X") == me else "O",
            "reason": reason, "secs": round(time.perf_counter() - t0, 1)}


if __name__ == "__main__":
    me = sys.argv[1]
    idxs = [int(x) for x in sys.argv[2].split(",")]
    opps = sys.argv[3].split(",")
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    tasks = [(me, o, i) for i in idxs for o in opps]
    res = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(play, tasks):
            res.append(r)
    for i in idxs:
        rs = [r for r in res if r["op"] == i]
        line = " ".join(f"{r['opp']}:{r['me_color']}{'W' if r['winner'] == me else ('D' if r['winner'] == 'DRAW' else 'L')}"
                        for r in sorted(rs, key=lambda r: opps.index(r["opp"])))
        print(f"op {i:2d} {sum(r['winner'] == me for r in rs)}/{len(rs)}  {line}")
    json.dump(res, open(f"op_{me}_{sys.argv[2].replace(',', '_')}.json", "w"), indent=1)
