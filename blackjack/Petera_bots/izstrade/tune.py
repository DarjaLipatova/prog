"""Offline evaluation of betting policies on recorded tournaments (vectorised)."""
import pickle, sys, itertools
import numpy as np
from multiprocessing import Pool

ROUNDS = 100
START = 1000.0


def load(path):
    data = pickle.load(open(path, "rb"))
    T = len(data)
    edge = np.full((T, ROUNDS), -0.01)
    net = np.zeros((T, ROUNDS))
    extra = np.zeros((T, ROUNDS))
    for i, d in enumerate(data):
        for j, (e, n, x) in enumerate(d["rec"][:ROUNDS]):
            edge[i, j] = -0.01 if e is None else e
            net[i, j] = n
            extra[i, j] = x
    names = list(data[0]["others"])
    others = np.array([[d["others"][n] for n in names] for d in data])
    return edge, net, extra, others, names


def simulate(edge, net, extra, p):
    base, low, gain, target, endg, needm = p
    T = edge.shape[0]
    bank = np.full(T, START)
    unaffordable = 0
    tgt = START * target
    for r in range(ROUNDS):
        alive = bank >= 10
        e = edge[:, r]
        bet = np.where(e < low, 10.0, base + gain * np.maximum(0.0, e) * START)
        rounds_left = ROUNDS - (r + 1)
        if rounds_left < endg:
            need = (tgt - bank) / max(1, rounds_left + 1) * needm
            bet = np.where(bank >= tgt, 10.0, np.maximum(bet, need))
        bet = np.floor(bet / 5) * 5
        bet = np.clip(bet, 10, np.minimum(200, np.floor(bank)))
        unaffordable += int(np.sum(alive & (extra[:, r] > 0) & (bank - bet < bet * extra[:, r])))
        bank = np.where(alive, bank + bet * net[:, r], bank)
        bank = np.maximum(bank, 0)
    return bank, unaffordable


def score(bank, others):
    best_other = others.max(axis=1)
    win = np.where(bank > best_other, 1.0, np.where(bank == best_other, 0.5, 0.0))
    h2h = {}
    return win.mean(), h2h


def evaluate(args):
    p, = args
    bank, un = simulate(E, N, X, p)
    best_other = O.max(axis=1)
    win = np.mean(np.where(bank > best_other, 1.0, np.where(bank == best_other, 0.5, 0.0)))
    beats = [(bank > O[:, k]).mean() for k in range(O.shape[1])]
    return p, win, bank.mean(), np.median(bank), (bank < 10).mean(), beats, un


def init(path):
    global E, N, X, O
    E, N, X, O, _ = load(path)


if __name__ == "__main__":
    path = sys.argv[1]
    E0, N0, X0, O0, names = load(path)
    print("tournaments:", E0.shape[0], "opponents:", names)
    print("field: P(opponent is the overall max among others):",
          {n: round(float((O0.argmax(axis=1) == k).mean()), 3) for k, n in enumerate(names)})
    print("opponents' best final: mean %.0f median %.0f p75 %.0f p90 %.0f" % (
        O0.max(axis=1).mean(), *np.percentile(O0.max(axis=1), [50, 75, 90])))

    grid = list(itertools.product(
        [10, 25, 50, 75, 100, 150, 200],          # base
        [-1.0, -0.02, -0.012, -0.006, 0.0],        # low edge cutoff
        [0, 10, 25, 60],                           # gain
        [1.2, 1.4, 1.7, 2.0, 2.5],                 # target
        [0, 10, 25, 50],                           # endgame rounds
        [1, 3],                                    # need multiplier
    ))
    # drop duplicates where endgame=0 (target/needm irrelevant)
    seen, uniq = set(), []
    for g in grid:
        key = g if g[4] else g[:3] + (0, 0, 0)
        if key not in seen:
            seen.add(key); uniq.append(g)
    print("configs:", len(uniq))
    with Pool(11, initializer=init, initargs=(path,)) as pool:
        res = pool.map(evaluate, [(g,) for g in uniq], chunksize=8)
    res.sort(key=lambda r: -r[1])
    hdr = "base  low     gain target endg needm |  win   mean  median bust | " + " ".join(f"{n[:6]:>6s}" for n in names) + " unaff"
    print(hdr)
    for p, win, mean, med, bust, beats, un in res[:25]:
        print("%4d %6.3f %5d %5.2f %4d %4d  | %5.1f%% %6.0f %6.0f %4.1f%% | " % (
            p[0], p[1], p[2], p[3], p[4], p[5], win * 100, mean, med, bust * 100)
            + " ".join(f"{b*100:5.1f}%" for b in beats) + f" {un}")
    print("\nreference policies:")
    for p, win, mean, med, bust, beats, un in res:
        if p[4] == 0 and ((p[0] == 10 and p[2] == 0) or (p[0] == 200 and p[2] == 0 and p[1] == -1.0)
                          or (p[0] == 50 and p[2] == 10 and p[1] == -0.012)):
            print("  base=%d low=%.3f gain=%d -> win %.1f%% mean %.0f bust %.1f%%" % (
                p[0], p[1], p[2], win * 100, mean, bust * 100))
    pickle.dump(res, open(path + ".tune.pkl", "wb"))
