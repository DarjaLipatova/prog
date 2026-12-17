"""Quantify (1) the no-DAS assumption cost, (2) tournament win-rate vs bet spread."""
import importlib.util, random, statistics
from pathlib import Path
import sim  # reuse the faithful engine replay

m = sim.m

# ---------- (1) what if split() modelled double-after-split? ----------
print("=== cost of the no-DAS assumption (fresh shoe) ===")
p = m._probabilities([])

def model_das(p, up):
    """Rebuild _model but let post-split hands double (engine allows it)."""
    actions, bj = m._model(p, up)
    return actions, bj

# Patch: monkey-build a DAS-aware split EV using the public pieces.
def split_ev_das(p, up, rank):
    actions, _ = m._model(p, up)
    ev = 0.0
    for r, w in enumerate(p, 1):
        if not w: continue
        t, s = m._hand((rank, r))
        if rank == 1:
            ev += w * max(actions(t, s, False).values())
        else:
            # two cards after split -> DOUBLE is legal in this engine
            ev += w * max(actions(t, s, True).values())
    return 2 * ev

flips = []
for cards, up, label in (
    ((2,2),2,"2,2 vs 2"), ((2,2),3,"2,2 vs 3"), ((3,3),2,"3,3 vs 2"), ((3,3),3,"3,3 vs 3"),
    ((4,4),5,"4,4 vs 5"), ((4,4),6,"4,4 vs 6"), ((6,6),2,"6,6 vs 2"),
    ((2,2),4,"2,2 vs 4"), ((7,7),2,"7,7 vs 2"),
):
    actions, _ = m._model(p, up)
    t, s = m._hand(cards)
    vals = actions(t, s, True, cards[0])
    cur_best = max(vals, key=vals.get)
    das = split_ev_das(p, up, cards[0])
    no_split = {k: v for k, v in vals.items() if k != "SPLIT"}
    new_best = "SPLIT" if das > max(no_split.values()) else max(no_split, key=no_split.get)
    mark = "  <-- FLIPS to SPLIT" if new_best != cur_best else ""
    print(f"  {label:10s} split(no-DAS)={vals.get('SPLIT', float('nan')):+.4f} "
          f"split(DAS)={das:+.4f}  now={cur_best:5s} with-DAS={new_best:5s}{mark}")
    if new_best != cur_best:
        flips.append(label)
print(f"  cells that would flip: {len(flips)} -> {flips}")

# ---------- (2) bet spread vs tournament win potential ----------
print("\n=== bet spread: EV vs chance of a winning score (400 x 100 rounds) ===")

def spread_bet(mult, cap=200):
    def f(bankroll, history, decks_remaining):
        if bankroll < 10: return max(0, bankroll)
        edge = m._edge(m._probabilities(history))
        fraction = max(0.0, (edge - 0.001) / 1.3) * mult
        target = max(10, int(bankroll * fraction / 5) * 5)
        return min(cap, bankroll, max(10, bankroll // 4), target)
    return f

rows = []
for label, fn in (
    ("Pauls (2x Kelly)", m.place_bet),
    ("6x Kelly",         spread_bet(6.0)),
    ("12x Kelly",        spread_bet(12.0)),
    ("25x Kelly",        spread_bet(25.0)),
    ("flat 50",          lambda b,h,d: 50),
    ("flat 200",         lambda b,h,d: 200),
):
    finals, tb = sim.simulate(fn, rounds=100, tournaments=400, seed=5)
    pnl = sum(finals) - 1000*len(finals)
    rows.append((label, statistics.mean(finals), statistics.median(finals),
                 statistics.stdev(finals),
                 sum(f > 1500 for f in finals)/len(finals),
                 sum(f > 2000 for f in finals)/len(finals),
                 sum(f < 10 for f in finals)/len(finals),
                 pnl/tb))
print(f"  {'strategy':18s} {'mean':>8s} {'median':>8s} {'stdev':>8s} "
      f"{'P>1500':>7s} {'P>2000':>7s} {'P(bust)':>8s} {'edge':>8s}")
for r in rows:
    print(f"  {r[0]:18s} {r[1]:8.1f} {r[2]:8.1f} {r[3]:8.1f} "
          f"{r[4]:6.1%} {r[5]:6.1%} {r[6]:7.1%} {r[7]:+7.3%}")
