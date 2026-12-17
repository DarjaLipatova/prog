"""Faithful replay of tournament.py rules, single bot, to measure real EV."""
import importlib.util, random, statistics
from pathlib import Path

BOT = Path(r"c:\Users\Peteris\Documents\studijas\programmesana\prog\blackjack\Pauls\bot.py")
spec = importlib.util.spec_from_file_location("paulsbot", BOT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

RANKS = ("2","3","4","5","6","7","8","9","T","J","Q","K","A")
SUITS = ("H","D","C","S")

def hand_value(h):
    total = aces = 0
    for c in h:
        r = c[:-1]
        if r == "A": total += 11; aces += 1
        elif r in ("T","J","Q","K"): total += 10
        else: total += int(r)
    while total > 21 and aces:
        total -= 10; aces -= 1
    return total

def is_natural(h, was_split=False):
    return not was_split and len(h) == 2 and hand_value(h) == 21

def make_shoe(d=4):
    s = [r+su for _ in range(d) for su in SUITS for r in RANKS]
    random.shuffle(s)
    return s

# ---- EV-eval of marginal cells ----
print("=== how close are the borderline cells? (fresh shoe EVs) ===")
p = m._probabilities([])
for cards, up, label in (
    ((1,2), 5, "A,2 vs 5"),
    ((1,2), 6, "A,2 vs 6"),
    ((2,2), 2, "2,2 vs 2"),
    ((2,2), 3, "2,2 vs 3"),
    ((3,3), 3, "3,3 vs 3"),
    ((6,6), 2, "6,6 vs 2"),
    ((4,4), 5, "4,4 vs 5"),
    ((8,8), 10, "8,8 vs T"),
    ((1,1), 10, "A,A vs T"),
    ((1,1), 1, "A,A vs A"),
):
    actions, _ = m._model(p, up)
    t, s = m._hand(cards)
    pair = cards[0] if cards[0] == cards[1] else None
    vals = actions(t, s, True, pair)
    best = max(vals, key=vals.get)
    ranked = sorted(vals.items(), key=lambda kv: -kv[1])
    gap = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else 0
    print(f"  {label:12s} -> {best:6s} gap={gap:+.4f}  " +
          " ".join(f"{k}={v:+.4f}" for k, v in ranked))

# ---- full simulation ----
def simulate(bet_fn, rounds=100, tournaments=400, decks=4, cut=0.75, seed=1):
    random.seed(seed)
    finals, total_bet, total_pnl = [], 0.0, 0.0
    for _ in range(tournaments):
        bank = 1000.0
        shoe, hist = make_shoe(decks), []
        for _ in range(rounds):
            if bank < 10: break
            shoe_size = decks*52
            if len(shoe) < max(4, int(shoe_size*(1-cut))):
                shoe, hist = make_shoe(decks), []
            bet = bet_fn(int(bank), hist, len(shoe)/52)
            bet = max(10, min(min(200, int(bank)), bet))
            bank -= bet; total_bet += bet
            start = bank
            hands = [{"cards":[], "bet":bet, "done":False, "was_split":False, "split_used":False}]
            dealer = []
            for _ in range(2):
                c = shoe.pop(); hist.append(c); hands[0]["cards"].append(c)
                d = shoe.pop()
                if not dealer: hist.append(d)
                dealer.append(d)
            hi = 0
            while hi < len(hands):
                h = hands[hi]
                if is_natural(h["cards"]):
                    h["done"] = True; hi += 1; continue
                guard = 0
                while not h["done"] and guard < 40:
                    guard += 1
                    cd = len(h["cards"]) == 2 and bank >= h["bet"]
                    pair = (len(h["cards"]) == 2 and
                            hand_value([h["cards"][0]]) == hand_value([h["cards"][1]]))
                    cs = pair and not h["split_used"] and bank >= h["bet"]
                    a = m.decide_action(list(h["cards"]), dealer[0], list(hist), cd, cs)
                    if a == "DOUBLE" and not cd: a = "STAND"
                    if a == "SPLIT" and not cs: a = "STAND"
                    if a == "HIT":
                        c = shoe.pop(); hist.append(c); h["cards"].append(c)
                        if hand_value(h["cards"]) >= 21: h["done"] = True
                    elif a == "DOUBLE":
                        bank -= h["bet"]; total_bet += h["bet"]; h["bet"] *= 2
                        c = shoe.pop(); hist.append(c); h["cards"].append(c)
                        h["done"] = True
                    elif a == "SPLIT":
                        f, sc = h["cards"]
                        bank -= h["bet"]; total_bet += h["bet"]
                        c = shoe.pop(); hist.append(c)
                        h["cards"] = [f, c]; h["split_used"] = True; h["was_split"] = True
                        c2 = shoe.pop(); hist.append(c2)
                        nh = {"cards":[sc,c2], "bet":h["bet"], "done":False,
                              "was_split":True, "split_used":True}
                        hands.insert(hi+1, nh)
                        h["done"] = hand_value(h["cards"]) >= 21 or f[:-1] == "A"
                        if h["done"]: nh["done"] = True
                    else:
                        h["done"] = True
                hi += 1
            hist.append(dealer[1])
            while hand_value(dealer) < 17:
                c = shoe.pop(); hist.append(c); dealer.append(c)
            dt = hand_value(dealer); dnat = is_natural(dealer); dbust = dt > 21
            for h in hands:
                t = hand_value(h["cards"]); nat = is_natural(h["cards"], h["was_split"])
                if t > 21: pay = 0
                elif nat and dnat: pay = h["bet"]
                elif nat: pay = h["bet"]*2.5
                elif dnat: pay = 0
                elif dbust or t > dt: pay = h["bet"]*2
                elif t == dt: pay = h["bet"]
                else: pay = 0
                bank += pay
        finals.append(bank)
    return finals, total_bet

print("\n=== 400 tournaments x 100 rounds, bankroll 1000 ===")
for label, fn in (
    ("Pauls place_bet", m.place_bet),
    ("flat 10", lambda b,h,d: 10),
    ("flat 50", lambda b,h,d: 50),
):
    finals, tb = simulate(fn)
    pnl = sum(finals) - 1000*len(finals)
    print(f"  {label:18s} mean final={statistics.mean(finals):8.1f}  "
          f"median={statistics.median(finals):7.1f}  "
          f"stdev={statistics.stdev(finals):7.1f}  "
          f"P(>1000)={sum(f>1000 for f in finals)/len(finals):.0%}  "
          f"P(>1500)={sum(f>1500 for f in finals)/len(finals):5.1%}  "
          f"edge={pnl/tb:+.3%}")
