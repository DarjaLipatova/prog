import importlib.util, random, time, sys
from pathlib import Path

BOT = Path(r"c:\Users\Peteris\Documents\studijas\programmesana\prog\blackjack\Pauls\bot.py")
spec = importlib.util.spec_from_file_location("paulsbot", BOT)
m = importlib.util.module_from_spec(spec)
t0 = time.perf_counter()
spec.loader.exec_module(m)
print(f"import time: {(time.perf_counter()-t0)*1000:.1f} ms")

RANKS = ("2","3","4","5","6","7","8","9","T","J","Q","K","A")
SUITS = ("H","D","C","S")

def shoe(decks=4):
    s = [r+su for _ in range(decks) for su in SUITS for r in RANKS]
    random.shuffle(s)
    return s

random.seed(7)

# ---- place_bet timing at various shoe depths ----
print("\n--- place_bet timing (4 decks, 208 cards) ---")
s = shoe()
hist = []
worst = 0.0
rows = []
for seen in (0, 26, 52, 104, 156):
    hist = s[:seen]
    t0 = time.perf_counter()
    bet = m.place_bet(1000, list(hist), (208-seen)/52)
    dt = time.perf_counter()-t0
    worst = max(worst, dt)
    rows.append((seen, dt*1000, bet))
    print(f"  seen={seen:3d}  {dt*1000:7.1f} ms   bet={bet}")
print(f"  WORST place_bet: {worst*1000:.1f} ms  (limit 500 ms)  -> {'OK' if worst<0.5 else 'TIMEOUT!!'}")

# ---- decide_action timing ----
print("\n--- decide_action timing ---")
worst_a = 0.0
for seen in (0, 52, 156):
    hist = s[:seen]
    t0 = time.perf_counter()
    a = m.decide_action(["8S","5D"], "TC", list(hist), True, False)
    dt = time.perf_counter()-t0
    worst_a = max(worst_a, dt)
    print(f"  seen={seen:3d}  {dt*1000:7.1f} ms   action={a}")
print(f"  WORST decide_action: {worst_a*1000:.1f} ms -> {'OK' if worst_a<0.5 else 'TIMEOUT!!'}")

# ---- bet spread: what does the bot actually bet over a real shoe? ----
print("\n--- bet distribution over a shoe (bankroll 1000) ---")
random.seed(11)
s = shoe()
bets = []
for seen in range(0, 157, 4):
    bets.append(m.place_bet(1000, s[:seen], (208-seen)/52))
from collections import Counter
print("  ", sorted(Counter(bets).items()))
print(f"   min={min(bets)} max={max(bets)} mean={sum(bets)/len(bets):.1f}")

# ---- edge values ----
print("\n--- raw _edge values ---")
for label, hist in (
    ("fresh shoe", []),
    ("16 fives gone (good)", ["5H"]*16),
    ("16 aces+16 tens gone (bad)", ["AH"]*16 + ["TH"]*16),
    ("all low cards gone (very good)", [r+"H" for r in "23456" for _ in range(16)]),
):
    p = m._probabilities(hist)
    t0 = time.perf_counter()
    e = m._edge(p)
    print(f"  {label:32s} edge={e:+.5f}  ({(time.perf_counter()-t0)*1000:.0f} ms)")
