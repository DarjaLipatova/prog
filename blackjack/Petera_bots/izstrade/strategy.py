import importlib.util
from pathlib import Path

BOT = Path(r"c:\Users\Peteris\Documents\studijas\programmesana\prog\blackjack\Pauls\bot.py")
spec = importlib.util.spec_from_file_location("paulsbot", BOT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

UPS = ["2D","3D","4D","5D","6D","7D","8D","9D","TD","AD"]
HEAD = "        " + "".join(f"{u[0]:>5s}" for u in UPS)
SHORT = {"HIT":"H","STAND":"S","DOUBLE":"D","SPLIT":"P"}

def row(cards, label, can_split=False):
    out = []
    for u in UPS:
        a = m.decide_action(list(cards), u, [], True, can_split)
        out.append(SHORT[a])
    print(f"{label:>8s}" + "".join(f"{c:>5s}" for c in out))
    return out

print("=== HARD TOTALS (fresh shoe) ===")
print(HEAD)
hard = {
    5:("2D","3C"), 6:("2D","4C"), 7:("3D","4C"), 8:("3D","5C"), 9:("4D","5C"),
    10:("4D","6C"), 11:("5D","6C"), 12:("T D".replace(" ",""),"2C"), 13:("TD","3C"),
    14:("TD","4C"), 15:("TD","5C"), 16:("TD","6C"), 17:("TD","7C"), 18:("TD","8C"),
}
hardres = {}
for t, cards in hard.items():
    hardres[t] = row(cards, str(t))

print("\n=== SOFT TOTALS (fresh shoe) ===")
print(HEAD)
softres = {}
for t, cards in {
    13:("AD","2C"), 14:("AD","3C"), 15:("AD","4C"), 16:("AD","5C"),
    17:("AD","6C"), 18:("AD","7C"), 19:("AD","8C"), 20:("AD","9C"),
}.items():
    softres[t] = row(cards, f"A{t-11}")

print("\n=== PAIRS (can_split=True, fresh shoe) ===")
print(HEAD)
pairres = {}
for lbl, cards in {
    "A,A":("AD","AC"), "2,2":("2D","2C"), "3,3":("3D","3C"), "4,4":("4D","4C"),
    "5,5":("5D","5C"), "6,6":("6D","6C"), "7,7":("7D","7C"), "8,8":("8D","8C"),
    "9,9":("9D","9C"), "T,T":("TD","TC"),
}.items():
    pairres[lbl] = row(cards, lbl, can_split=True)

# ---------- checks ----------
print("\n=== SANITY CHECKS ===")
problems = []

def chk(cond, msg):
    print(("  OK   " if cond else "  FAIL ") + msg)
    if not cond:
        problems.append(msg)

i = {u[0]: n for n, u in enumerate(UPS)}

# Universally agreed cells (same in peek and no-peek games)
chk(hardres[16][i["T"]] == "H", "16 vs T -> HIT")
chk(hardres[12][i["2"]] == "H", "12 vs 2 -> HIT")
chk(hardres[12][i["3"]] == "H", "12 vs 3 -> HIT")
chk(all(hardres[12][i[c]] == "S" for c in "456"), "12 vs 4/5/6 -> STAND")
chk(all(hardres[13][i[c]] == "S" for c in "23456"), "13 vs 2-6 -> STAND")
chk(all(hardres[17][i[c]] == "S" for c in "23456789TA"), "17 -> always STAND")
chk(all(hardres[18][i[c]] == "S" for c in "23456789TA"), "18 -> always STAND")
chk(all(hardres[11][i[c]] == "D" for c in "23456789"), "11 vs 2-9 -> DOUBLE")
chk(all(hardres[10][i[c]] == "D" for c in "23456789"), "10 vs 2-9 -> DOUBLE")
chk(all(hardres[9][i[c]] == "D" for c in "3456"), "9 vs 3-6 -> DOUBLE")
chk(hardres[8][i["5"]] == "H", "8 vs 5 -> HIT")
chk(all(hardres[5][i[c]] == "H" for c in "23456789TA"), "5 -> always HIT")

chk(all(softres[19][i[c]] == "S" for c in "23456789TA"), "soft 19 (A,8) -> STAND")
chk(all(softres[20][i[c]] == "S" for c in "23456789TA"), "soft 20 (A,9) -> STAND")
chk(all(softres[18][i[c]] == "H" for c in "9TA"), "soft 18 (A,7) vs 9/T/A -> HIT")
chk(softres[18][i["2"]] == "S", "soft 18 vs 2 -> STAND")
chk(softres[18][i["7"]] == "S", "soft 18 vs 7 -> STAND")
chk(softres[18][i["8"]] == "S", "soft 18 vs 8 -> STAND")
chk(all(softres[13][i[c]] == "D" for c in "56"), "soft 13 (A,2) vs 5/6 -> DOUBLE")
chk(all(softres[17][i[c]] == "D" for c in "3456"), "soft 17 (A,6) vs 3-6 -> DOUBLE")

chk(all(pairres["A,A"][i[c]] == "P" for c in "23456789"), "A,A vs 2-9 -> SPLIT")
chk(all(pairres["8,8"][i[c]] == "P" for c in "23456789"), "8,8 vs 2-9 -> SPLIT")
chk(all(pairres["T,T"][i[c]] == "S" for c in "23456789TA"), "T,T -> never split")
chk(all(pairres["5,5"][i[c]] != "P" for c in "23456789TA"), "5,5 -> never split")
chk(all(pairres["9,9"][i[c]] == "P" for c in "23456"), "9,9 vs 2-6 -> SPLIT")
chk(pairres["9,9"][i["7"]] == "S", "9,9 vs 7 -> STAND")
chk(all(pairres["6,6"][i[c]] == "P" for c in "3456"), "6,6 vs 3-6 -> SPLIT")
chk(all(pairres["7,7"][i[c]] == "P" for c in "23456"), "7,7 vs 2-6 -> SPLIT")

print(f"\n{len(problems)} failed check(s)")
for p in problems:
    print("   -", p)

# ---- does it ever DOUBLE/SPLIT vs T or A? (no-peek: should mostly avoid) ----
print("\n=== behaviour vs T and A (no-peek game) ===")
for lbl, res in (("hard", hardres), ("soft", softres)):
    for t, r in res.items():
        if r[i["T"]] in "DP" or r[i["A"]] in "DP":
            print(f"  {lbl} {t}: vs T={r[i['T']]} vs A={r[i['A']]}")
for lbl, r in pairres.items():
    if r[i["T"]] in "DP" or r[i["A"]] in "DP":
        print(f"  pair {lbl}: vs T={r[i['T']]} vs A={r[i['A']]}")

# ---- K,Q splittable by engine but not by bot ----
print("\n=== rank-vs-value pair detection ===")
print("  K,Q vs 6, can_split=True ->", m.decide_action(["KD","QC"], "6D", [], True, True))
print("  T,T vs 6, can_split=True ->", m.decide_action(["TD","TC"], "6D", [], True, True))

# ---- legality of place_bet across bankrolls ----
print("\n=== place_bet legality ===")
bad = []
for bank in (10, 11, 13, 20, 39, 40, 100, 500, 1000, 5000, 100000):
    for hist in ([], [r+"H" for r in "23456" for _ in range(16)]):
        b = m.place_bet(bank, hist, 2.0)
        lo, hi = 10, min(200, bank)
        if not (isinstance(b, int) and lo <= b <= hi):
            bad.append((bank, len(hist), b, lo, hi))
print("  illegal returns:", bad if bad else "none")
