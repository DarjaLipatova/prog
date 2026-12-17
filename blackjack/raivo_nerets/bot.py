from functools import lru_cache

BOT_NAME = "Raivo_AI"


# ==========================================
# 1. KARSU VERTIBAS
# ==========================================

def _rank(card):
    r = card[:-1]

    if r == "A":
        return 1

    if r in ("T", "J", "Q", "K"):
        return 10

    return int(r)


# ==========================================
# 2. ATLIKUSO KARSU SKAITISANA
# ==========================================

def _shoe(history):
    counts = [0] + [16] * 9 + [64]

    for card in history:
        v = _rank(card)

        if counts[v] > 0:
            counts[v] -= 1

    return counts


# ==========================================
# 3. LIKMJU STRATEGIJA
# ==========================================

def place_bet(
    bankroll: int,
    history: list[str],
    decks_remaining: float
) -> int:

    weights = (
        0,
        -0.59,
        0.38,
        0.44,
        0.55,
        0.69,
        0.46,
        0.28,
        0,
        -0.18,
        -0.51
    )

    counts = _shoe(history)
    decks = max(sum(counts) / 52, 0.25)

    change = sum(
        (
            decks * (16 if v == 10 else 4)
            - counts[v]
        ) * weights[v]
        for v in range(1, 11)
    ) / decks

    target = max(10, min(200, 30 + 70 * change))

    limit = max(
        10,
        min(200, int(bankroll) // 5)
    )

    return max(10, min(limit, int(target) // 2 * 2))


# ==========================================
# 4. ROKAS PUNKTU APREKINS
# ==========================================

def _add(total, soft, v):

    total += v

    if v == 1 and total <= 11:
        return total + 10, True

    if total > 21 and soft:
        return total - 10, False

    return total, soft


# ==========================================
# 5. DILERA VARBUTIBU MODELIS
# ==========================================

def _model(counts, up):

    dist = [0.0] * 7
    ranks = range(1, 11)
    n = sum(counts)

    def dealer(t, soft, left, prob):

        if t >= 17 or not left:

            index = t - 17 if 17 <= t <= 21 else 5
            dist[index] += prob

            return

        unit = prob / left

        for v in ranks:

            k = counts[v]

            if k:

                counts[v] -= 1

                a, b = _add(t, soft, v)

                dealer(
                    a,
                    b,
                    left - 1,
                    unit * k
                )

                counts[v] += 1

    start = _add(0, False, up)

    for v in ranks:

        if counts[v]:

            p = counts[v] / n
            t, soft = _add(*start, v)

            if t == 21:

                dist[6] += p

            else:

                counts[v] -= 1

                dealer(
                    t,
                    soft,
                    n - 1,
                    p
                )

                counts[v] += 1

    # STAND sagaidama pelna

    def stand(t):

        if t > 21:
            return -1.0

        i = max(0, t - 17)

        win = dist[5] + sum(dist[:i])
        push = dist[i] if t >= 17 else 0

        return 2 * win + push - 1

    probs = [
        (v, counts[v] / n)
        for v in ranks
        if counts[v]
    ]

    # Nakamo gajienu optimizacija

    @lru_cache(None)
    def best(t, soft, double=False):

        if t >= 21:
            return stand(t)

        hit = 0.0
        once = 0.0

        for v, p in probs:

            a, b = _add(t, soft, v)

            hit += p * best(a, b)

            if double:
                once += p * stand(a)

        return max(
            stand(t),
            hit,
            2 * once if double else -2.0
        )

    return stand, best


# ==========================================
# 6. GALVENA LEMUMU PIENEMSANA
# ==========================================

def decide_action(
    hand: list[str],
    dealer_upcard: str,
    history: list[str],
    can_double: bool,
    can_split: bool
) -> str:

    values = [_rank(c) for c in hand]

    total = 0
    soft = False

    for v in values:
        total, soft = _add(total, soft, v)

    if total >= 21:
        return "STAND"

    counts = _shoe(history)
    n = sum(counts)

    if n < 2:
        return "STAND"

    up = _rank(dealer_upcard)

    pair = (
        len(values) == 2
        and can_split
        and values[0] == values[1]
    )

    double = (
        len(values) == 2
        and can_double
    )

    stand, _ = _model(counts, up)

    scores = {
        "STAND": stand(total),
        "HIT": 0.0
    }

    if double:
        scores["DOUBLE"] = 0.0

    if pair:
        scores["SPLIT"] = 0.0
        first = _add(0, False, values[0])

    for v in range(1, 11):

        if not counts[v]:
            continue

        p = counts[v] / n

        a, b = _add(total, soft, v)

        if a > 21 and not pair:

            scores["HIT"] -= p

            if double:
                scores["DOUBLE"] -= 2 * p

            continue

        counts[v] -= 1

        stop, best = _model(counts, up)

        counts[v] += 1

        # HIT

        scores["HIT"] += p * best(a, b)

        # DOUBLE

        if double:
            scores["DOUBLE"] += 2 * p * stop(a)

        # SPLIT

        if pair:

            x, y = _add(*first, v)

            if values[0] == 1:
                ev = stop(x)
            else:
                ev = best(x, y, True)

            scores["SPLIT"] += 2 * p * ev

    return max(scores, key=scores.get)


# ==========================================
# 7. TESTESANA
# ==========================================

if __name__ == "__main__":

    import time

    print("=" * 42)
    print("RAIVO AI - BLACKJACK BOTS")
    print("=" * 42)

    bankroll = 1000

    bet = place_bet(bankroll, [], 4.0)

    print("Bota nosaukums:", BOT_NAME)
    print("Sakuma zetoni:", bankroll)
    print("Pirma likme:", bet)

    print("-" * 42)

    tests = [
        (["8H", "8S"], "6D", True, True),
        (["5H", "6S"], "6D", True, False),
        (["TH", "2S"], "2D", True, False),
        (["TH", "9S"], "6D", True, False),
        (["AH", "AS"], "9D", True, True),
        (["AH", "KH"], "TD", True, False),
        (["TH", "6S"], "6D", False, False),
        (["AH", "7S"], "9D", True, False)
    ]

    for hand, dealer, double, split in tests:

        history = hand + [dealer]

        start = time.perf_counter()

        action = decide_action(
            hand,
            dealer,
            history,
            double,
            split
        )

        elapsed = time.perf_counter() - start

        print(
            f"{hand} pret {dealer} -> "
            f"{action} ({elapsed:.4f} s)"
        )

    print("-" * 42)
    print("TESTESANA PABEIGTA!")
    print("=" * 42)