import json
import random

from statistics import mean

from agent import HERE, FILE, state, greedy

from snake_env import (
    SnakeEnv,
    ACTIONS,
    next_cell,
    map_names
)


# ==========================================
# KONFIGURACIJA
# ==========================================

SEED = 42

N = 1400

MAPS = [
    "karte_1",
    "karte_2",
    "karte_3",
    "karte_4",
    "karte_5",
    "../raivo_nerets/karte"
]

LABELS = [
    "Bāze",
    "Vairākas kartes",
    "Relatīvā pozīcija",
    "Divi soļi",
    "Attāluma balva"
]


# ==========================================
# ATTALUMS LIDZ ABOLAM
# ==========================================

def distance(v):

    r, c = v.snake[0]

    y, x = v.food or (r, c)

    return abs(r - y) + abs(c - x)


# ==========================================
# Q-LEARNING ALGORITMS
# ==========================================

def learn(q, kind, game, name, rng, count=N):

    env = SnakeEnv(
        name,
        SEED + 1000 + game
    )

    # Izpetes varbutiba

    eps = max(
        0.012,
        0.55 * (1 - game / count) ** 4
    )

    # Macisanas atrums

    alpha = 0.22 - 0.18 * game / count

    # Nakotnes atalgojuma koeficients

    gamma = 0.92

    v = env.view()

    s = state(v, kind)

    while True:

        row = q.setdefault(
            s,
            [0.0, 0.0, 0.0]
        )

        # Epsilon-greedy algoritms

        if rng.random() < eps:

            a = rng.choice(ACTIONS)

        else:

            a = greedy(q, s)

        # Izpildam darbibu

        w, reward, done = env.step(a)

        # Papildu atalgojuma eksperiments

        if kind == 4 and not done and reward < 0:

            reward += 0.35 * (
                distance(v) - distance(w)
            )

        target = reward

        if not done:

            t = state(w, kind)

            target += gamma * max(
                q.get(t, (0, 0, 0))
            )

        # Q-learning formula

        row[a] += alpha * (
            target - row[a]
        )

        yield w, env.score, eps, done

        if done:
            return

        v, s = w, t


# ==========================================
# AGENTA PARBAUDE
# ==========================================

def play(q, kind, name, seed, rng=None):

    env = SnakeEnv(name, seed)

    v = env.view()

    for _ in range(5000):

        if rng is not None:

            a = rng.choice(ACTIONS)

        else:

            a = greedy(
                q,
                state(v, kind)
            )

        w, reward, done = env.step(a)

        if done:

            hit = next_cell(v, a)

            if reward > 0:

                cause = "Uzvara"

            elif env.hunger > len(env.free):

                cause = "Riņķošana"

            elif hit in v.snake[:-1]:

                cause = "Ķermenis"

            else:

                cause = "Siena"

            return env.score, cause, w

        v = w

    return env.score, "Limits", v


# ==========================================
# PILNAIS TRENINS
# ==========================================

def main():

    curves = []
    tables = []
    scores = []
    frames = []

    print("=" * 60)
    print("RAIVO PULSE Q")
    print("CUSKAS APMACIBA")
    print("=" * 60)

    for kind, label in enumerate(LABELS):

        print()
        print("=" * 60)
        print(
            f"EKSPERIMENTS {kind + 1}/5"
        )
        print(label)
        print("=" * 60)

        rng = random.Random(SEED)

        q = {}
        points = []
        snaps = []

        for game in range(1, N + 1):

            if kind:

                name = MAPS[
                    (game - 1) % 3
                ]

            else:

                name = MAPS[0]

            for _, score, _, _ in learn(
                q,
                kind,
                game,
                name,
                rng
            ):
                pass

            points.append(score)

            # Saglabajam progresu atskaitei

            if game in (10, 100, 1000):

                snaps.append(
                    play(
                        q,
                        kind,
                        MAPS[1],
                        9042
                    )
                )

            if game % 100 == 0:

                print(
                    f"Spele {game}/{N} | "
                    f"Videji: {mean(points[-100:]):.2f} | "
                    f"Rekords: {max(points)}",
                    flush=True
                )

        # Validacija ar atseviskiem seed

        val = mean(
            play(q, kind, m, s)[0]
            for m in MAPS[:3]
            for s in range(8042, 8054)
        )

        print()
        print(
            "Validacija:",
            round(val, 2)
        )

        print(
            "Q stavoklu skaits:",
            len(q)
        )

        tables.append(q)
        curves.append(points)
        scores.append(val)
        frames.append(snaps)

    # Labaka varianta izvele

    best = max(
        range(len(scores)),
        key=scores.__getitem__
    )

    model = {
        "kind": best,
        "q": tables[best]
    }

    FILE.write_text(
        json.dumps(model),
        encoding="utf-8"
    )

    print()
    print("=" * 60)
    print("LABAKAIS AGENTS:", LABELS[best])
    print("Q tabula saglabata!")
    print("=" * 60)

    # Gala parbaude ar turnira seed

    rng = random.Random(SEED)

    results = []

    for k in (-1, 0, best):

        group = []

        for m in MAPS:

            games = []

            for s in range(42, 62):

                result = play(
                    tables[k],
                    k,
                    m,
                    s,
                    rng if k == -1 else None
                )

                games.append(result)

            group.append(games)

        results.append(group)

    names = [
        "Nejausais",
        "Bazes agents",
        "Labakais agents"
    ]

    for name, group in zip(names, results):

        print()
        print(name)

        for m, runs in zip(MAPS, group):

            avg = mean(
                t[0] for t in runs
            )

            print(
                f"{m}: {avg:.2f}"
            )

    # Atskaite

    print()
    print("Veido atskaiti...")

    from report import build

    build(
        curves,
        scores,
        best,
        frames[best],
        results
    )

    print()
    print("=" * 60)
    print("TRENINS PABEIGTS!")
    print("q_table.json izveidots")
    print("README.md izveidots")
    print("report/report.html izveidots")
    print("=" * 60)


if __name__ == "__main__":
    main()