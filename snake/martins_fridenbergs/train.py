# Čūskas Q-learning treniņš.
#
# Palaišana: python train.py   (~1 minūte)
# Uztrenē 4 eksperimentus, saglabā labāko tabulu q_table.json
# un uztaisa atskaiti report/report.html ar 5 attēliem.
#
# Q-learning īsumā:
#   Čūska glabā tabulu: katram stāvoklim 3 skaitļi (Q vērtības) - cik laba ir
#   katra darbība (taisni, pa labi, pa kreisi). Sākumā visi ir 0.
#   Pēc katra soļa vērtību nedaudz pabīda uz to, kas notika:
#     Q = Q + alpha * (atalgojums + gamma * labākais_Q_nākamajā_stāvoklī - Q)
#   Atalgojums: ābols +10, nāve -10, parasts solis -0.01.

import copy
import json
import os
import random

import matplotlib.pyplot as plt

from agent import HERE, Q_FILE, best_action, state_of   # agent.py arī pieliek snake/ mapi ceļam
import snake_env
from snake_env import SnakeEnv, next_cell

MAPS = ["karte_1", "karte_2", "karte_3", "karte"]   # "karte" = mana karte (karte.txt šajā mapē)
REPORT = os.path.join(HERE, "report")
os.makedirs(REPORT, exist_ok=True)

ALPHA = 0.1    # mācīšanās ātrums: cik stipri pabīdām Q vērtību
GAMMA = 0.9    # cik svarīga ir nākotne (0 = tikai tagadne, 1 = nākotne tikpat svarīga)


# ---------------------------------------------------------------
# 1. Vide (spēles laukums)
# snake_env.py lasa kartes no mapes snake/maps. Manu karti lasām no šīs mapes:
# uz brīdi nomainām mapi, izveidojam vidi un atliekam mapi atpakaļ.
# ---------------------------------------------------------------
def make_env(map_name, seed):
    if map_name == "karte":
        old_dir = snake_env.MAPS_DIR
        snake_env.MAPS_DIR = HERE
        env = SnakeEnv(map_name, seed)
        snake_env.MAPS_DIR = old_dir
        return env
    return SnakeEnv(map_name, seed)


# ---------------------------------------------------------------
# 2. Viena spēle
# epsilon = varbūtība izvēlēties nejaušu darbību (lai čūska izmēģina jauno).
# learn=False - spēlējam, bet tabulu nemainām (vērtēšanai).
# Atgriež: (āboli, nāves iemesls, nāves vieta, galvas ceļš).
# ---------------------------------------------------------------
def play(env, q, epsilon, extra, learn=True):
    view = env.reset()
    state = state_of(view, extra)
    path = [view.snake[0]]

    while True:
        # --- izvēlamies darbību ---
        if random.random() < epsilon:
            action = random.choice([0, 1, 2])     # izpēte: nejauši
        else:
            action = best_action(q, state)        # labākais pēc tabulas

        # --- izpildām darbību ---
        old_view = view
        view, reward, done = env.step(action)
        new_state = state_of(view, extra)
        path.append(view.snake[0])

        # --- mācāmies (Q formula) ---
        if learn:
            if state not in q:
                q[state] = [0.0, 0.0, 0.0]
            if new_state not in q:
                q[new_state] = [0.0, 0.0, 0.0]
            if done:
                future = 0                         # pēc nāves nākotnes nav
            else:
                future = GAMMA * max(q[new_state])
            q[state][action] = q[state][action] + ALPHA * (reward + future - q[state][action])
        state = new_state

        # --- spēle beigusies? noskaidrojam, kāpēc ---
        if done:
            cell = next_cell(old_view, action)    # kur galva gribēja iet
            r = cell[0]
            c = cell[1]
            if env.food is None:
                cause = "uzvara"                  # viss laukums pilns
            elif env.hunger > len(env.free):
                cause = "riņķošana"               # pārāk ilgi bez ābola
            elif cell in env.walls or not (0 <= r < env.height and 0 <= c < env.width):
                cause = "siena"
            else:
                cause = "ķermenis"
            return env.score, cause, old_view.snake[0], path


# ---------------------------------------------------------------
# 3. Treniņš: daudz spēļu pēc kārtas
# decay=True:  epsilon sākumā 1 (viss nejauši), pamazām samazinās līdz 0.01.
# decay=False: epsilon visu laiku 0.1.
# ---------------------------------------------------------------
def train(maps, games, extra, decay):
    random.seed(42)
    q = {}
    scores = []
    snapshots = {}          # tabulas kopijas pēc 10, 100 un 1000 spēlēm (attēlam "pirms un pēc")

    # Treniņam lietojam sēklas 1000, 1001, ... (turnīra sēklas 42-61 netiek aiztiktas).
    envs = []
    for i in range(len(maps)):
        envs.append(make_env(maps[i], 1000 + i))

    for game in range(games):
        if decay:
            epsilon = max(0.01, 1 - game / (0.7 * games))
        else:
            epsilon = 0.1
        env = envs[game % len(envs)]               # kartes pa kārtai
        result = play(env, q, epsilon, extra)
        scores.append(result[0])
        if game + 1 in [10, 100, 1000]:
            snapshots[game + 1] = copy.deepcopy(q)
    return q, scores, snapshots


# ---------------------------------------------------------------
# 4. Vērtēšana: spēlējam bez mācīšanās ar turnīra sēklām 42-61
# Atgriež: (vidējie āboli, nāves iemeslu saraksts, nāves vietu saraksts).
# ---------------------------------------------------------------
def evaluate(q, map_name, extra, epsilon=0.0, seeds=range(42, 62)):
    scores = []
    causes = []
    places = []
    for seed in seeds:
        env = make_env(map_name, seed)
        score, cause, place, path = play(env, q, epsilon, extra, learn=False)
        scores.append(score)
        causes.append(cause)
        places.append(place)
    average = sum(scores) / len(scores)
    return average, causes, places


def walls_picture(env):
    # Karte kā skaitļu režģis attēlam: 1 = siena, 0 = brīvs.
    picture = []
    for r in range(env.height):
        row = []
        for c in range(env.width):
            if (r, c) in env.walls:
                row.append(1)
            else:
                row.append(0)
        picture.append(row)
    return picture


def moving_average(scores):
    # Katram punktam: vidējais no pēdējām 100 spēlēm (lai līkne nebūtu raustīta).
    result = []
    for i in range(len(scores)):
        start = max(0, i - 99)
        last = scores[start:i + 1]
        result.append(sum(last) / len(last))
    return result


# ---------------------------------------------------------------
# 5. Eksperimenti
# (nosaukums, kartes, spēļu skaits, papildpazīmes, epsilon samazināšana)
# ---------------------------------------------------------------
EXPERIMENTS = [
    ("A. Bāzes", ["karte_1"], 3000, False, False),
    ("B. + epsilon samazināšana", ["karte_1"], 3000, False, True),
    ("C. + 3 papildpazīmes", ["karte_1"], 3000, True, True),
    ("D. + treniņš 5 kartēs", ["karte_1", "karte_2", "karte_3", "karte_4", "karte_5"], 20000, True, True),
]

results = {}     # {aģents: {karte: vidējie āboli}}

# Nejaušais aģents (epsilon=1 - visas darbības nejaušas) - salīdzinājumam.
random.seed(42)
results["Nejaušais"] = {}
for m in MAPS:
    results["Nejaušais"][m] = evaluate({}, m, False, epsilon=1.0)[0]

plt.figure(figsize=(10, 5))
for experiment in EXPERIMENTS:
    name, maps, games, extra, decay = experiment
    q, scores, snapshots = train(maps, games, extra, decay)
    results[name] = {}
    for m in MAPS:
        results[name][m] = evaluate(q, m, extra)[0]
    print(name, results[name])
    plt.plot(moving_average(scores), label=name)
plt.xlabel("Spēle")
plt.ylabel("Āboli (vidēji pēdējās 100 spēlēs)")
plt.title("1. att. Mācīšanās līknes")
plt.legend()
plt.savefig(os.path.join(REPORT, "1_curves.png"))
plt.close()

# Pēc cikla q un snapshots ir no pēdējā eksperimenta (D) - tas ir labākais, saglabājam.
file = open(Q_FILE, "w", encoding="utf-8")
json.dump(q, file)
file.close()
print("Saglabāts q_table.json,", len(q), "stāvokļi")


# ---------------------------------------------------------------
# 6. 2. attēls: pirms un pēc (viena spēle kartē karte_2)
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
games_list = [10, 100, 1000]
for i in range(3):
    n = games_list[i]
    ax = axes[i]
    random.seed(42)
    env = make_env("karte_2", 42)
    score, cause, place, path = play(env, snapshots[n], 0.0, True, learn=False)

    xs = []
    ys = []
    for cell in path:
        ys.append(cell[0])
        xs.append(cell[1])
    ax.imshow(walls_picture(env), cmap="Greys")       # sienas
    ax.plot(xs, ys, color="green")                    # čūskas galvas ceļš
    ax.plot(place[1], place[0], "rx", markersize=12)  # nāves vieta (sarkans X)
    ax.set_title("Pēc " + str(n) + " spēlēm: " + str(score) + " āboli")
    ax.axis("off")
fig.suptitle("2. att. Pirms un pēc")
plt.savefig(os.path.join(REPORT, "2_before_after.png"))
plt.close()


# ---------------------------------------------------------------
# 7. 3. attēls: salīdzinājums visās kartēs
# ---------------------------------------------------------------
plt.figure(figsize=(10, 5))
agents = ["Nejaušais", "A. Bāzes", "D. + treniņš 5 kartēs"]
for i in range(len(agents)):
    agent = agents[i]
    xs = []
    heights = []
    for m in range(len(MAPS)):
        xs.append(m + i * 0.27)            # katram aģentam stabiņš nedaudz pa labi
        heights.append(results[agent][MAPS[m]])
    plt.bar(xs, heights, width=0.27, label=agent)
plt.xticks([0.27, 1.27, 2.27, 3.27], MAPS)
plt.ylabel("Vidēji āboli")
plt.title("3. att. Salīdzinājums visās kartēs")
plt.legend()
plt.savefig(os.path.join(REPORT, "3_compare.png"))
plt.close()


# ---------------------------------------------------------------
# 8. 4. un 5. attēls: nāves iemesli un siltumkarte (200 spēles katrā kartē)
# ---------------------------------------------------------------
kinds = ["siena", "ķermenis", "riņķošana", "uzvara"]
counts = {"siena": [], "ķermenis": [], "riņķošana": [], "uzvara": []}

fig, axes = plt.subplots(1, len(MAPS), figsize=(16, 4.5))
for i in range(len(MAPS)):
    m = MAPS[i]
    ax = axes[i]
    average, causes, places = evaluate(q, m, True, seeds=range(42, 242))
    for kind in kinds:
        counts[kind].append(causes.count(kind))

    # Siltumkarte: katrā šūnā - cik reizes tur čūska nomira.
    env = make_env(m, 42)
    heat = []
    for r in range(env.height):
        row = []
        for c in range(env.width):
            row.append(places.count((r, c)))
        heat.append(row)
    ax.imshow(walls_picture(env), cmap="Greys")
    ax.imshow(heat, cmap="Reds", alpha=0.7)
    ax.set_title(m)
    ax.axis("off")
fig.suptitle("5. att. Siltumkarte: kur čūska iet bojā")
plt.savefig(os.path.join(REPORT, "5_heatmap.png"))
plt.close()

plt.figure(figsize=(8, 4.5))
bottom = [0, 0, 0, 0]               # stabiņi tiek likti viens uz otra
for kind in kinds:
    plt.bar(MAPS, counts[kind], bottom=bottom, label=kind)
    for i in range(len(MAPS)):
        bottom[i] = bottom[i] + counts[kind][i]
plt.ylabel("Spēles (no 200)")
plt.title("4. att. Nāves iemesli")
plt.legend()
plt.savefig(os.path.join(REPORT, "4_causes.png"))
plt.close()


# ---------------------------------------------------------------
# 9. HTML atskaite (vienkārša tīmekļa lapa ar tabulu un attēliem)
# ---------------------------------------------------------------
header = "<tr><th>Aģents</th>"
for m in MAPS:
    header = header + "<th>" + m + "</th>"
header = header + "</tr>\n"

rows = ""
for agent in results:
    rows = rows + "<tr><td>" + agent + "</td>"
    for m in MAPS:
        rows = rows + "<td>" + str(round(results[agent][m], 2)) + "</td>"
    rows = rows + "</tr>\n"

html = """<!DOCTYPE html><html lang="lv"><head><meta charset="utf-8"><title>Čūska</title></head>
<body style="font-family:sans-serif; max-width:1000px; margin:auto">
<h1>Čūska ar Q-learning</h1>
<h2>Saturs</h2>
<ol><li><a href="#f1">Mācīšanās līknes</a></li><li><a href="#f2">Pirms un pēc</a></li>
<li><a href="#f3">Salīdzinājums</a></li><li><a href="#f4">Nāves iemesli</a></li>
<li><a href="#f5">Siltumkarte</a></li></ol>
<h2>Rezultāti (vidēji āboli, sēklas 42-61)</h2>
<table border="1" cellpadding="4">
""" + header + rows + """</table>
<h2 id="f1">1. Mācīšanās līknes</h2><img src="1_curves.png" width="900">
<p>Ar epsilon samazināšanu čūska sākumā daudz izmēģina, beigās spēlē gandrīz bez nejaušiem gājieniem (1. att.).</p>
<h2 id="f2">2. Pirms un pēc</h2><img src="2_before_after.png" width="900">
<p>Pēc 10 spēlēm čūska ātri ietriecas sienā, pēc 1000 spēlēm tā mērķtiecīgi iet pie āboliem (2. att.).</p>
<h2 id="f3">3. Salīdzinājums</h2><img src="3_compare.png" width="900">
<p>Iemācītais aģents ir daudz labāks par nejaušo. Manā kartē ("karte") tas nav trenēts, tāpēc rezultāts zemāks (3. att.).</p>
<h2 id="f4">4. Nāves iemesli</h2><img src="4_causes.png" width="700">
<p>Garākai čūskai biežāk traucē pašas ķermenis, jo pazīmes neredz strupceļus (4. att.).</p>
<h2 id="f5">5. Siltumkarte</h2><img src="5_heatmap.png" width="900">
<p>Čūska visbiežāk iet bojā pie iekšējām sienām un stūriem (5. att.).</p>
</body></html>"""

file = open(os.path.join(REPORT, "report.html"), "w", encoding="utf-8")
file.write(html)
file.close()
print("Atskaite: report/report.html")
