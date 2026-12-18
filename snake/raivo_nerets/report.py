from statistics import mean

import numpy as np
import matplotlib.pyplot as plt

from agent import HERE


# ==========================================
# SPELES LAUKUMA KRASAS
# ==========================================

def board(v, snake=True):

    grid = np.full(
        (v.height, v.width, 3),
        [14, 29, 49]
    )

    for p in v.walls:
        grid[p] = [94, 115, 137]

    if snake:

        for p in v.snake:
            grid[p] = [46, 208, 156]

        grid[v.snake[0]] = [
            255, 213, 81
        ]

        if v.food:

            grid[v.food] = [
                255, 67, 89
            ]

    return grid.astype("uint8")


# ==========================================
# SLIDOSAIS VIDEJAIS
# ==========================================

def average(y):

    n = min(len(y), 30)

    return np.convolve(
        y,
        np.ones(n) / n,
        "valid"
    )


# ==========================================
# ATSKAITES IZVEIDE
# ==========================================

def build(curves, scores, best, snaps, results):

    from train import LABELS, N

    out = HERE / "report"

    out.mkdir(exist_ok=True)

    names = [
        "Karte 1",
        "Karte 2",
        "Karte 3",
        "Karte 4",
        "Karte 5",
        "Mana"
    ]

    agents = [
        "Nejaušais",
        "Bāze",
        LABELS[best]
    ]

    data = [
        [
            mean(x[0] for x in games)
            for games in group
        ]
        for group in results
    ]

    a, b, c = data

    sections = []
    links = []

    def save(title, text):

        i = len(links) + 1

        plt.savefig(
            out / f"{i}.png",
            dpi=135,
            bbox_inches="tight"
        )

        plt.close()

        links.append(
            f'<a href="#f{i}">'
            f'{i}. {title}</a>'
        )

        sections.append(
            f'<section id="f{i}">'
            f'<h2>{i}. att. {title}</h2>'
            f'<img src="{i}.png" alt="{title}">'
            f'<p>{text} (skat. {i}. att.).</p>'
            f'</section>'
        )

    # ======================================
    # 1. MACISANAS LIKNES
    # ======================================

    fig, axes = plt.subplots(
        len(curves),
        1,
        figsize=(11, 10),
        layout="constrained"
    )

    for ax, y, label in zip(
        axes,
        curves,
        LABELS
    ):

        ax.plot(
            range(1, N + 1),
            y,
            color="#b5d7ed",
            lw=0.7
        )

        ax.plot(
            range(30, N + 1),
            average(y),
            color="#006858",
            lw=2
        )

        ax.set_title(label, loc="left")
        ax.set_ylabel("Āboli")

    axes[-1].set_xlabel("Spēle")

    y = curves[best]

    save(
        "Mācīšanās līknes",
        f"Zaļā līnija rāda 30 spēļu slīdošo vidējo. "
        f"Izvēlētais variants pirmajās 100 spēlēs "
        f"ieguva vidēji {mean(y[:100]):.2f} ābolus, "
        f"pēdējās 100 spēlēs {mean(y[-100:]):.2f}"
    )

    # ======================================
    # 2. PIRMS UN PEC
    # ======================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11, 4)
    )

    for ax, snapshot, n in zip(
        axes,
        snaps,
        [10, 100, 1000]
    ):

        p, reason, v = snapshot

        ax.imshow(board(v))

        ax.axis("off")

        ax.set_title(
            f"Pēc {n} spēlēm\n"
            f"{p} āboli | {reason}"
        )

    save(
        "Pirms un pēc treniņa",
        f"Pārbaudes spēlē otrajā kartē "
        f"rezultāts mainījās no {snaps[0][0]} "
        f"līdz {snaps[-1][0]} āboliem. "
        f"Viena spēle neatspoguļo vidējo sniegumu"
    )

    # ======================================
    # 3. SALIDZINAJUMS
    # ======================================

    x = np.arange(len(names))

    fig, ax = plt.subplots(
        figsize=(11, 4)
    )

    colors = [
        "#e48b39",
        "#596ba8",
        "#008874"
    ]

    for i, row in enumerate(data):

        bars = ax.bar(
            x + (i - 1) * 0.27,
            row,
            0.26,
            label=agents[i],
            color=colors[i]
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            fontsize=8
        )

    ax.set_xticks(x, names)
    ax.set_ylabel("Āboli spēlē")

    ax.legend(
        ncols=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1)
    )

    ax.margins(y=0.16)

    save(
        "Aģentu salīdzinājums",
        f"Turnīra kartēs izvēlētais aģents "
        f"vidēji ieguva {mean(c[:3]):.2f} ābolus, "
        f"nejaušais {mean(a[:3]):.2f}. "
        f"Savā kartē bez treniņa rezultāts "
        f"bija {c[-1]:.2f}"
    )

    # ======================================
    # 4. NAVES IEMESLI
    # ======================================

    groups = results[-1]

    fig, ax = plt.subplots(
        figsize=(10, 4)
    )

    bottom = np.zeros(len(names))

    reasons = [
        "Siena",
        "Ķermenis",
        "Riņķošana",
        "Uzvara",
        "Limits"
    ]

    for reason in reasons:

        counts = [
            sum(
                r == reason
                for _, r, v in g
            )
            for g in groups
        ]

        if sum(counts):

            ax.bar(
                names,
                counts,
                bottom=bottom,
                label=reason
            )

            bottom += counts

    ax.legend(
        ncols=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1)
    )

    ax.set_ylabel("Spēles")

    loops = [
        sum(
            r == "Riņķošana"
            for _, r, v in g
        )
        for g in groups
    ]

    save(
        "Nāves iemesli",
        f"Lielākais riņķošanas gadījumu skaits "
        f"bija kartē {names[np.argmax(loops)]} "
        f"({max(loops)} no 20 spēlēm). "
        f"Sadursmēs ar sienām ieskaitīta "
        f"arī laukuma mala"
    )

    # ======================================
    # 5. SILTUMKARTE
    # ======================================

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(10, 7),
        layout="constrained"
    )

    grids = []

    for g in groups:

        v = g[0][2]

        z = np.zeros(
            (v.height, v.width)
        )

        for _, reason, w in g:

            if reason not in (
                "Uzvara",
                "Limits"
            ):

                z[w.snake[0]] += 1

        grids.append(z)

    peak = max(
        1,
        max(z.max() for z in grids)
    )

    for ax, g, name, z in zip(
        axes.flat,
        groups,
        names,
        grids
    ):

        ax.imshow(
            board(g[0][2], False)
        )

        im = ax.imshow(
            np.ma.masked_equal(z, 0),
            cmap="autumn",
            vmin=1,
            vmax=max(2, peak)
        )

        ax.set_title(name)
        ax.axis("off")

    fig.colorbar(
        im,
        ax=axes,
        label="Nāves vienā šūnā"
    )

    save(
        "Nāves vietu siltumkarte",
        f"Lielākais atkārtojumu skaits "
        f"vienā šūnā ir {int(peak)}. "
        f"Sadursmes gadījumā atzīmēta "
        f"pēdējā derīgā galvas pozīcija"
    )

    # ======================================
    # HTML ATSKAITE
    # ======================================

    page = """
    <!DOCTYPE html>
    <html lang="lv">

    <head>
        <meta charset="UTF-8">

        <meta name="viewport"
              content="width=device-width, initial-scale=1">

        <title>Raivo Nerets - Q-learning</title>

        <style>

            body {
                background: #edf3f7;
                color: #122943;
                font-family: Arial, sans-serif;
                font-size: 17px;
                line-height: 1.6;
                max-width: 1050px;
                margin: auto;
                padding: 3%;
            }

            header {
                background: #10243b;
                color: white;
                padding: 35px;
                border-radius: 20px;
                margin-bottom: 25px;
            }

            section {
                background: white;
                padding: 30px;
                margin: 24px 0;
                border-radius: 20px;
            }

            img {
                width: 100%;
            }

            a {
                display: block;
                color: #006858;
                padding: 5px;
                text-decoration: none;
            }

            a:hover {
                text-decoration: underline;
            }

            h2 {
                font-size: 22px;
            }

            .result {
                font-size: 32px;
                color: #48dfb0;
                font-weight: bold;
            }

        </style>
    </head>

    <body>

        <header>

            <p>RAIVO NERETS / Q-LEARNING</p>

            <h1>Čūska, kas mācās</h1>

    """

    page += (
        f'<div class="result">'
        f'{mean(c[:3]):.2f} āboli spēlē'
        f'</div>'
        f'<p>Vidējais rezultāts turnīra kartēs</p>'
        f'</header>'
    )

    page += "<section>"

    page += "<h2>Saturs</h2>"

    page += "".join(links)

    page += "</section>"

    page += "".join(sections)

    page += "</body></html>"

    (out / "report.html").write_text(
        page,
        encoding="utf-8"
    )

    # ======================================
    # README IZVEIDE
    # ======================================

    md = f"""# Raivo Nerets – Čūska, kas mācās

## Projekta mērķis

Izveidot aģentu, kas ar Q-learning palīdzību
iemācās savākt ābolus un izvairīties no šķēršļiem.

[Atvērt vizuālo atskaiti](report/report.html)

## Palaišana

Komandas jāizpilda mapē snake/raivo_nerets.

- `py -3.12 -m pip install -r requirements.txt`
- `py -3.12 live.py`
- `py -3.12 train.py`
- `py -3.12 ../tournament.py`

## Mācīšanās parametri

- Algoritms: Q-learning
- Spēles katram eksperimentam: {N}
- Seed: 42
- Alpha: no 0.22 līdz 0.04
- Gamma: 0.92
- Epsilon: no 0.55 līdz 0.012
- Treniņa spēļu seed: 1043–{1042 + N}
- Validācijas seed: 8042–8053
- Turnīra seed: 42–61

Alpha nosaka jauno zināšanu ietekmi.
Gamma nosaka nākotnes atalgojuma nozīmi.
Epsilon kontrolē nejaušu darbību izvēli.

## Eksperimenti

Katrs nākamais variants saglabā iepriekšējās izmaiņas.

1. Skolotāja basic_features pirmajā kartē.
2. Treniņš trīs kartēs.
3. Ābola atrašanās vieta attiecībā pret čūsku.
4. Šķēršļu uztveršana divu soļu attālumā.
5. Papildu atalgojums par tuvošanos ābolam.

| Eksperiments | Validācijas vidējie āboli |
|---|---:|
"""

    for name, val in zip(LABELS, scores):

        md += (
            f"| {name} | {val:.2f} |\n"
        )

    md += f"""

## Labākais variants

Izvēlēts **{LABELS[best]}** pēc validācijas rezultāta.

## Gala rezultāti

Katrā kartē izspēlētas 20 spēles.

| Karte | Nejaušais | Bāze | Labākais |
|---|---:|---:|---:|
"""

    for name, i, j, k in zip(
        names,
        a,
        b,
        c
    ):

        md += (
            f"| {name} | {i:.2f} | "
            f"{j:.2f} | {k:.2f} |\n"
        )

    md += f"""

## Secinājumi

Turnīra kartēs izvēlētais aģents vidēji ieguva
{mean(c[:3]):.2f} ābolus spēlē.

Bāzes aģents ieguva {mean(b[:3]):.2f},
savukārt nejaušais aģents {mean(a[:3]):.2f}.

Bāzes aģents pirmajā kartē ieguva {b[0]:.2f},
otrajā {b[1]:.2f}, bet trešajā {b[2]:.2f}.

Sarežģītās kartēs tuvākās briesmas nesniedz
pietiekamu informāciju par to, kur beidzas siena
un kā sasniegt ābolu.

Vienāds novērojums dažādās vietās var prasīt
atšķirīgus pagriezienus. Tādēļ čūska dažreiz
riņķo un zaudē spēli.

## Pārnese uz nepazīstamu karti

Ceturtā, piektā un mana izveidotā karte
netika izmantota pilnajā treniņā.

Manā kartē izvēlētais aģents ieguva
{c[-1]:.2f} ābolus, bet bāzes aģents
{b[-1]:.2f} ābolus spēlē.

Atšķirīgie rezultāti parāda, ka vienās kartēs
iemācīta uzvedība var būt mazāk efektīva
citādā šķēršļu izvietojumā.

## Izmantotās bibliotēkas

- Python
- NumPy
- Matplotlib
"""

    (HERE / "README.md").write_text(
        md,
        encoding="utf-8"
    )