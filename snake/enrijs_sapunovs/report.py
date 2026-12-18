"""Izveido report/report.html un README.md.   Palaišana:  python report.py   (pēc train.py)"""
import html
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_env import load_map  # noqa: E402
from train import HERE, MAPS, SCORED, greedy, label, mean, play  # noqa: E402

OUT = HERE / "report"
REASONS = ["siena", "ķermenis", "riņķošana", "uzvara"]
COLORS = ["#e03131", "#f08c00", "#7048e8", "#2f9e44"]


def moving(xs, w=100):
    out, s = [], 0.0
    for i, x in enumerate(xs):
        s += x
        if i >= w:
            s -= xs[i - w]
        out.append(s / min(i + 1, w))
    return out


def gif(frames, name, path, cell=18):
    h, w, walls, _ = load_map(name)
    imgs = []
    for snake, food in frames:
        im = Image.new("RGB", (w * cell, h * cell), "black")
        d = ImageDraw.Draw(im)
        for r, c in walls:
            d.rectangle([c * cell, r * cell, (c + 1) * cell - 1, (r + 1) * cell - 1], fill="#2340d8")
        if food:
            d.ellipse([food[1] * cell + 3, food[0] * cell + 3, (food[1] + 1) * cell - 4, (food[0] + 1) * cell - 4],
                      fill="#e8364f")
        for i, (r, c) in enumerate(snake):
            d.rectangle([c * cell + 1, r * cell + 1, (c + 1) * cell - 2, (r + 1) * cell - 2],
                        fill="#ffd400" if i == 0 else "#2fa84f")
        imgs.append(im)
    if len(imgs) > 150:
        imgs = imgs[::len(imgs) // 150 + 1] + imgs[-1:]
    imgs += [imgs[-1]] * 8
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=90, loop=0)


def main():
    OUT.mkdir(exist_ok=True)
    res = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    rows, best = res["rows"], res["rows"][res["best"]]
    Q = json.loads((HERE / "q_table.json").read_text(encoding="utf-8"))
    pol = greedy(Q, "own")
    labels = [label(m) for m in MAPS]
    figs = []

    # 1. Mācīšanās līknes
    fig, ax = plt.subplots(figsize=(10, 5))
    for row in rows[1:]:
        ax.plot(moving(row["curve"]), label=row["name"], linewidth=1.3)
    ax.set_xlabel("spēle")
    ax.set_ylabel("āboli spēlē (slīdošais vidējais, 100 spēles)")
    ax.set_xscale("log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curves.png", dpi=120)
    plt.close(fig)
    tail = mean(best["curve"][-1000:])
    figs.append(("Mācīšanās līknes", '<img src="learning_curves.png" style="max-width:100%">',
                 f"Katrs eksperiments trenēts savās kartēs, ar izpēti (ε &gt; 0), tāpēc rezultāti treniņā ir sliktāki nekā "
                 f"gala vērtējumā. Labākais eksperiments ({html.escape(best['name'])}) pēdējās 1000 spēlēs vidēji "
                 f"ēd {tail:.1f} ābolus."))

    # 2. Pirms un pēc
    snaps, parts, scores = res["snapshots"], [], []
    for ep in ("10", "100", "1000"):
        frames = []
        r = play(greedy(snaps[ep], "own"), "karte_3", 42, frames)
        gif(frames, "karte_3", OUT / f"ep{ep}.gif")
        parts.append(f'<figure style="display:inline-block;margin:4px"><img src="ep{ep}.gif">'
                     f'<figcaption>pēc {ep} spēlēm: {r["score"]} āboli</figcaption></figure>')
        scores.append(r["score"])
    figs.append(("Čūska pēc 10, 100 un 1000 spēlēm (karte_3, seed 42)", "".join(parts),
                 f"Pēc 10 spēlēm čūska iet bojā uzreiz ({scores[0]} āboli), pēc 100 jau izvairās no sienām "
                 f"({scores[1]}), pēc 1000 spēlēm tā apēd {scores[2]}."))

    # 3. Salīdzinājums
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(labels))
    for k, (row, col) in enumerate(((rows[0], "#adb5bd"), (rows[1], "#4dabf7"), (best, "#2f9e44"))):
        ax.bar(x + (k - 1) * 0.27, [row["scores"][m] for m in labels], 0.27,
               label=row["name"], color=col)
    ax.set_xticks(x, labels)
    ax.set_ylabel("vidējais ābolu skaits (20 spēles, seed 42–61)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png", dpi=120)
    plt.close(fig)
    figs.append(("Nejaušais, bāzes un labākais aģents visās kartēs", '<img src="comparison.png" style="max-width:100%">',
                 f"Bāzes aģents labi spēlē tikai kartē, kurā trenēts ({rows[1]['scores']['karte_1']:.1f} ābolu karte_1), "
                 f"bet kartēs ar sienām krītas. Labākais aģents turnīra kartēs vidēji dabū "
                 f"{mean(best['scores'][m] for m in SCORED):.1f} ābolus pret {mean(rows[1]['scores'][m] for m in SCORED):.1f} bāzei."))

    # 4. un 5. Nāves iemesli un siltumkarte
    deaths = {}
    for m in MAPS:
        deaths[m] = [play(pol, m, s) for s in range(100, 200)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bottom = np.zeros(len(MAPS))
    for reason, col in zip(REASONS, COLORS):
        vals = np.array([sum(g["reason"] == reason for g in deaths[m]) for m in MAPS])
        ax.bar(labels, vals, bottom=bottom, label=reason, color=col)
        bottom += vals
    ax.set_ylabel("spēles no 100")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "death_reasons.png", dpi=120)
    plt.close(fig)
    top = {m: Counter(g["reason"] for g in deaths[m]).most_common(1)[0][0] for m in MAPS}
    figs.append(("Nāves iemesli katrā kartē (100 spēles, seed 100–199)", '<img src="death_reasons.png" style="max-width:100%">',
                 "Visbiežākais iemesls: " + ", ".join(f"{label(m)} — {top[m]}" for m in MAPS) + "."))

    fig, axs = plt.subplots(2, 3, figsize=(12, 7.5))
    for ax, m in zip(axs.ravel(), MAPS):
        h, w, walls, _ = load_map(m)
        wall = np.zeros((h, w))
        for r, c in walls:
            wall[r, c] = 1
        heat = np.zeros((h, w))
        for g in deaths[m]:
            heat[g["cell"]] += 1
        ax.imshow(wall, cmap=matplotlib.colors.ListedColormap(["#111111", "#2340d8"]))
        ax.imshow(np.ma.masked_where(heat == 0, heat), cmap="autumn_r")
        ax.set_title(label(m))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "heatmap.png", dpi=120)
    plt.close(fig)
    figs.append(("Kur čūska iet bojā (siltumkarte)", '<img src="heatmap.png" style="max-width:100%">',
                 "Dzeltenā līdz sarkanā krāsa rāda vietas, kur čūska gājusi bojā visbiežāk. Tās ir ap sienu stūriem, "
                 "durvīm un koridoriem, kurus tā nepaspēj apiet."))

    # HTML
    toc = "".join(f'<li><a href="#f{k}">{k}. att. {html.escape(t)}</a></li>' for k, (t, _, _) in enumerate(figs, 1))
    body = "".join(f'<section id="f{k}"><h2>{k}. att. {html.escape(t)}</h2>{inner}<p>{cap}</p></section>'
                   for k, (t, inner, cap) in enumerate(figs, 1))
    (OUT / "report.html").write_text(
        f"<!DOCTYPE html><html lang='lv'><meta charset='utf-8'><title>Čūska, kas mācās</title>"
        f"<body style='font-family:sans-serif;max-width:1000px;margin:30px auto;line-height:1.5'>"
        f"<h1>Čūska, kas mācās (Q-learning)</h1><p>Aģents: Q tabula ar 11 pamatpazīmēm un 3 strupceļa pazīmēm. "
        f"Mācīšanās līknes — 1. att., attīstība — 2. att., salīdzinājums — 3. att., kļūdas — 4. un 5. att.</p>"
        f"<ol>{toc}</ol>{body}</body></html>", encoding="utf-8")

    # README
    head = "| Versija | " + " | ".join(labels[:3]) + " | vidēji 1–3 | " + " | ".join(labels[3:]) + " |"
    table = [head, "|" + "---|" * (len(labels) + 2)]
    for row in rows:
        s = row["scores"]
        table.append(f"| {row['name']} | " + " | ".join(f"{s[m]:.1f}" for m in labels[:3]) +
                     f" | **{mean(s[m] for m in labels[:3]):.1f}** | " + " | ".join(f"{s[m]:.1f}" for m in labels[3:]) + " |")
    (HERE / "README.md").write_text("\n".join([
        "# Čūska, kas mācās (Q-learning)", "",
        "Vidējais ābolu skaits 20 spēlēs (seed 42–61, bez izpētes). Treniņā izmantoti citi seed, un `mana karte` treniņā nav izmantota.", "",
        *table, "",
        "## Secinājumi", "",
        f"- Nejaušais aģents apēd gandrīz neko ({mean(rows[0]['scores'][m] for m in SCORED):.1f} ābolu turnīra kartēs).",
        f"- Bāzes aģents ar `basic_features` karte_1 sasniedz {rows[1]['scores']['karte_1']:.1f} ābolus, bet kartēs ar sienām tikai "
        f"{rows[1]['scores']['karte_2']:.1f} un {rows[1]['scores']['karte_3']:.1f}. Tā 11 pazīmes redz tikai tiešos kaimiņus un ābola "
        "virzienu, tāpēc strupceļi un stūri aiz sienām ir neredzami, un čūska ieiet sev slazdā.",
        "- Treniņš kartēs 1–5 bez jaunām pazīmēm ievērojami nepalīdz: stāvoklis neatšķir kartes, un dažādu karšu pieredze sajaucas.",
        "- Strupceļa pazīme (`dead_end`) un lielāks spēļu skaits ar mazāku α un lielāku γ dod visvairāk: "
        f"gala aģents turnīra kartēs vidēji ēd {mean(best['scores'][m] for m in SCORED):.1f} ābolus.",
        f"- Pārnese: savā kartē, kurā tas nav trenēts, gala aģents ēd {best['scores']['mana karte']:.1f} ābolus "
        f"(nejaušais {rows[0]['scores']['mana karte']:.1f}). Karte_4 un karte_5 ir grūtas, jo čūskai nav pazīmes par to, kur ir durvis.", "",
        "## Faili", "",
        "- `python live.py` — animēta mācīšanās",
        "- `python train.py` — pilnais treniņš, izveido `q_table.json` un `results.json`",
        "- `python report.py` — izveido atskaiti",
        "- `agent.py` — turnīra aģents", "",
        "Atskaite: [report/report.html](report/report.html)", ""]), encoding="utf-8")
    print("Gatavs: report/report.html un README.md")


if __name__ == "__main__":
    main()
