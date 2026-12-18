"""Gala vērtējums testa kopā, report/report.html un README.md.   Palaišana:  python evaluate.py   (pēc train.py)"""
import html
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402

from train import CLASS_NAMES, DEV, HERE, Net, get_gtsrb_data, load_images, predict  # noqa: E402

OUT = HERE / "report"


def short(k, n=22):
    return CLASS_NAMES[k][:n]


def main():
    OUT.mkdir(exist_ok=True)
    res = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    best = res["experiments"][res["best"]]
    _, test = get_gtsrb_data()
    X, y = load_images(test), test["ClassId"].values
    net = Net(best["cfg"]["bn"], best["cfg"]["drop"]).to(DEV)
    net.load_state_dict(torch.load(HERE / "model.pt", map_location=DEV))
    net.eval()
    P = predict(net, X)
    pred = P.argmax(1)
    acc, f1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
    print(f"Testa kopa: accuracy {acc:.4f}, macro F1 {f1:.4f}")
    figs = []

    # 1. Treniņa līknes
    h = best["hist"]
    ep = range(1, len(h["loss"]) + 1)
    m = int(np.argmin(h["val_loss"])) + 1
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, k, title in ((ax[0], "loss", "Loss"), (ax[1], "acc", "Precizitāte")):
        a.plot(ep, h[k], label="treniņš")
        a.plot(ep, h["val_" + k], label="validācija")
        a.axvline(m, ls="--", c="gray")
        a.set_title(title)
        a.set_xlabel("epoha")
        a.legend()
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=120)
    plt.close(fig)
    late = m < len(h["loss"]) and h["val_loss"][-1] > h["val_loss"][m - 1] * 1.05
    figs.append(("Treniņa līknes", "curves.png",
                 f"Validācijas loss ir zemākais {m}. epohā (pārtrauktā līnija). "
                 + ("Pēc tās tas aug, kamēr treniņa loss krīt: sākas pārmācīšanās."
                    if late else "Pēc tās tas būtiski neaug, tātad ar augmentāciju un Dropout pārmācīšanās ir maza.")))

    # 2. Zīmju minēšanas režģis
    rng = np.random.RandomState(42)
    dark = np.argsort(X.mean((1, 2, 3)))[:4]
    small = np.argsort((test["Width"] * test["Height"]).values)[:4]
    idx = list(dict.fromkeys([int(i) for i in rng.choice(len(X), 8, replace=False)]
                             + [int(i) for i in dark] + [int(i) for i in small]))[:16]
    fig, axs = plt.subplots(4, 4, figsize=(11, 11))
    for a in axs.ravel():
        a.axis("off")
    ok = 0
    for a, i in zip(axs.ravel(), idx):
        top = np.argsort(-P[i])[:2]
        good = pred[i] == y[i]
        ok += good
        a.axis("on")
        a.imshow(X[i])
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_edgecolor("#2f9e44" if good else "#e03131")
            s.set_linewidth(4)
        a.set_title(f"{short(top[0], 20)}: {P[i][top[0]] * 100:.0f}%\n{short(top[1], 20)}: {P[i][top[1]] * 100:.0f}%", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "grid.png", dpi=120)
    plt.close(fig)
    figs.append(("Zīmju minēšanas režģis", "grid.png",
                 f"{ok} no {len(idx)} zīmēm atpazītas pareizi, arī tumšas un ļoti mazas. Zaļš rāmītis — pareizi, "
                 "sarkans — kļūda; zem attēla divi ticamākie minējumi."))

    # 3. Kļūdu matrica
    cm = confusion_matrix(y, pred, labels=list(range(43)))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(off, cmap="magma")
    ax.set_xlabel("modeļa prognoze")
    ax.set_ylabel("patiesā klase")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=120)
    plt.close(fig)
    pairs = [(a, b, int(off[a, b])) for a, b in zip(*np.unravel_index(np.argsort(-off.ravel())[:3], off.shape))
             if off[a, b] > 0]
    figs.append(("Kļūdu matrica (diagonāle noņemta)", "confusion_matrix.png",
                 "Biežāk jauktās zīmes: " + "; ".join(
                     f"{html.escape(short(a, 30))} → {html.escape(short(b, 30))} ({n}×)" for a, b, n in pairs)
                 + ". Tās ir līdzīgas zīmes, piemēram, ātruma ierobežojumi, kas atšķiras tikai ar ciparu."))

    # 4. Filtru redze
    i0 = int(np.where(y == 14)[0][0]) if (y == 14).any() else 0
    xt = torch.from_numpy(X[i0:i0 + 1]).permute(0, 3, 1, 2).float().div(255).to(DEV)
    with torch.no_grad():
        fm = net.c1((xt - 0.5) / 0.5)[0].cpu().numpy()
    order = np.argsort(-fm.reshape(len(fm), -1).var(1))[:8]
    fig, axs = plt.subplots(3, 3, figsize=(8, 8))
    axs[0, 0].imshow(X[i0])
    axs[0, 0].set_title(short(y[i0], 18))
    for a, k in zip(axs.ravel()[1:], order):
        a.imshow(fm[k], cmap="gray")
        a.set_title(f"filtrs {k}", fontsize=9)
    for a in axs.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "feature_maps.png", dpi=120)
    plt.close(fig)
    figs.append(("Filtru redze: pirmā Conv slāņa feature maps", "feature_maps.png",
                 "Pirmais attēls ir ievade, pārējie ir 8 filtri ar vislielāko izkliedi. Daži filtri izceļ zīmes "
                 "ārējo kontūru un malas, citi reaģē uz gaišajiem un tumšajiem laukumiem iekšpusē."))

    # Kļūdu analīze
    conf = P[np.arange(len(y)), pred]
    wrong = np.where(pred != y)[0]
    worst = [int(i) for i in wrong[np.argsort(-conf[wrong])][:3]]
    lines = []
    if worst:
        fig, axs = plt.subplots(1, len(worst), figsize=(4 * len(worst), 4.4))
        axs = np.atleast_1d(axs)
        for a, i in zip(axs, worst):
            a.imshow(X[i])
            a.axis("off")
            a.set_title(f"patiesība: {short(y[i], 24)}\nmodelis: {short(pred[i], 24)} ({conf[i] * 100:.0f}%)", fontsize=8)
            bits = []
            if X[i].mean() < 60:
                bits.append("attēls ir ļoti tumšs")
            if min(test.iloc[i]["Width"], test.iloc[i]["Height"]) < 35:
                bits.append("attēls ir ļoti mazs un izplūdis")
            bits.append(f"zīmes '{short(y[i], 30)}' un '{short(pred[i], 30)}' izskatās līdzīgas")
            lines.append(f"Patiesība '{CLASS_NAMES[y[i]]}', modelis '{CLASS_NAMES[pred[i]]}' ar {conf[i] * 100:.0f}%: "
                         + ", ".join(bits) + ".")
        fig.tight_layout()
        fig.savefig(OUT / "errors.png", dpi=120)
        plt.close(fig)
        figs.append(("Trīs pārliecinātākās kļūdas", "errors.png", " ".join(html.escape(t) for t in lines)))

    # HTML
    toc = "".join(f'<li><a href="#f{k}">{k}. att. {html.escape(t)}</a></li>' for k, (t, _, _) in enumerate(figs, 1))
    body = "".join(f'<section id="f{k}"><h2>{k}. att. {html.escape(t)}</h2><img src="{f}" style="max-width:100%">'
                   f"<p>{c}</p></section>" for k, (t, f, c) in enumerate(figs, 1))
    (OUT / "report.html").write_text(
        "<!DOCTYPE html><html lang='lv'><meta charset='utf-8'><title>Ceļa zīmju atpazīšana</title>"
        "<body style='font-family:sans-serif;max-width:1000px;margin:30px auto;line-height:1.5'>"
        f"<h1>Ceļa zīmju atpazīšana (GTSRB)</h1><p>Testa kopa: accuracy <b>{acc * 100:.2f}%</b>, "
        f"macro F1 <b>{f1 * 100:.2f}%</b>. Treniņa līknes — 1. att., minējumi — 2. att., "
        f"kļūdu matrica — 3. att., filtri — 4. att.</p><ol>{toc}</ol>{body}</body></html>", encoding="utf-8")

    # README
    table = ["| Versija | Val. accuracy | Val. loss |", "|---|---:|---:|"]
    for e in res["experiments"]:
        table.append(f"| {e['name']} | {e['val_acc'] * 100:.2f}% | {e['hist']['val_loss'][-1]:.3f} |")
    (HERE / "README.md").write_text("\n".join([
        "# Ceļa zīmju atpazīšana (GTSRB)", "",
        f"**Testa kopa (12 630 attēli): accuracy {acc * 100:.2f}%, macro F1 {f1 * 100:.2f}%.** Mērķis: vismaz 95%.", "",
        f"Gala modelis: {best['name']}. Attēli izgriezti pēc `Roi` un pārveidoti uz 32×32; treniņš un validācija "
        "dalīti pa sērijām (`split_train_val`, seed 42); testa kopa izmantota tikai šim gala vērtējumam.", "",
        "## Eksperimenti (validācijas kopa)", "", *table, "",
        "Katrs nākamais eksperiments pievieno vienu uzlabojumu iepriekšējam. Spoguļošana augmentācijā netiek lietota, "
        "jo tā maina zīmju nozīmi (piemēram, \"pa labi\" kļūtu par \"pa kreisi\").", "",
        "## Kļūdu analīze", "", *[f"{k}. {t}" for k, t in enumerate(lines, 1)], "",
        "## Palaišana", "",
        "- `python live.py` — grafiskā vide, ātrs treniņš tiešraidē",
        "- `python train.py` — pilnais treniņš ar eksperimentiem (saglabā `model.pt`, `results.json`)",
        "- `python evaluate.py` — gala vērtējums testa kopā un `report/report.html`", "",
        "Atskaite: [report/report.html](report/report.html)", ""]), encoding="utf-8")
    print("Gatavs: report/report.html un README.md")


if __name__ == "__main__":
    main()
