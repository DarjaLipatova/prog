import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    f1_score
)

from train import *


# ==========================================
# GTSRB EVALUATION
# Raivo Nerets
# ==========================================

def main():

    seed()

    R.mkdir(exist_ok=True)

    print("Ielade apmacito modeli...")

    k, epoch, state = torch.load(
        D / "best.pt",
        map_location=device,
        weights_only=True
    )

    runs = torch.load(
        D / "runs.pt",
        weights_only=True
    )

    net = cnn(k)

    net.load_state_dict(state)

    full, test = get_gtsrb_data()

    print("Sagatavo testa attelus...")

    X, y = images(test)

    print("Parbauda modeli...")

    p = predict(
        net,
        X
    ).softmax(1).numpy()

    y = y.numpy()

    pred = p.argmax(1)

    acc = np.mean(y == pred)

    f1 = f1_score(
        y,
        pred,
        average="macro"
    )

    info = (
        f"{variants[k]}, {epoch}. epoha. "
        f"Testa Accuracy {acc:.2%}, "
        f"macro F1 {f1:.4f}."
    )

    print("\n" + "=" * 55)

    print("GALA REZULTATI")

    print(info)

    print("=" * 55)

    plots = []

    def save(fig, title, caption):

        file = f"fig{len(plots) + 1}.png"

        fig.savefig(
            R / file,
            dpi=130,
            bbox_inches="tight"
        )

        plt.close(fig)

        plots.append(
            (file, title, caption)
        )

    # ======================================
    # 1. VISAS 43 KLASES
    # ======================================

    fig, axes = plt.subplots(
        11,
        4,
        figsize=(14, 16),
        layout="constrained"
    )

    for j, ax in enumerate(axes.flat):

        ax.axis("off")

        if j < 43:

            samples = full[
                full.ClassId == j
            ].sample(
                3,
                random_state=42
            )

            strip = []

            for path in samples.Path:

                with Image.open(
                    DATA_DIR / path
                ) as im:

                    strip.append(
                        np.array(
                            im.convert("RGB").resize(
                                (64, 64)
                            )
                        )
                    )

            ax.imshow(np.hstack(strip))

            ax.set_title(
                f"{j} · {names[j]}",
                fontsize=8
            )

    save(
        fig,
        "43 klases",
        "Vienas klases attēli var atšķirties "
        "ar fonu un apgaismojumu."
    )

    # ======================================
    # 2. KLASU SADALIJUMS
    # ======================================

    counts = (
        full.ClassId.value_counts().sort_index()
    )

    fig, ax = plt.subplots(
        figsize=(13, 4)
    )

    ax.bar(
        counts.index,
        counts,
        color="#147d83"
    )

    ax.set(
        xticks=range(43),
        xlabel="Klase",
        ylabel="Attēli"
    )

    save(
        fig,
        "Klašu sadalījums",
        f"Klasē ir no {counts.min()} līdz "
        f"{counts.max()} attēliem. "
        "Macro F1 katrai klasei piešķir "
        "vienādu svaru."
    )

    # ======================================
    # 3. EKSPERIMENTU SALIDZINAJUMS
    # ======================================

    rows = []

    for i, h in enumerate(runs):

        j = int(
            np.argmax(np.array(h)[:, 3])
        )

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(11, 4)
        )

        note = curves(axes, h)

        rows.append(
            f"| {variants[i]} | "
            f"{j + 1} | "
            f"{h[j][3]:.2%} |"
        )

        save(
            fig,
            variants[i],
            f"Labākā validācija "
            f"{h[j][3]:.2%} "
            f"{j + 1}. epohā. "
            + note
        )

    # ======================================
    # 4. KLUDU MATRICA
    # ======================================

    cm = confusion_matrix(
        y,
        pred,
        labels=range(43)
    )

    fig, ax = plt.subplots(
        figsize=(13, 12)
    )

    ax.imshow(
        np.log1p(cm),
        cmap="Blues"
    )

    ax.set(
        xticks=range(43),
        yticks=range(43),
        xlabel="Prognoze",
        ylabel="Patiesā klase"
    )

    for i, j in zip(*cm.nonzero()):

        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=7,
            color=(
                "white"
                if cm[i, j] > 40
                else "black"
            )
        )

    pair = cm + cm.T

    i, j = np.unravel_index(
        np.triu(pair, 1).argmax(),
        pair.shape
    )

    if i != j:

        twins = (
            f"Biežāk jauktas {names[i]} "
            f"un {names[j]} "
            f"({pair[i, j]} reizes)."
        )

    else:

        twins = "Kļūdu nav."

    print(twins)

    save(
        fig,
        "Kļūdu matrica",
        twins
        + " Krāsu intensitāte ir logaritmiska."
    )

    # ======================================
    # 5. PARLIECINATAKAS KLUDAS
    # ======================================

    wrong = np.flatnonzero(
        pred != y
    )

    worst = wrong[
        np.argsort(
            -p[wrong].max(1)
        )[:3]
    ]

    raw = []

    for path in test.Path:

        with Image.open(
            DATA_DIR / path
        ) as im:

            raw.append(
                np.array(
                    im.convert("RGB").resize(
                        (48, 48)
                    )
                )
            )

    gray = np.mean(
        raw,
        axis=3,
        dtype=np.float32
    )

    light = gray.mean((1, 2))

    dy, dx = np.gradient(
        gray,
        axis=(1, 2)
    )

    sharp = (
        abs(dx) + abs(dy)
    ).mean((1, 2))

    tilt = (
        abs((dx * dy).mean((1, 2)))
        / (
            (dx * dx + dy * dy).mean((1, 2))
            + 1e-6
        )
    )

    # Atlasa sarezgitakus testa attelus

    ids = list(
        dict.fromkeys([
            *worst,
            *light.argsort()[:2],
            *sharp.argsort()[:2],
            *(-tilt).argsort()[:3],
            *range(9)
        ])
    )[:9]

    # ======================================
    # 6. DEVINU ZIMJU REZGIS
    # ======================================

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(13, 12),
        layout="constrained"
    )

    for ax, idx in zip(
        axes.flat,
        ids
    ):

        ax.imshow(raw[idx])

        ax.set(
            xticks=[],
            yticks=[],
            title=names[y[idx]]
        )

        top = p[idx].argsort()[-2:][::-1]

        ax.set_xlabel(
            "\n".join(
                f"{names[j]} {p[idx, j]:.2%}"
                for j in top
            ),
            fontsize=9
        )

        for edge in ax.spines.values():

            edge.set(
                color=(
                    "green"
                    if pred[idx] == y[idx]
                    else "red"
                ),
                linewidth=4
            )

    save(
        fig,
        "Testa prognozes",
        "Augšā ir patiesā klase, zem attēla "
        "divi minējumi. Iekļauti tumši kadri, "
        "vāji konturēti attēli un izteiktas "
        "diagonāles."
    )

    # ======================================
    # 7. KLUDU IEMESLU ANALIZE
    # ======================================

    errors = []

    for idx in worst:

        reasons = []

        if light[idx] < np.median(light):

            reasons.append(
                f"zems gaišums "
                f"({light[idx]:.0f}/255)"
            )

        if sharp[idx] < np.median(sharp):

            reasons.append(
                "vāji izteiktas malas"
            )

        if min(
            test.iloc[idx].Width,
            test.iloc[idx].Height
        ) < 40:

            reasons.append(
                "mazs sākotnējais attēls"
            )

        if max(y[idx], pred[idx]) <= 8:

            reasons.append(
                "līdzīgi ātruma zīmju cipari"
            )

        why = (
            ", ".join(reasons)
            or "pēc samazināšanas līdz 32×32 "
               "var zust atšķirīgas detaļas"
        )

        errors.append(
            f"{test.iloc[idx].Path} — "
            f"{names[y[idx]]} → "
            f"{names[pred[idx]]} "
            f"({p[idx, pred[idx]]:.3%}). "
            f"Iespējamais iemesls — {why}."
        )

    # ======================================
    # 8. KONVOLUCIJAS FILTRU REDZE
    # ======================================

    idx = int(ids[0])

    with torch.no_grad():

        maps = net[0](
            X[idx:idx + 1].to(device)
        )[0].cpu().numpy()

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(9, 9)
    )

    axes.flat[0].imshow(
        (X[idx].permute(1, 2, 0) + 1) / 2
    )

    axes.flat[0].set_title("CNN ievade")

    rgb = X[idx].numpy()

    g = rgb.mean(0)

    features = [
        g,
        np.diff(g, axis=1, prepend=0),
        np.diff(g, axis=0, prepend=0),
        rgb[0] - rgb[2]
    ]

    labels = [
        "Gaišums",
        "Vertikālas malas",
        "Horizontālas malas",
        "Sarkanā un zilā starpība"
    ]

    for ax in axes.flat:

        ax.axis("off")

    filters = maps.std(
        (1, 2)
    ).argsort()[-8:]

    for ax, j in zip(
        list(axes.flat)[1:],
        filters
    ):

        ax.imshow(
            maps[j],
            cmap="gray"
        )

        corr = [
            np.corrcoef(
                maps[j].ravel(),
                v.ravel()
            )[0, 1]
            for v in features
        ]

        m = int(
            np.argmax(
                np.abs(np.nan_to_num(corr))
            )
        )

        ax.set_title(
            f"F{j} · {labels[m]}\n"
            f"r={corr[m]:.2f}",
            fontsize=9
        )

    save(
        fig,
        "Pirmā slāņa filtri",
        "Pie katra filtra norādīta stiprākā "
        "saistība ar vienu no četrām attēla "
        "pazīmēm. Tā raksturo šo piemēru."
    )

    # ======================================
    # 9. README GENERESANA
    # ======================================

    table = (
        "| Modelis | Epoha | Validācija |\n"
        "|---|---:|---:|\n"
        + "\n".join(rows)
    )

    analysis = "\n\n".join(errors)

    md = f"""# Raivo Nerets — GTSRB

## Ceļa zīmju atpazīšana

Izveidots CNN neironu tīkls 43 ceļa zīmju
klašu atpazīšanai.

[Atvērt grafisko atskaiti](report/report.html)

## Eksperimentu rezultāti

{table}

## Gala rezultāts

{info}

## Biežāk jauktās ceļa zīmes

{twins}

## Trīs lielāko kļūdu analīze

{analysis}

## Datu sagatavošana

- ROI izgriešana
- Attēlu izmērs 32x32
- Normalizācija
- Seed 42
- Dalīšana pa attēlu sērijām

## Eksperimenti

Uzlabojumi tiek pievienoti secīgi.

1. Bāzes CNN
2. Batch Normalization
3. Dropout
4. Datu augmentācija

Labākais modelis izvēlēts pēc validācijas
precizitātes.

## Palaišana

python live.py

python train.py

python evaluate.py
"""

    (D / "README.md").write_text(
        md,
        encoding="utf-8"
    )

    # ======================================
    # 10. HTML ATSKAITES GENERESANA
    # ======================================

    page = """
    <!DOCTYPE html>
    <html lang="lv">
    <head>
    <meta charset="UTF-8">
    <title>GTSRB - Raivo Nerets</title>

    <style>
    body {
        max-width: 1000px;
        margin: auto;
        padding: 30px;
        font-family: Arial, sans-serif;
        font-size: 17px;
        line-height: 1.6;
        color: #15304a;
        background: #f3f6fa;
    }

    h1 {
        color: #173c60;
    }

    h2 {
        border-bottom: 3px solid #148c89;
        padding-bottom: 8px;
        margin-top: 40px;
    }

    img {
        width: 100%;
        border-radius: 12px;
        background: white;
        box-shadow: 0 3px 14px #00000015;
    }

    a {
        color: #087c79;
    }

    .result {
        padding: 20px;
        border-radius: 12px;
        background: #123952;
        color: white;
        font-size: 20px;
    }

    </style>
    </head>
    <body>
    """

    page += (
        "<h1>Raivo Nerets — GTSRB</h1>"
        "<p>Ceļa zīmju atpazīšana ar "
        "konvolūcijas neironu tīklu</p>"
    )

    page += (
        f'<div class="result">{info}</div>'
    )

    page += "<h2>Satura rādītājs</h2>"

    for n, (_, title, _) in enumerate(
        plots,
        1
    ):

        page += (
            f'<a href="#f{n}">'
            f'{n}. {title}</a><br>'
        )

    for n, (file, title, caption) in enumerate(
        plots,
        1
    ):

        page += (
            f'<h2 id="f{n}">'
            f'{n}. att. {title}</h2>'
            f'<img src="{file}" alt="{title}">'
            f'<p>{caption} '
            f'(skat. {n}. att.)</p>'
        )

    page += (
        "<h2>Kļūdu analīze "
        "(skat. 8. att.)</h2>"
    )

    for error in errors:

        page += f"<p>{error}</p>"

    page += "</body></html>"

    (R / "report.html").write_text(
        page,
        encoding="utf-8"
    )

    print("\n" + "=" * 55)

    print("ATSКАITE IZVEIDOTA!")

    print(R / "report.html")

    print("README.md izveidots!")

    print("=" * 55)


if __name__ == "__main__":

    main()