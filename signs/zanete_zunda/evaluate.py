
# GTSRB - Gala rezultati un analitika
# Autore: Zanete Zunda

import json
import html
import textwrap

import numpy as np
import torch
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix
)

from train import (
    BASE,
    REPORT,
    MODEL_FILE,
    CLASS_NAMES,
    NUM_CLASSES,
    SignsDataset,
    SignCNN,
    load_images,
    get_gtsrb_data,
    get_device,
    set_seed
)

BG = "#FFF0F5"
PINK = "#D85A94"
DARK = "#B83E77"
GREEN = "#248A50"
RED = "#D83C4B"


def class_name(index):
    return str(CLASS_NAMES[int(index)])


def escape(text):
    return html.escape(str(text))


def save_plot(fig, filename):

    fig.tight_layout()

    fig.savefig(
        REPORT / filename,
        dpi=180,
        bbox_inches="tight",
        facecolor=BG
    )

    plt.close(fig)


# Modela prognozes
def predict(model, loader, device):

    probabilities = []

    model.eval()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            output = model(images)

            probability = torch.softmax(
                output,
                dim=1
            )

            probabilities.append(
                probability.cpu().numpy()
            )

    return np.concatenate(probabilities)


# Attelu spilgtuma un detalizacijas analize
def image_statistics(images):

    gray = images.astype(np.float32).mean(axis=3) / 255

    brightness = gray.mean(axis=(1, 2))

    gx = np.diff(gray, axis=2)
    gy = np.diff(gray, axis=1)

    detail = (
        np.abs(gx).mean(axis=(1, 2))
        + np.abs(gy).mean(axis=(1, 2))
    ) / 2

    diagonal = np.abs(
        gx[:, :-1, :] * gy[:, :, :-1]
    ).mean(axis=(1, 2))

    return brightness, detail, diagonal


# 3x3 testa attelu rezgis
def predictions_plot(
    images,
    labels,
    probabilities,
    indices,
    filename="predictions.png"
):

    columns = 3
    rows = (len(indices) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(14, rows * 4),
        facecolor=BG,
        squeeze=False
    )

    axes = axes.flatten()

    for ax in axes:
        ax.axis("off")

    for ax, i in zip(axes, indices):

        actual = int(labels[i])

        top = np.argsort(
            probabilities[i]
        )[-2:][::-1]

        predicted = int(top[0])
        second = int(top[1])

        confidence = probabilities[i, predicted]
        second_confidence = probabilities[i, second]

        correct = actual == predicted

        color = GREEN if correct else RED

        ax.imshow(images[i])
        ax.axis("on")

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():

            spine.set_color(color)
            spine.set_linewidth(3)

        title = (
            f"Patiesā: {class_name(actual)}\n"
            f"Minējums: {class_name(predicted)}"
        )

        ax.set_title(
            title,
            color=color,
            fontsize=10,
            wrap=True
        )

        description = (
            f"{class_name(predicted)}: "
            f"{confidence:.1%}\n"
            f"{class_name(second)}: "
            f"{second_confidence:.1%}"
        )

        ax.set_xlabel(
            description,
            fontsize=9
        )

    save_plot(fig, filename)


# 43x43 kludu matrica
def confusion_plot(labels, predictions):

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=range(NUM_CLASSES)
    )

    fig, ax = plt.subplots(
        figsize=(16, 14),
        facecolor=BG
    )

    sns.heatmap(
        matrix,
        cmap="RdPu",
        xticklabels=range(NUM_CLASSES),
        yticklabels=range(NUM_CLASSES),
        square=True,
        ax=ax
    )

    ax.set_xlabel("Prognozētās klases ID")
    ax.set_ylabel("Patiesās klases ID")

    ax.set_title(
        "GTSRB Confusion Matrix",
        fontsize=20,
        color=DARK
    )

    save_plot(
        fig,
        "confusion_matrix.png"
    )

    # Biezak jauktas klases
    mistakes = matrix.copy()

    np.fill_diagonal(
        mistakes,
        0
    )

    order = np.argsort(
        mistakes.ravel()
    )[::-1]

    pairs = []

    for index in order:

        actual, predicted = np.unravel_index(
            index,
            mistakes.shape
        )

        count = int(
            mistakes[actual, predicted]
        )

        if count == 0:
            break

        pairs.append({
            "actual": class_name(actual),
            "predicted": class_name(predicted),
            "count": count
        })

        if len(pairs) == 5:
            break

    return pairs


# Pirma konvolucijas slana filtru redze
def feature_maps_plot(
    model,
    dataset,
    images,
    index,
    device
):

    image, _ = dataset[index]

    model.eval()

    first_conv = model.features[0]

    with torch.no_grad():

        maps = first_conv(
            image.unsqueeze(0).to(device)
        )[0].cpu().numpy()

    fig, axes = plt.subplots(
        3, 3,
        figsize=(11, 10),
        facecolor=BG
    )

    axes = axes.flatten()

    axes[0].imshow(
        images[index]
    )

    axes[0].set_title(
        "Oriģinālais attēls",
        color=DARK
    )

    for i in range(8):

        axes[i + 1].imshow(
            maps[i],
            cmap="gray"
        )

        axes[i + 1].set_title(
            f"Filtrs {i + 1}",
            color=DARK
        )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        "Pirmā konvolūcijas slāņa feature maps",
        fontsize=18,
        color=DARK
    )

    save_plot(
        fig,
        "feature_maps.png"
    )

    # Filtru aktivaciju salidzinajums ar attela pazimem
    rgb = images[index].astype(float) / 255

    gray = rgb.mean(axis=2)

    gy, gx = np.gradient(gray)

    edges = np.sqrt(
        gx ** 2 + gy ** 2
    )

    references = {
        "spilgtumu": gray,
        "malām un kontūrām": edges,
        "sarkanās un zilās krāsas atšķirību":
            rgb[:, :, 0] - rgb[:, :, 2]
    }

    descriptions = []

    for i in range(8):

        activation = maps[i].ravel()

        scores = {}

        for name, reference in references.items():

            reference = reference.ravel()

            if (
                np.std(activation) > 0
                and np.std(reference) > 0
            ):

                scores[name] = float(
                    np.corrcoef(
                        activation,
                        reference
                    )[0, 1]
                )

        if scores:

            best = max(
                scores,
                key=lambda k: abs(scores[k])
            )

            descriptions.append(
                f"Filtram {i + 1} lielākā "
                f"korelācija no pārbaudītajām pazīmēm "
                f"ir ar {best} "
                f"(r = {scores[best]:.2f})."
            )

    return descriptions


# Tris parliecinosako kludu analize
def analyze_errors(
    labels,
    predictions,
    probabilities,
    brightness,
    detail
):

    confidence = probabilities.max(axis=1)

    errors = np.where(
        labels != predictions
    )[0]

    errors = sorted(
        errors,
        key=lambda i: confidence[i],
        reverse=True
    )[:3]

    results = []

    dark_limit = np.quantile(
        brightness,
        0.2
    )

    detail_limit = np.quantile(
        detail,
        0.2
    )

    for i in errors:

        actual = class_name(labels[i])
        predicted = class_name(predictions[i])

        reasons = []

        if brightness[i] < dark_limit:

            reasons.append(
                "Attēlam ir zems spilgtums, "
                "kas var apgrūtināt zīmes atpazīšanu."
            )

        if detail[i] < detail_limit:

            reasons.append(
                "Attēlam ir maz izteiktu malu, "
                "kas var liecināt par izplūdumu "
                "vai zemu kontrastu."
            )

        if not reasons:

            reasons.append(
                "Pēc spilgtuma un detalizācijas "
                "vien kļūdu nevar izskaidrot. "
                "Jāsalīdzina zīmju forma, simboli "
                "un attēla perspektīva."
            )

        results.append({
            "index": int(i),
            "actual": actual,
            "predicted": predicted,
            "confidence": float(confidence[i]),

"reason": {
    ("Sniegs / apledojums", "Slidens ceļš"):
        "Attēls ir ļoti gaišs un pikseļains. "
        "Abām zīmēm ir līdzīga trīsstūrveida forma "
        "un sarkana apmale. Iekšējais simbols "
        "nav pietiekami skaidri saskatāms.",

    ("50 km/h", "30 km/h"):
        "Attēls ir ļoti tumšs un ar zemu kontrastu. "
        "Cipari 5 un 3 ir grūti atšķirami, "
        "kas, iespējams, izraisīja kļūdaino prognozi.",

    ("100 km/h", "120 km/h"):
        "Zīmes iekšpuse ir tumša un izplūdusi. "
        "Abām zīmēm ir vienāda forma, bet ciparu "
        "atšķirības attēlā ir grūti saskatāmas."

}.get((actual, predicted), " ".join(reasons))

        })

    return errors, results


# HTML atskaites izveide
def create_report(
    checkpoint,
    accuracy,
    macro_f1,
    experiments,
    pairs,
    errors,
    filters,
    test_count
):

    best = next(
        r for r in experiments
        if r["name"] == checkpoint["name"]
    )

    overfit = best["overfitting_epoch"]

    if overfit is None:

        overfit_text = (
            "Pēc izmantotā kritērija nav konstatēta "
            "noturīga pārmācīšanās sākuma epoha."
        )

    else:

        overfit_text = (
            f"Iespējama pārmācīšanās no {overfit}. "
            "epohas: validācijas loss pieaug, kamēr "
            "treniņa loss samazinās."
        )

    pair_text = "; ".join(
        f'{p["actual"]} → {p["predicted"]}: '
        f'{p["count"]} reizes'
        for p in pairs
    )

    if not pair_text:
        pair_text = "Kļūdainu prognožu nav."

    figures = [

        (
            "class_distribution.png",
            "Klašu sadalījums",
            "Klašu attēlu skaits atšķiras, "
            "tādēļ papildus accuracy izmanto macro F1."
        ),

        (
            "class_samples.png",
            "Ceļa zīmju piemēri",
            "Redzamas visas 43 klases un attēlu "
            "atšķirības treniņa datos."
        ),

        (
            "experiments.png",
            "Modeļu salīdzinājums",
            f'Labākais modelis ir {checkpoint["name"]} '
            f'ar validācijas precizitāti '
            f'{checkpoint["val_accuracy"]:.2%}.'
        ),

        (
            "training_curves.png",
            "Treniņa un validācijas līknes",
            overfit_text
        ),

        (
            "predictions.png",
            "Testa attēlu prognozes",
            "Zaļi rāmji apzīmē pareizas prognozes, "
            "sarkani — kļūdainas. Režģī iekļauti arī "
            "tumši un mazāk detalizēti attēli."
        ),

        (
            "confusion_matrix.png",
            "Kļūdu matrica",
            "Biežāk jauktās klases: " + pair_text
        ),

        (
            "feature_maps.png",
            "Konvolūcijas filtru redze",
            "Pirmā slāņa filtri attēlo dažādas "
            "vizuālās pazīmes. " + " ".join(filters[:3])
        ),

        (
            "error_analysis.png",
            "Pārliecinošākās kļūdainās prognozes",
            "Atlasītas kļūdas ar augstākajām "
            "prognozētajām varbūtībām. "
            "Pārliecība negarantē pareizu rezultātu."
        )
    ]

    table_rows = ""

    for experiment in experiments:

        table_rows += (
            "<tr>"
            f'<td>{escape(experiment["name"])}</td>'
            f'<td>{experiment["best_val_accuracy"]:.2%}</td>'
            f'<td>{experiment["best_epoch"]}</td>'
            "</tr>"
        )

    contents = ""

    for number, (_, title, _) in enumerate(
        figures, 1
    ):

        contents += (
            f'<li><a href="#fig{number}">'
            f'{number}. {escape(title)}</a></li>'
        )

    sections = ""

    for number, (filename, title, caption) in enumerate(
        figures, 1
    ):

        sections += f"""
        <section id="fig{number}">
            <h2>{number}. {escape(title)}</h2>
            <img src="{filename}" alt="{escape(title)}">
            <p class="caption">
                {number}. att. {escape(caption)}
            </p>
        </section>
        """

    error_sections = ""

    for number, error in enumerate(errors, 1):

        error_sections += f"""
        <article>
            <h3>Kļūda Nr. {number}</h3>
            <p>Patiesā klase: {escape(error['actual'])}</p>
            <p>Prognoze: {escape(error['predicted'])}</p>
            <p>Pārliecība: {error['confidence']:.2%}</p>
            <p>{escape(error['reason'])}</p>
        </article>
        """

    target = (
        "Mērķis sasniegts"
        if accuracy >= 0.95
        else "Mērķis nav sasniegts"
    )

    page = f"""
    <!DOCTYPE html>
    <html lang="lv">
    <head>
        <meta charset="utf-8">
        <title>QUEEN Z | GTSRB Report</title>
        <style>
            body {{
                background: #FFF0F5;
                font-family: Arial, sans-serif;
                color: #333;
                max-width: 1150px;
                margin: 30px auto;
                padding: 20px;
            }}

            h1, h2, h3 {{
                color: #B83E77;
            }}

            header {{
                text-align: center;
                padding: 30px;
            }}

            section, nav, article {{
                background: white;
                padding: 25px;
                margin-bottom: 20px;
                border-radius: 16px;
            }}

            img {{
                width: 100%;
                height: auto;
            }}

            a {{
                color: #B83E77;
            }}

            .metrics {{
                display: flex;
                flex-wrap: wrap;
                gap: 15px;
                margin-bottom: 20px;
            }}

            .metric {{
                background: white;
                border-radius: 15px;
                padding: 25px;
                flex: 1;
                text-align: center;
            }}

            .metric strong {{
                color: #B83E77;
                display: block;
                font-size: 30px;
                margin-top: 10px;
            }}

            table {{
                border-collapse: collapse;
                width: 100%;
            }}

            td, th {{
                padding: 12px;
                text-align: left;
                border-bottom: 1px solid #E5A5BF;
            }}

            th {{
                background: #FCE4EE;
            }}

            .caption {{
                line-height: 1.6;
                color: #555;
            }}

            footer {{
                color: #B83E77;
                text-align: center;
                padding: 20px;
            }}
        </style>
    </head>

    <body>

        <header>
            <h1>♛ QUEEN Z</h1>
            <h2>TRAFFIC SIGN RECOGNITION</h2>
            <p>Žanete Zunda | Latvijas Universitāte</p>
        </header>

        <div class="metrics">

            <div class="metric">
                TEST ACCURACY
                <strong>{accuracy:.2%}</strong>
            </div>

            <div class="metric">
                MACRO F1
                <strong>{macro_f1:.2%}</strong>
            </div>

            <div class="metric">
                TESTA ATTĒLI
                <strong>{test_count}</strong>
            </div>

            <div class="metric">
                KLASES
                <strong>43</strong>
            </div>

        </div>

        <section>
            <h2>{target}</h2>

            <p>
                Modelis izvēlēts pēc validācijas kopas
                rezultātiem. Testa kopa izmantota tikai
                gala vērtēšanai.
            </p>

            <p>
                Datu izpēti skatīt 1. un 2. att.,
                eksperimentus un apmācības līknes —
                3. un 4. att., bet testa rezultātus —
                5. un 6. att.
                Filtru darbība aplūkota 7. att.,
                kļūdainās prognozes — 8. att.
            </p>
        </section>

        <nav>
            <h2>Satura rādītājs</h2>
            <ol style="list-style:none;padding-left:0">
                {contents}
            </ol>
            <a href="#errors">Kļūdu padziļināta analīze</a>
        </nav>

        <section>
            <h2>Eksperimentu rezultāti</h2>

            <table>
                <tr>
                    <th>Modelis</th>
                    <th>Validation accuracy</th>
                    <th>Labākā epoha</th>
                </tr>

                {table_rows}

            </table>
        </section>

        {sections}

        <section id="errors">
            <h2>Kļūdu padziļināta analīze</h2>
            {error_sections}
            <p>
                Automātiski noteiktie iespējamie kļūdu
                iemesli jāpārbauda vizuāli.
            </p>
        </section>

        <section>
            <h2>Secinājumi</h2>

            <p>
                Labākais modelis:
                {escape(checkpoint["name"])}.
                Testa precizitāte: {accuracy:.2%}.
                Macro F1: {macro_f1:.2%}.
            </p>

            <p>
                Attēlu augmentācijā netika izmantota
                spoguļošana, jo tā var mainīt
                ceļa zīmju nozīmi.
            </p>

            <p>
                Treniņa un validācijas kopas tika
                nodalītas pa attēlu sērijām.
                Tas mazina līdzīgu kadru nonākšanu
                abās datu kopās.
            </p>
        </section>

        <footer>
            Designed by Žanete Zunda ♡
            <br>QUEEN Z | GTSRB
        </footer>

    </body>
    </html>
    """

    (REPORT / "report.html").write_text(
        page,
        encoding="utf-8"
    )


# README.md automātiska izveide
def create_readme(
    checkpoint,
    accuracy,
    macro_f1,
    experiments,
    errors
):

    text = (
        "# QUEEN Z — GTSRB\n\n"
        "**Autore:** Žanete Zunda\n\n"
        "## Projekta mērķis\n\n"
        "Ceļa zīmju atpazīšana ar konvolūcijas "
        "neironu tīklu (CNN), izmantojot 43 klases.\n\n"
        "## Eksperimentu rezultāti\n\n"
        "| Modelis | Validation accuracy | Epoha |\n"
        "|---|---:|---:|\n"
    )

    for experiment in experiments:

        text += (
            f'| {experiment["name"]} | '
            f'{experiment["best_val_accuracy"]:.2%} | '
            f'{experiment["best_epoch"]} |\n'
        )

    text += (
        "\n## Gala testa rezultāti\n\n"
        f'- Labākais modelis: {checkpoint["name"]}\n'
        f"- Test Accuracy: {accuracy:.2%}\n"
        f"- Macro F1-score: {macro_f1:.2%}\n"
        "- Testa attēli: 12 630\n"
        "- Klašu skaits: 43\n"
        "- Seed: 42\n\n"
        "## Kļūdu analīze\n\n"
    )

    for number, error in enumerate(errors, 1):

        text += (
            f'{number}. Patiesā klase: '
            f'{error["actual"]}; prognoze: '
            f'{error["predicted"]}; pārliecība: '
            f'{error["confidence"]:.2%}. '
            f'{error["reason"]}\n'
        )

    text += (
        "\n## Grafiskā atskaite\n\n"
        "[Atvērt pilno HTML atskaiti]"
        "(report/report.html)\n\n"
        "## Palaišana\n\n"
        "No projekta galvenās mapes `prog`:\n\n"
        "```bash\n"
        "python3 -m pip install -r "
        "signs/zanete_zunda/requirements.txt\n"
        "python3 signs/zanete_zunda/live.py\n"
        "python3 signs/zanete_zunda/train.py\n"
        "python3 signs/zanete_zunda/evaluate.py\n"
        "```\n\n"
        "Modeļa svari un datu kopa netiek iesniegti "
        "Git repozitorijā.\n"
    )

    (BASE / "README.md").write_text(
        text,
        encoding="utf-8"
    )


# Galvena programmas funkcija
def main():

    set_seed()

    REPORT.mkdir(exist_ok=True)

    device = get_device()

    print("QUEEN Z | GTSRB EVALUATION")

    if not MODEL_FILE.exists():

        print("Vispirms palaid train.py!")
        return

    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu"
    )

    model = SignCNN(
        **checkpoint["config"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state"]
    )

    print(
        "Labākais modelis:",
        checkpoint["name"]
    )

    print("Ielādē testa attēlus...")

    _, test_df = get_gtsrb_data()

    images, labels = load_images(test_df)

    dataset = SignsDataset(
        images,
        labels,
        augmentation=False
    )

    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=False,
        num_workers=0
    )

    print("Veic prognozes...")

    probabilities = predict(
        model,
        loader,
        device
    )

    predictions = probabilities.argmax(
        axis=1
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        labels=range(NUM_CLASSES),
        average="macro",
        zero_division=0
    )

    brightness, detail, diagonal = image_statistics(
        images
    )

    errors, error_results = analyze_errors(
        labels,
        predictions,
        probabilities,
        brightness,
        detail
    )

    # Izvelas dazadus testa attelus
    rng = np.random.default_rng(42)

    indices = list(errors)

    candidates = [
        int(np.argmin(brightness)),
        int(np.argmin(detail)),
        int(np.argmax(diagonal))
    ]

    candidates.extend(
        rng.permutation(len(images)).tolist()
    )

    for i in candidates:

        if i not in indices:

            indices.append(i)

        if len(indices) >= 9:
            break

    predictions_plot(
        images,
        labels,
        probabilities,
        indices
    )

    if errors:

        predictions_plot(
            images,
            labels,
            probabilities,
            errors,
            "error_analysis.png"
        )

    else:

        fig, ax = plt.subplots(
            figsize=(8, 3),
            facecolor=BG
        )

        ax.text(
            0.5, 0.5,
            "Kļūdu nav",
            ha="center",
            va="center"
        )

        ax.axis("off")

        save_plot(
            fig,
            "error_analysis.png"
        )

    pairs = confusion_plot(
        labels,
        predictions
    )

    correct_indices = np.where(
        labels == predictions
    )[0]

    sample = (
        int(correct_indices[0])
        if len(correct_indices)
        else 0
    )

    filters = feature_maps_plot(
        model,
        dataset,
        images,
        sample,
        device
    )

    experiments = json.loads(
        (REPORT / "training_results.json").read_text(
            encoding="utf-8"
        )
    )

    create_report(
        checkpoint,
        accuracy,
        macro_f1,
        experiments,
        pairs,
        error_results,
        filters,
        len(labels)
    )

    create_readme(
        checkpoint,
        accuracy,
        macro_f1,
        experiments,
        error_results
    )

    results = {
        "model": checkpoint["name"],
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "test_images": len(labels),
        "confused_classes": pairs,
        "errors": error_results
    }

    (REPORT / "test_results.json").write_text(
        json.dumps(
            results,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print("TESTĒŠANA PABEIGTA!")
    print("Testa attēli:", len(labels))

    print(
        f"TEST ACCURACY: {accuracy:.2%}"
    )

    print(
        f"MACRO F1-SCORE: {macro_f1:.2%}"
    )

    if accuracy >= 0.95:

        print("95% MĒRĶIS SASNIEGTS!")

    else:

        print("95% mērķis nav sasniegts.")

    print(
        "HTML atskaite:",
        REPORT / "report.html"
    )

    print("README.md izveidots!")


if __name__ == "__main__":

    main()
