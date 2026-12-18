"""Testa novērtējums un visu GTSRB atskaites attēlu/HTML izveide."""
import html
import json
import random
import sys
import csv
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "signs"))
from load_data import CLASS_NAMES, DATA_DIR, get_gtsrb_data
from model import IMAGE_SIZE, MEAN, STD, RoadSignDataset, build_model

HERE = Path(__file__).resolve().parent
REPORT = HERE / "report"
SEED, BATCH = 42, 128
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def figure_class_counts(train_rows):
    counts = train_rows["ClassId"].value_counts().reindex(range(43), fill_value=0)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.bar(range(43), counts.values, color="#287c8e")
    ax.set(title="Treniņa attēlu skaits katrā klasē", xlabel="Klases ID", ylabel="Attēlu skaits")
    ax.set_xticks(range(43)); ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout(); fig.savefig(REPORT / "class_distribution.png", dpi=160); plt.close(fig)
    return int(counts.min()), int(counts.max())


def figure_training_curves(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    best_epoch = int(history.get("best_epoch", 0))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_loss"], marker="o", label="Treniņš")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="Validācija")
    axes[0].set(title="Loss", xlabel="Epoha", ylabel="Cross-entropy loss")
    axes[0].legend()
    axes[1].plot(epochs, history["train_accuracy"], marker="o", label="Treniņš")
    axes[1].plot(epochs, history["val_accuracy"], marker="o", label="Validācija")
    if best_epoch:
        axes[1].axvline(best_epoch, color="#555", linestyle="--",
                        label=f"Labākā epoha: {best_epoch}")
    axes[1].set(title="Accuracy", xlabel="Epoha", ylabel="Precizitāte", ylim=(0, 1))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(REPORT / "training_curves.png", dpi=160)
    plt.close(fig)


def figure_class_examples(train_rows):
    fig, axes = plt.subplots(6, 8, figsize=(15, 11))
    for class_id, ax in enumerate(axes.flat[:43]):
        row = train_rows.loc[train_rows["ClassId"] == class_id].iloc[0]
        with Image.open(DATA_DIR / row["Path"]) as source:
            ax.imshow(source.convert("RGB"))
        ax.set_title(f"{class_id}: {CLASS_NAMES[class_id]}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.flat[43:]:
        ax.axis("off")
    fig.suptitle("Pa vienam piemēram no katras GTSRB klases")
    fig.tight_layout(); fig.savefig(REPORT / "class_examples.png", dpi=150); plt.close(fig)


def choose_grid_rows(test_rows, truth, predicted, confidence):
    rng = np.random.default_rng(SEED)
    errors = [i for i in np.argsort(confidence)[::-1] if predicted[i] != truth[i]][:3]
    correct = [i for i in range(len(truth)) if predicted[i] == truth[i]]
    # Zemāka pārliecība starp pareizajiem minējumiem dod daudzveidīgākus piemērus.
    uncertain = [i for i in sorted(correct, key=lambda n: confidence[n]) if i not in errors][:3]
    used = set(errors + uncertain)
    remainder = [i for i in correct if i not in used]
    extra = rng.choice(remainder, size=min(9 - len(used), len(remainder)), replace=False).tolist()
    return errors + uncertain + extra


def make_prediction_grid(test_rows, truth, predicted, probabilities):
    confidence = probabilities.max(axis=1)
    selected = choose_grid_rows(test_rows, truth, predicted, confidence)
    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    for ax, index in zip(axes.flat, selected):
        row = test_rows.iloc[index]
        with Image.open(DATA_DIR / row["Path"]) as source:
            ax.imshow(source.convert("RGB"))
        actual, guess = int(truth[index]), int(predicted[index])
        color = "#18823b" if actual == guess else "#cf3030"
        second = np.argsort(probabilities[index])[-2]
        actual_name = textwrap.fill(CLASS_NAMES[actual], width=19)
        guess_name = textwrap.fill(CLASS_NAMES[guess], width=19)
        second_name = textwrap.fill(CLASS_NAMES[second], width=19)
        ax.set_title(f"Patiesība: {actual_name}\nMinējums: {guess_name}\n"
                     f"{confidence[index]:.1%}; nākamais: {second_name} "
                     f"{probabilities[index, second]:.1%}",
                     fontsize=7, color=color, pad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(color); spine.set_linewidth(3)
    for ax in axes.flat[len(selected):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(REPORT / "prediction_grid.png", dpi=150); plt.close(fig)


def make_confusion_matrix(truth, predicted):
    matrix = confusion_matrix(truth, predicted, labels=range(43))
    fig, ax = plt.subplots(figsize=(13, 11))
    heat = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.set_title("Testa kopas kļūdu matrica")
    ax.set_xlabel("Modeļa prognozētā klase"); ax.set_ylabel("Patiesā klase")
    ax.set_xticks(range(43)); ax.set_yticks(range(43))
    ax.tick_params(axis="x", labelsize=6, rotation=90)
    ax.tick_params(axis="y", labelsize=6)
    fig.colorbar(heat, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(REPORT / "confusion_matrix.png", dpi=160); plt.close(fig)
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    pairs = []
    for _ in range(5):
        true_id, guess_id = np.unravel_index(np.argmax(off_diagonal), off_diagonal.shape)
        count = int(off_diagonal[true_id, guess_id])
        if count == 0:
            break
        pairs.append((true_id, guess_id, count))
        off_diagonal[true_id, guess_id] = 0
    return matrix, pairs


def make_feature_maps(model, test_rows, dataset, device):
    row_index = 0
    tensor, _ = dataset[row_index]
    row = test_rows.iloc[row_index]
    with Image.open(DATA_DIR / row["Path"]) as source:
        image = source.convert("RGB")
        if model.checkpoint_roi:
            width, height = image.size
            x1 = max(0, min(width - 1, int(row["Roi.X1"])))
            y1 = max(0, min(height - 1, int(row["Roi.Y1"])))
            x2 = max(x1 + 1, min(width, int(row["Roi.X2"]) + 1))
            y2 = max(y1 + 1, min(height, int(row["Roi.Y2"]) + 1))
            image = image.crop((x1, y1, x2, y2))
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    with torch.no_grad():
        activations = model.first_conv(tensor.unsqueeze(0).to(device))[0].cpu().numpy()
    fig, axes = plt.subplots(3, 3, figsize=(10, 7))
    axes[0, 0].imshow(image)
    axes[0, 0].set_title(f"Ievade: {CLASS_NAMES[int(row['ClassId'])]}")
    axes[0, 0].axis("off")
    for channel, ax in enumerate(axes.flat[1:]):
        ax.imshow(activations[channel], cmap="gray")
        ax.set_title(f"Filtrs {channel + 1}")
        ax.axis("off")
    fig.suptitle("Pirmā konvolūcijas slāņa atbildes")
    fig.tight_layout(); fig.savefig(REPORT / "feature_maps.png", dpi=150); plt.close(fig)


def explain_error(actual, guess):
    speed_classes = set(range(9))
    if actual in speed_classes and guess in speed_classes:
        return ("Abas ir apaļas ātruma ierobežojuma zīmes; attēls ir tumšs vai izplūdis, "
                "tāpēc mazais centrālais cipars ir grūti salasāms.")
    if {actual, guess} == {18, 26}:
        return ("Abas ir brīdinājuma trijstūra zīmes ar centrālu simbolu; šajā attēlā "
                "simbola kontūras un gaismas punkti ir viegli sajaucami.")
    return ("Šo klašu zīmēm ir līdzīgs ārējais siluets; mazais centrālais simbols vai "
            "attēla kvalitāte, visticamāk, noteica prognozes sajaukumu.")


def write_report(metrics, pairs, error_rows, history, results, min_count, max_count):
    accuracy, macro_f1 = metrics
    pair_summary = "; ".join(
        f"{CLASS_NAMES[a]} → {CLASS_NAMES[b]} ({n})" for a, b, n in pairs
    ) or "Nav kļūdainu klašu pāru."
    best_val = max(history["val_accuracy"])
    overfit_epoch = None
    for i in range(1, len(history["val_loss"])):
        if history["val_loss"][i] > min(history["val_loss"][:i + 1]) and \
                history["train_loss"][i] < history["train_loss"][i - 1]:
            overfit_epoch = i + 1
            break
    overfit = (f"Pirmā pazīme parādās ap {overfit_epoch}. epohu: treniņa loss turpina krist, "
               "bet validācijas loss ir virs iepriekšējā minimuma." if overfit_epoch else
               "Šajās epohās vienlaicīgu treniņa loss kritumu un validācijas loss kāpumu nenovēroja.")

    descriptions = [
        ("Klašu sadalījums", "class_distribution.png",
         f"Klasēs ir no {min_count} līdz {max_count} treniņa attēliem, tādēļ kopējais accuracy "
         "var slēpt vājāku sniegumu retākajās klasēs."),
        ("Piemēri no visām klasēm", "class_examples.png",
         "Attēlā redzams viens treniņa piemērs no katras no 43 klasēm; daļai zīmju atšķiras tikai skaitlis vai simbols."),
        ("Treniņa līknes", "training_curves.png",
         f"Labākais validācijas accuracy bija {best_val:.1%}. {overfit}"),
        ("Testa attēlu prognozes", "prediction_grid.png",
         "Zaļais rāmis nozīmē pareizu, sarkanais — kļūdainu prognozi; virsrakstā redzama arī otrā ticamākā klase."),
        ("Kļūdu matrica", "confusion_matrix.png",
         f"Biežākie sajaukumi ir {pair_summary}. Līdzīgas zīmju formas un mazas ciparu atšķirības var būt grūti atšķirt."),
        ("Pirmā slāņa filtri", "feature_maps.png",
         "Feature maps rāda pirmā konvolūcijas slāņa lokālās atbildes; redzamas malas un kontrasta robežas, kas tālākajos slāņos tiek apvienotas."),
    ]
    toc = "\n".join(f'<li><a href="#figure-{n}">{html.escape(title)}</a></li>'
                    for n, (title, _, _) in enumerate(descriptions, start=1))
    sections = []
    for n, (title, filename, note) in enumerate(descriptions, start=1):
        sections.append(f'<section id="figure-{n}"><h2>{n}. att. {html.escape(title)}</h2>'
                        f'<img src="{filename}" alt="{html.escape(title)}">'
                        f'<p>{html.escape(note)}</p></section>')
    error_html = "".join(
        f"<li>Patiesā klase: {html.escape(CLASS_NAMES[actual])}; modelis paredzēja "
        f"{html.escape(CLASS_NAMES[guess])} ar {prob:.1%} pārliecību. "
        f"Attēls: <code>{html.escape(path)}</code>. "
        f"{html.escape(explain_error(actual, guess))}</li>"
        for actual, guess, prob, path in error_rows
    ) or "<li>Testa kopā kļūdainu prognožu nebija.</li>"
    experiment_html = "".join(
        f"<tr><td>{html.escape(str(row['experiment']))}</td>"
        f"<td>{float(row['val_accuracy']):.2%}</td>"
        f"<td>{float(row['val_macro_f1']):.4f}</td>"
        f"<td>{int(row['best_epoch'])}</td></tr>" for row in results)
    page = f'''<!doctype html>
<html lang="lv"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GTSRB ceļa zīmju atpazīšana — Enia</title>
<style>body{{font:16px/1.55 Arial,sans-serif;max-width:1120px;margin:2rem auto;padding:0 1rem;color:#20242a}}
img{{display:block;max-width:100%;height:auto;border:1px solid #ccd2d8}}section{{margin:2.5rem 0}}
table{{border-collapse:collapse}}td,th{{border:1px solid #b9c1c8;padding:.45rem .7rem;text-align:left}}</style>
</head><body><h1>Ceļa zīmju klasifikācija ar CNN</h1>
<p>GTSRB datu kopa, 43 klases. Modelis izvēlēts pēc sērijās sadalītas validācijas kopas; testa kopa izmantota tikai gala novērtējumam.</p>
<h2>Gala rezultāti</h2><p>Testa accuracy: <strong>{accuracy:.2%}</strong>; macro F1: <strong>{macro_f1:.4f}</strong>.</p>
<h2>Saturs</h2><ol>{toc}</ol>{''.join(sections)}
<h2>Trīs pārliecinātākās kļūdas</h2><ol>{error_html}</ol>
<h2>Eksperimentu salīdzinājums (validācija)</h2><table><thead><tr><th>Variants</th><th>Accuracy</th><th>Macro F1</th><th>Labākā epoha</th></tr></thead><tbody>{experiment_html}</tbody></table>
<p>Nelīdzsvarotām klasēm macro F1 papildina accuracy, jo katras klases F1 tiek ņemts vērā vienādi.</p>
</body></html>'''
    (REPORT / "report.html").write_text(page, encoding="utf-8")


def write_readme(metrics, results, errors):
    accuracy, macro_f1 = metrics
    lines = [
        "# Enia — GTSRB ceļa zīmju atpazīšana", "",
        "Uzdevuma prasības: [signs/RULES.md](../RULES.md).", "",
        "## Rezultāti testa kopā", "",
        f"- Accuracy: **{accuracy:.2%}**",
        f"- Macro F1: **{macro_f1:.4f}**", "",
        "## Eksperimenti (validācijas kopa)", "",
        "| Variants | Labākā epoha | Validation accuracy | Validation macro F1 |",
        "|---|---:|---:|---:|",
    ]
    for row in results:
        lines.append(f"| {row['experiment']} | {int(row['best_epoch'])} | "
                     f"{float(row['val_accuracy']):.2%} | {float(row['val_macro_f1']):.4f} |")
    lines += ["", "Varianti salīdzina bāzes modeli, `Roi` izgriešanu, augmentāciju, "
              "BatchNorm/Dropout, klašu līdzsvarošanu un telpisku klasifikācijas galvu.", "",
              "## Pārliecinātākās kļūdas", ""]
    if errors:
        for actual, guess, confidence, path in errors:
            lines.append(f"- Patiesība **{CLASS_NAMES[actual]}**, prognoze "
                         f"**{CLASS_NAMES[guess]}** ({confidence:.1%}); `{path}`. "
                         + explain_error(actual, guess))
    else:
        lines.append("Testa kopā kļūdainu prognožu nebija.")
    lines += ["", "## Atskaites grafiki", "",
              "[Atvērt pilno HTML atskaiti](report/report.html).", "",
              "## Palaišana", "", "```powershell",
              "python signs/Enia/live.py", "python signs/Enia/train.py",
              "python signs/Enia/evaluate.py", "```", ""]
    (HERE / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    REPORT.mkdir(parents=True, exist_ok=True)
    if not (HERE / "best_model.pt").is_file():
        raise FileNotFoundError("Trūkst best_model.pt. Vispirms palaid python signs/Enia/train.py")
    if not (HERE / "experiments.csv").is_file():
        raise FileNotFoundError("Trūkst experiments.csv. Vispirms palaid train.py līdz beigām.")
    train_rows, test_rows = get_gtsrb_data()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(HERE / "best_model.pt", map_location="cpu")
    config = checkpoint["config"]
    model = build_model(config)
    model.load_state_dict(checkpoint["state_dict"])
    model.checkpoint_roi = config["roi"]
    model.to(device).eval()
    test_set = RoadSignDataset(test_rows, DATA_DIR, roi=config["roi"], augment=False)
    test_loader = DataLoader(test_set, batch_size=BATCH, shuffle=False, num_workers=0)
    truth, predictions, probabilities = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            probs = torch.softmax(model(images.to(device)), dim=1).cpu().numpy()
            probabilities.extend(probs)
            predictions.extend(probs.argmax(axis=1).tolist())
            truth.extend(labels.tolist())
    truth = np.asarray(truth); predictions = np.asarray(predictions)
    probabilities = np.asarray(probabilities)
    accuracy = accuracy_score(truth, predictions)
    macro_f1 = f1_score(truth, predictions, average="macro", zero_division=0)
    print(f"Testa accuracy={accuracy:.2%}; macro F1={macro_f1:.4f}")

    min_count, max_count = figure_class_counts(train_rows)
    history = None
    # Izvēlētā modeļa vēsture vajadzīga līkņu attēlam un atskaites secinājumam.
    # Tā tiek nolasīta no checkpoint nosaukuma, jo katram eksperimentam ir sava vēsture.
    checkpoint_name = checkpoint["config"]["name"]
    history = json.loads((HERE / f"{checkpoint_name}_history.json").read_text(encoding="utf-8"))
    figure_training_curves(history)
    figure_class_examples(train_rows)
    make_prediction_grid(test_rows, truth, predictions, probabilities)
    matrix, pairs = make_confusion_matrix(truth, predictions)
    make_feature_maps(model, test_rows, test_set, device)
    confidence = probabilities.max(axis=1)
    wrong = [i for i in np.argsort(confidence)[::-1] if predictions[i] != truth[i]][:3]
    error_rows = [(int(truth[i]), int(predictions[i]), float(confidence[i]),
                   str(test_rows.iloc[i]["Path"])) for i in wrong]
    report = classification_report(truth, predictions, labels=range(43),
                                   target_names=CLASS_NAMES, zero_division=0)
    (REPORT / "classification_report.txt").write_text(report, encoding="utf-8")
    pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        REPORT / "confusion_matrix.csv", encoding="utf-8-sig")
    with (HERE / "experiments.csv").open(encoding="utf-8", newline="") as handle:
        results = list(csv.DictReader(handle))
    write_report((accuracy, macro_f1), pairs, error_rows, history, results,
                 min_count, max_count)
    write_readme((accuracy, macro_f1), results, error_rows)
    print("Atskaite un attēli saglabāti:", REPORT / "report.html")


if __name__ == "__main__":
    main()
