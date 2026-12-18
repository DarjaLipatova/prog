import html
import random
import re
import sys

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    ConfusionMatrixDisplay
)
from sklearn.naive_bayes import MultinomialNB


# ==========================================
# IMDB SENTIMENT ANALYSIS
# Raivo Nerets
# ==========================================

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent))

from load_data import get_imdb_data


# ==========================================
# 1. TEKSTA ATTIRISANA
# ==========================================

def clean(text):

    text = html.unescape(text)

    # Iznem HTML tagus

    text = re.sub(
        r"<[^>]*>",
        " ",
        text
    )

    # Mazie burti un lieko atstarpju iznemsana

    return " ".join(
        text.lower().split()
    )


# ==========================================
# 2. DATU IELADE UN MODELU APMACIBA
# ==========================================

def train():

    print("=" * 60)
    print("IMDB SENTIMENT ANALYSIS")
    print("Raivo Nerets")
    print("=" * 60)

    train_text, y, test_text, truth = get_imdb_data()

    print("Trenina atsauksmes:", len(train_text))
    print("Testa atsauksmes:", len(test_text))

    # Nejaušu atsauksmju izpete

    print("\nDATU PARAUGI")
    print("-" * 60)

    for i in random.Random(42).sample(
        range(len(y)), 4
    ):

        print("\nKlase:", y[i])

        print(
            "Originals:",
            train_text[i][:180]
        )

        print(
            "Attirits:",
            clean(train_text[i])[:180]
        )

    print("\nAttira tekstus...")

    train_text = list(map(clean, train_text))
    test_text = list(map(clean, test_text))

    scores = {}

    # ======================================
    # 3. EKSPERIMENTU KONFIGURACIJAS
    # ======================================

    # Nosaukums, vardnicas izmers,
    # minimalais biezums, stopvardi, n-grammas

    configs = [
        ("Bāze", 5000, 1, None, 1),
        ("50k", 50000, 2, None, 1),
        ("Stop", 50000, 2, "english", 1),
        ("Bigrammas", 50000, 2, None, 2),
        ("Fināls", 300000, 2, None, 2)
    ]

    for name, limit, minimum, stop, n in configs:

        print("\n" + "=" * 60)

        print(
            "Apmaca modeli:",
            name,
            flush=True
        )

        # Teksta parversana skaitlos

        vec = TfidfVectorizer(
            max_features=limit,
            min_df=minimum,
            stop_words=stop,
            ngram_range=(1, n),
            sublinear_tf=True
        )

        # Vardnicu apgust tikai no trenina datiem

        X = vec.fit_transform(train_text)

        T = vec.transform(test_text)

        # Logistic Regression

        models = {
            name: LogisticRegression(
                C=4,
                max_iter=500,
                solver="liblinear"
            )
        }

        # Papildu Naive Bayes eksperiments

        if name == "50k":

            models["NB"] = MultinomialNB(
                alpha=0.1
            )

        # Modelu apmaciba un novertesana

        for label, model in models.items():

            model.fit(X, y)

            pred = model.predict(T)

            accuracy = accuracy_score(
                truth,
                pred
            )

            f1 = f1_score(
                truth,
                pred
            )

            scores[label] = (
                accuracy,
                f1
            )

            print("Modelis:", label)

            print(
                f"Accuracy: {accuracy:.2%}"
            )

            print(
                f"F1-score: {f1:.2%}",
                flush=True
            )

    # ======================================
    # 4. KOPIGIE REZULTATI
    # ======================================

    print("\n" + "=" * 60)

    print("EKSPERIMENTU REZULTATI")

    print("=" * 60)

    for name, (accuracy, f1) in scores.items():

        print(
            f"{name:15} "
            f"Accuracy: {accuracy:.2%}  "
            f"F1: {f1:.2%}"
        )

    # ======================================
    # 5. KLUDU ANALIZE
    # ======================================

    prob = model.predict_proba(T).max(axis=1)

    wrong = np.flatnonzero(
        pred != np.array(truth)
    )

    print("\nKludainas prognozes:", len(wrong))

    print(
        "Pareizas prognozes:",
        len(truth) - len(wrong)
    )

    errors = []

    # Tris kludas ar lielako parliecibu

    for i in wrong[
        np.argsort(-prob[wrong])[:3]
    ]:

        row = T.getrow(i)

        # Katras pazimes ietekme uz rezultatu

        impact = (
            row.data
            * model.coef_[0, row.indices]
        )

        top = np.argsort(
            -abs(impact)
        )[:10]

        words = vec.get_feature_names_out()[
            row.indices[top]
        ]

        important = list(
            zip(
                words.tolist(),
                impact[top].round(3).tolist()
            )
        )

        error = (
            f"Patiesā klase: {truth[i]}\n"
            f"Prognoze: {pred[i]}\n"
            f"Pārliecība: {prob[i]:.2%}\n\n"
            f"Atsauksme:\n{test_text[i]}\n\n"
            f"Ietekmīgākie vārdi:\n{important}"
        )

        errors.append(error)

    print("\nTRIS LIELAKAS KLUDAS")

    print("\n\n".join(errors))

    # Saglaba kludas lokalai izpetei

    (HERE / "kludas.txt").write_text(
        "\n\n".join(errors),
        encoding="utf-8"
    )

    # Izveido grafisko atskaiti

    report(
        scores,
        truth,
        pred,
        vec,
        model,
        prob
    )

    return vec, model


# ==========================================
# 6. GRAFISKA ATSKAITE
# ==========================================

def report(scores, truth, pred, vec, model, prob):

    print("\nVeido grafisko atskaiti...")

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 11),
        layout="constrained"
    )

    fig.suptitle(
        "IMDB | Raivo Nerets • 25 000 testa atsauksmes",
        fontsize=18
    )

    a, b, c, d = axes.flat

    # ======================================
    # 7. MODELU SALIDZINAJUMS
    # ======================================

    x = np.arange(len(scores))

    acc, f1 = np.array(
        list(scores.values())
    ).T * 100

    bars = a.bar(
        x - 0.18,
        acc,
        0.36,
        label="Accuracy",
        color="#28548a"
    )

    a.bar(
        x + 0.18,
        f1,
        0.36,
        label="F1",
        color="#22a699"
    )

    a.bar_label(
        bars,
        fmt="%.2f"
    )

    a.set_xticks(
        x,
        list(scores)
    )

    a.set_ylim(0, 100)

    a.set_title(
        "Eksperimentu rezultāti (%)"
    )

    a.legend(loc="lower right")

    # ======================================
    # 8. KLUDU MATRICA
    # ======================================

    ConfusionMatrixDisplay.from_predictions(
        truth,
        pred,
        display_labels=[
            "Negatīva",
            "Pozitīva"
        ],
        cmap="Blues",
        ax=b,
        colorbar=False,
        values_format="d"
    )

    b.set(
        title="Fināla modeļa kļūdu matrica",
        xlabel="Prognoze",
        ylabel="Patiesā klase"
    )

    # ======================================
    # 9. TOP 15 POZITIVAS UN NEGATIVAS
    # PAZIMES
    # ======================================

    weights = model.coef_[0]

    order = weights.argsort()

    ids = np.r_[
        order[:15],
        order[-15:]
    ]

    c.barh(
        vec.get_feature_names_out()[ids],
        weights[ids],
        color=(
            ["#ce3546"] * 15
            + ["#13845e"] * 15
        )
    )

    c.axvline(
        0,
        color="black",
        lw=0.7
    )

    c.tick_params(
        axis="y",
        labelsize=9
    )

    c.set_title(
        "15 negatīvākie un 15 pozitīvākie svari"
    )

    # ======================================
    # 10. PARLIECIBAS HISTOGRAMMA
    # ======================================

    correct = pred == np.array(truth)

    d.hist(
        [
            prob[correct],
            prob[~correct]
        ],
        bins=20,
        range=(0.5, 1),
        label=[
            "Pareizi",
            "Kļūdaini"
        ],
        color=[
            "#28548a",
            "#ce3546"
        ]
    )

    d.set(
        title="Modeļa pārliecība",
        xlabel="Izvēlētās klases varbūtība",
        ylabel="Atsauksmju skaits"
    )

    d.legend()

    # Saglaba visus grafikus viena attela

    fig.savefig(
        HERE / "atskaite.png",
        dpi=150
    )

    plt.close(fig)

    print(
        "Atskaite saglabata:",
        HERE / "atskaite.png"
    )


# ==========================================
# 11. INTERAKTIVA ATSAUKSMJU PARBAUDE
# ==========================================

if __name__ == "__main__":

    vec, model = train()

    print("\n" + "=" * 60)

    print("MODELIS IR GATAVS!")

    print("Ievadi atsauksmi anglu valoda.")

    print("Tuks Enter - iziet no programmas.")

    print("=" * 60)

    while True:

        text = clean(
            input("\nYour movie review: ")
        )

        if not text:
            break

        row = vec.transform([text])

        if not row.nnz:

            print("Nav atpazitu vardu.")

            continue

        p = model.predict_proba(row)[0]

        result = [
            "Negativa",
            "Pozitiva"
        ][int(p.argmax())]

        print("-" * 40)

        print("Prognoze:", result)

        print(
            f"Parlieciba: {p.max():.2%}"
        )

        print(
            f"Pozitiva: {p[1]:.2%}"
        )

        print(
            f"Negativa: {p[0]:.2%}"
        )

        print("-" * 40)