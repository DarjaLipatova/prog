
# IMDb Sentiment Analysis
# Autore: Zanete Zunda

import sys
import re
import html
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc
)

# Failu atrasanas vieta
BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"
MODEL_FILE = BASE / "model.joblib"

# Atrod pasniedzeja datu ielades failu
for parent in BASE.parents:
    candidate = parent / "imdb"

    if (candidate / "load_data.py").exists():
        sys.path.insert(0, str(candidate))
        break
else:
    raise FileNotFoundError("Nav atrasts imdb/load_data.py")

from load_data import get_imdb_data

PINK = "#D85A94"
DARK = "#B83E77"
BG = "#FFF0F5"
GREEN = "#43A66B"
RED = "#D95365"


# Teksta attirisana
def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Modela izveide
def create_model(
    ngrams=(1, 1),
    features=20000,
    min_df=1,
    stop_words=None,
    algorithm="LR",
    c=1.0
):

    vectorizer = TfidfVectorizer(
        ngram_range=ngrams,
        max_features=features,
        min_df=min_df,
        stop_words=stop_words,
        sublinear_tf=True
    )

    if algorithm == "NB":
        classifier = MultinomialNB(alpha=0.5)
    else:
        classifier = LogisticRegression(
            C=c,
            max_iter=1000,
            random_state=42
        )

    return Pipeline([
        ("tfidf", vectorizer),
        ("classifier", classifier)
    ])


# Diagrammu saglabasana
def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(
        REPORTS / filename,
        dpi=180,
        bbox_inches="tight",
        facecolor=BG
    )
    plt.close(fig)


# Eksperimentu salidzinajums
def experiment_plot(results):

    fig, ax = plt.subplots(
        figsize=(12, 6),
        facecolor=BG
    )

    ax.set_facecolor(BG)

    x = np.arange(len(results))

    ax.bar(
        x - 0.18,
        results["Accuracy"] * 100,
        width=0.36,
        color=PINK,
        label="Accuracy"
    )

    ax.bar(
        x + 0.18,
        results["F1"] * 100,
        width=0.36,
        color=DARK,
        label="F1-score"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        results["Model"],
        rotation=25,
        ha="right"
    )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Rezultats (%)")
    ax.set_title("IMDb modelu salidzinajums")
    ax.legend()

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.1f",
            fontsize=8
        )

    save_plot(fig, "experiments.png")


# Top 15 pozitivie un negativie vardi
def feature_plot(model):

    words = model.named_steps[
        "tfidf"
    ].get_feature_names_out()

    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "coef_"):
        weights = classifier.coef_[0]
    else:
        weights = (
            classifier.feature_log_prob_[1]
            - classifier.feature_log_prob_[0]
        )

    negative = np.argsort(weights)[:15]
    positive = np.argsort(weights)[-15:]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 8),
        facecolor=BG
    )

    axes[0].barh(
        words[negative],
        weights[negative],
        color=RED
    )

    axes[0].set_title("Negativie vardi")

    axes[1].barh(
        words[positive],
        weights[positive],
        color=GREEN
    )

    axes[1].set_title("Pozitivie vardi")

    for ax in axes:
        ax.set_facecolor(BG)
        ax.axvline(0, color="gray")
        ax.set_xlabel("Modela svars")

    fig.suptitle(
        "TOP 15 sentimenta pazimes",
        fontsize=18
    )

    save_plot(fig, "feature_importance.png")


# Kludu matrica
def matrix_plot(labels, predictions):

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(
        figsize=(7, 6),
        facecolor=BG
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="RdPu",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=ax
    )

    ax.set_xlabel("Prognozetais sentiments")
    ax.set_ylabel("Patiesais sentiments")
    ax.set_title("Confusion Matrix")

    save_plot(fig, "confusion_matrix.png")


# Parliecibas histogramma
def confidence_plot(labels, predictions, probabilities):

    confidence = probabilities.max(axis=1)
    correct = labels == predictions

    fig, ax = plt.subplots(
        figsize=(10, 6),
        facecolor=BG
    )

    ax.set_facecolor(BG)

    ax.hist(
        confidence[correct],
        bins=25,
        color=GREEN,
        alpha=0.65,
        label="Pareizas prognozes"
    )

    ax.hist(
        confidence[~correct],
        bins=25,
        color=RED,
        alpha=0.65,
        label="Kludainas prognozes"
    )

    ax.set_xlabel("Modela parlieciba")
    ax.set_ylabel("Atsauksmju skaits")
    ax.set_title("Confidence Histogram")
    ax.legend()

    save_plot(fig, "confidence.png")


# ROC likne
def roc_plot(labels, probabilities):

    fpr, tpr, _ = roc_curve(
        labels,
        probabilities[:, 1]
    )

    score = auc(fpr, tpr)

    fig, ax = plt.subplots(
        figsize=(7, 6),
        facecolor=BG
    )

    ax.set_facecolor(BG)

    ax.plot(
        fpr,
        tpr,
        color=DARK,
        linewidth=3,
        label=f"AUC = {score:.4f}"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()

    save_plot(fig, "roc_curve.png")


# Tris parliecinosakas kludas
def error_analysis(
    texts,
    labels,
    predictions,
    probabilities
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

    with open(
        REPORTS / "error_analysis.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "IMDB - KLUDU ANALIZE\n"
            "Autore: Zanete Zunda\n\n"
        )

        for number, i in enumerate(errors, 1):

            file.write(
                f"PIEMERS {number}\n"
                f"Patiesais: {labels[i]}\n"
                f"Prognoze: {predictions[i]}\n"
                f"Parlieciba: "
                f"{confidence[i] * 100:.2f}%\n\n"
                f"{texts[i]}\n\n"
                "Iespejamais kludas iemesls:\n"
                "Jaizverte konteksts, noliegumi, "
                "ironija un pretrunigi vertejumi.\n\n"
                + "-" * 60 + "\n\n"
            )

    return errors


# HTML teksta rentgens
def highlight_reviews(model, texts, labels, indices):

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "coef_"):
        weights = classifier.coef_[0]
    else:
        weights = (
            classifier.feature_log_prob_[1]
            - classifier.feature_log_prob_[0]
        )

    vocabulary = vectorizer.vocabulary_

    page = """
    <html>
    <meta charset="utf-8">
    <body style="background:#FFF0F5;
    font-family:Arial;max-width:950px;margin:40px auto">
    <h1 style="color:#B83E77">
    QUEEN Z | IMDb Text Analysis
    </h1>
    <p>Green = positive, Red = negative.
    Highlighting shows individual word weights.</p>
    """

    scale = max(float(np.max(np.abs(weights))), 0.001)

    for i in indices:

        text = texts[i]
        prediction = model.predict([text])[0]

        confidence = model.predict_proba(
            [text]
        )[0].max()

        page += (
            "<div style='background:white;"
            "padding:25px;margin:20px;border-radius:15px'>"
            f"<h2>Prediction: {prediction} | "
            f"Actual: {labels[i]} | "
            f"Confidence: {confidence:.1%}</h2>"
            "<p style='line-height:2'>"
        )

        for token in re.findall(
            r"\w+|\W+", text
        ):

            index = vocabulary.get(token.lower())

            if index is None:
                page += html.escape(token)
                continue

            weight = weights[index]

            intensity = min(
                0.9,
                abs(weight) / scale
            )

            color = (
                "67,166,107"
                if weight > 0
                else "217,83,101"
            )

            page += (
                f'<span style="background:'
                f'rgba({color},{intensity:.3f})">'
                f'{html.escape(token)}</span>'
            )

        page += "</p></div>"

    page += "</body></html>"

    (REPORTS / "word_highlighting.html").write_text(
        page,
        encoding="utf-8"
    )


# Galvena apmacibas funkcija
def train():

    REPORTS.mkdir(exist_ok=True)

    print("Ielade IMDb datus...")

    train_texts, train_labels, test_texts, test_labels = (
        get_imdb_data()
    )

    train_texts = [
        clean_text(t) for t in train_texts
    ]

    test_texts = [
        clean_text(t) for t in test_texts
    ]

    train_labels = np.asarray(train_labels)
    test_labels = np.asarray(test_labels)

    print("Trenina dati:", len(train_texts))
    print("Testa dati:", len(test_texts))

    # Piecu nejausu ierakstu izpete
    rng = random.Random(42)

    with open(
        REPORTS / "data_examples.txt",
        "w",
        encoding="utf-8"
    ) as file:

        for i in rng.sample(
            range(len(train_texts)), 5
        ):
            file.write(
                f"Label: {train_labels[i]}\n"
                f"{train_texts[i]}\n\n"
            )

    # Validacijas kopa modela izvelei
    x_train, x_val, y_train, y_val = train_test_split(
        train_texts,
        train_labels,
        test_size=0.2,
        random_state=42,
        stratify=train_labels
    )

    experiments = [
        (
            "Baseline",
            {}
        ),
        (
            "Bigrams",
            {"ngrams": (1, 2)}
        ),
        (
            "5000 features",
            {"features": 5000}
        ),
        (
            "50000 features",
            {"ngrams": (1, 2),
             "features": 50000,
             "min_df": 2}
        ),
        (
            "Stopwords",
            {"stop_words": "english"}
        ),
        (
            "Naive Bayes",
            {"algorithm": "NB"}
        ),
        (
            "Tuned LR",
            {"ngrams": (1, 2),
             "features": 100000,
             "min_df": 2,
             "c": 4.0}
        )
    ]

    results = []
    best_score = -1
    best_settings = {}
    best_name = ""

    for name, settings in experiments:

        print("\nApmaca:", name)

        model = create_model(**settings)
        model.fit(x_train, y_train)

        predictions = model.predict(x_val)

        accuracy = accuracy_score(
            y_val, predictions
        )

        f1 = f1_score(
            y_val, predictions
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "F1": f1
        })

        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1: {f1:.4f}")

        if accuracy > best_score:

            best_score = accuracy
            best_settings = settings
            best_name = name

    results = pd.DataFrame(results)

    results.to_csv(
        REPORTS / "experiments.csv",
        index=False
    )

    experiment_plot(results)

    # Bazes modela novertejums testa kopa
    baseline = create_model()
    baseline.fit(train_texts, train_labels)

    baseline_predictions = baseline.predict(
        test_texts
    )

    baseline_accuracy = accuracy_score(
        test_labels, baseline_predictions
    )

    baseline_f1 = f1_score(
        test_labels, baseline_predictions
    )

    # Labaka modela apmaciba ar visiem trenina datiem
    print("\nLabakais modelis:", best_name)

    model = create_model(**best_settings)
    model.fit(train_texts, train_labels)

    predictions = model.predict(test_texts)
    probabilities = model.predict_proba(test_texts)

    accuracy = accuracy_score(
        test_labels, predictions
    )

    f1 = f1_score(
        test_labels, predictions
    )

    feature_plot(model)

    matrix_plot(
        test_labels, predictions
    )

    confidence_plot(
        test_labels,
        predictions,
        probabilities
    )

    roc_plot(
        test_labels, probabilities
    )

    errors = error_analysis(
        test_texts,
        test_labels,
        predictions,
        probabilities
    )

    indices = list(errors)

    for i in range(len(test_texts)):
        if (
            predictions[i] == test_labels[i]
            and i not in indices
        ):
            indices.append(i)

        if len(indices) >= 5:
            break

    highlight_reviews(
        model,
        test_texts,
        test_labels,
        indices
    )

    joblib.dump({
        "model": model,
        "accuracy": accuracy,
        "f1": f1,
        "name": best_name
    }, MODEL_FILE)

    summary = (
        f"Baseline test Accuracy: "
        f"{baseline_accuracy:.2%}\n"
        f"Baseline test F1: "
        f"{baseline_f1:.2%}\n"
        f"Labakais modelis: {best_name}\n"
        f"Final test Accuracy: {accuracy:.2%}\n"
        f"Final test F1: {f1:.2%}\n"
    )

    (REPORTS / "summary.txt").write_text(
        summary,
        encoding="utf-8"
    )

    print("\n" + summary)
    print("Atskaites saglabatas:", REPORTS)
    print("APMACIBA PABEIGTA!")


if __name__ == "__main__":
    train()
