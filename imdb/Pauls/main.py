import argparse
import html
import os
import random
import sys

import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.naive_bayes import MultinomialNB


IMDB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if IMDB_DIR not in sys.path:
    sys.path.insert(0, IMDB_DIR)

from load_data import clean_text, get_imdb_data


OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def make_vectorizer(ngram_range=(1, 1), max_features=None, min_df=1,
                    sublinear_tf=False, stop_words=None):
    return TfidfVectorizer(
        preprocessor=clean_text,
        lowercase=True,
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
        stop_words=stop_words,
    )


def train_experiment(name, train_texts, train_labels, test_texts,
                     test_labels, vectorizer, classifier):
    x_train = vectorizer.fit_transform(train_texts)
    x_test = vectorizer.transform(test_texts)
    classifier.fit(x_train, train_labels)
    predictions = classifier.predict(x_test)

    return {
        "name": name,
        "vectorizer": vectorizer,
        "classifier": classifier,
        "predictions": predictions,
        "accuracy": accuracy_score(test_labels, predictions),
        "f1": f1_score(test_labels, predictions),
    }


def plot_feature_importance(result, output_dir):
    vectorizer = result["vectorizer"]
    classifier = result["classifier"]
    feature_names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]

    top_positive = sorted(
        range(len(coefficients)), key=lambda i: coefficients[i], reverse=True
    )[:15]
    top_negative = sorted(
        range(len(coefficients)), key=lambda i: coefficients[i]
    )[:15]

    names = ([feature_names[i] for i in top_positive]
             + [feature_names[i] for i in top_negative])
    values = ([coefficients[i] for i in top_positive]
              + [coefficients[i] for i in top_negative])
    colors = ["green"] * 15 + ["red"] * 15

    fig, ax = plt.subplots(figsize=(10, 8))
    y = range(len(names))
    ax.barh(list(y), values, color=colors)
    ax.set_yticks(list(y), names)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("15 pozitīvākie un 15 negatīvākie teksta pazīmju svari")
    ax.set_xlabel("Logistiskās regresijas koeficients")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "feature_importance.png"), dpi=150)
    plt.close(fig)


def plot_confusion_matrix(test_labels, predictions, output_dir):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        test_labels,
        predictions,
        display_labels=["Negatīva", "Pozitīva"],
        cmap="Blues",
        ax=ax,
        values_format="d",
    )
    ax.set_title("Kļūdu matrica")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)


def plot_experiment_comparison(experiments, output_dir):
    names = [item["name"] for item in experiments]
    accuracies = [item["accuracy"] for item in experiments]
    f1_scores = [item["f1"] for item in experiments]

    x = range(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar([i - width / 2 for i in x], accuracies, width,
           label="Accuracy", color="#4C78A8")
    ax.bar([i + width / 2 for i in x], f1_scores, width,
           label="F1-score", color="#F58518")
    ax.set_xticks(list(x), names, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Metrikas vērtība")
    ax.set_title("Eksperimentu precizitātes salīdzinājums")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "experiment_comparison.png"), dpi=150)
    plt.close(fig)


def plot_confidence_distribution(result, test_texts, test_labels, output_dir):
    classifier = result["classifier"]
    vectorizer = result["vectorizer"]
    x_test = vectorizer.transform(test_texts)
    probabilities = classifier.predict_proba(x_test)[:, 1]
    predictions = result["predictions"]
    correct = predictions == test_labels

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(probabilities[correct], bins=20, alpha=0.65,
            label="Pareizi", color="green", range=(0, 1))
    ax.hist(probabilities[~correct], bins=20, alpha=0.65,
            label="Kļūdaini", color="red", range=(0, 1))
    ax.set_xlabel("Prognozētā pozitīvās klases varbūtība")
    ax.set_ylabel("Atsauksmju skaits")
    ax.set_title("Modeļa pārliecības sadalījums")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "confidence_distribution.png"), dpi=150)
    plt.close(fig)


def find_high_confidence_errors(result, test_texts, test_labels, count=3):
    classifier = result["classifier"]
    vectorizer = result["vectorizer"]
    x_test = vectorizer.transform(test_texts)
    probabilities = classifier.predict_proba(x_test)
    confidence = probabilities.max(axis=1)
    predictions = result["predictions"]

    error_indexes = [
        i for i, (actual, predicted) in enumerate(zip(test_labels, predictions))
        if actual != predicted
    ]
    error_indexes.sort(key=lambda i: confidence[i], reverse=True)
    return error_indexes[:count]


def generate_word_highlight_html(result, test_texts, test_labels, indexes,
                                 output_dir):
    vectorizer = result["vectorizer"]
    classifier = result["classifier"]
    feature_names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]
    weight_by_feature = dict(zip(feature_names, coefficients))
    predictions = result["predictions"]

    parts = ["<html><body>", "<h1>3 pārliecinātākās kļūdas</h1>"]
    for i in indexes:
        text = test_texts[i]
        highlighted = []
        for word in text.replace("<br />", " ").replace("<br/>", " ").split():
            match = None
            cleaned = "".join(ch.lower() for ch in word if ch.isalnum())
            if cleaned:
                match = weight_by_feature.get(cleaned)
            if match is None:
                highlighted.append(html.escape(word))
            else:
                strength = min(abs(match) * 220, 220)
                if match > 0:
                    color = f"rgba(0, 170, 0, {0.15 + strength / 500:.3f})"
                else:
                    color = f"rgba(220, 0, 0, {0.15 + strength / 500:.3f})"
                highlighted.append(
                    f'<span style="background-color:{color}">'
                    f'{html.escape(word)}</span>'
                )

        actual = "pozitīva" if test_labels[i] == 1 else "negatīva"
        predicted = "pozitīva" if predictions[i] == 1 else "negatīva"
        parts.append(
            f"<h3>{actual.upper()} / modelis: {predicted.upper()}</h3>"
            f"<p>{' '.join(highlighted)}</p>"
        )
    parts.append("</body></html>")

    path = os.path.join(output_dir, "error_highlight.html")
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(parts))
    return path


def predict_review(result, text):
    classifier = result["classifier"]
    vectorizer = result["vectorizer"]
    x = vectorizer.transform([clean_text(text)])
    prediction = classifier.predict(x)[0]
    probability = classifier.predict_proba(x)[0]
    label = "POZITĪVA" if prediction == 1 else "NEGATĪVA"
    confidence = probability[prediction] * 100
    return label, confidence


def interactive_check(result):
    print("\nIeraksti atsauksmi angļu valodā. Tukša rinda beidz ievadi.")
    while True:
        text = input("Atsauksme: ").strip()
        if not text:
            break
        label, confidence = predict_review(result, text)
        print(f"Prognoze: {label} (pārliecība {confidence:.2f}%)")


def main():
    parser = argparse.ArgumentParser(description="IMDB sentimenta klasifikators")
    parser.add_argument("--no-interactive", action="store_true",
                        help="Nepalaist konsoles interaktīvo pārbaudi")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train_texts, train_labels, test_texts, test_labels = get_imdb_data()
    print(f"Dati: {len(train_texts)} treniņa, {len(test_texts)} testa ieraksti")

    print("\n3 nejauši treniņa piemēri:")
    for number, i in enumerate(random.sample(range(len(train_texts)), 3), start=1):
        label = "pozitīva" if train_labels[i] == 1 else "negatīva"
        preview = clean_text(train_texts[i])[:300].replace("\n", " ")
        print(f"{number}. {label.upper()}: {preview}")

    experiments = [
        train_experiment(
            "Baseline",
            train_texts, train_labels, test_texts, test_labels,
            make_vectorizer(),
            LogisticRegression(max_iter=1000),
        ),
        train_experiment(
            "+Bigrams",
            train_texts, train_labels, test_texts, test_labels,
            make_vectorizer(ngram_range=(1, 2)),
            LogisticRegression(max_iter=1000),
        ),
        train_experiment(
            "+Stop vārdu testa NB",
            train_texts, train_labels, test_texts, test_labels,
            make_vectorizer(ngram_range=(1, 2), stop_words="english"),
            MultinomialNB(alpha=0.5),
        ),
        train_experiment(
            "Tuned modelis",
            train_texts, train_labels, test_texts, test_labels,
            make_vectorizer(
                ngram_range=(1, 2),
                max_features=50000,
                min_df=2,
                sublinear_tf=True,
            ),
            LogisticRegression(max_iter=1000, C=2.0),
        ),
    ]

    for result in experiments:
        print(
            f"{result['name']}: accuracy={result['accuracy']:.4f}, "
            f"F1={result['f1']:.4f}"
        )

    best = max(experiments, key=lambda item: item["f1"])
    if isinstance(best["classifier"], MultinomialNB):
        # LR ir nepieciešams koeficientu svaru grafikam
        best = experiments[-1]
        print("Grafiki un pārliecība tiek veidoti ar LR tuned modeli.")

    print("\n" + classification_report(
        test_labels, best["predictions"],
        target_names=["Negatīva", "Pozitīva"],
    ))

    plot_feature_importance(best, OUTPUT_DIR)
    plot_confusion_matrix(test_labels, best["predictions"], OUTPUT_DIR)
    plot_experiment_comparison(experiments, OUTPUT_DIR)
    plot_confidence_distribution(best, test_texts, test_labels, OUTPUT_DIR)

    error_indexes = find_high_confidence_errors(
        best, test_texts, test_labels, count=3
    )
    print("\n3 pārliecinātākās kļūdas:")
    best_probabilities = best["classifier"].predict_proba(
        best["vectorizer"].transform(test_texts)
    )
    for number, i in enumerate(error_indexes, start=1):
        actual = "pozitīva" if test_labels[i] == 1 else "negatīva"
        predicted = "pozitīva" if best["predictions"][i] == 1 else "negatīva"
        confidence = best_probabilities[i].max() * 100
        print(
            f"{number}. Patiesais: {actual}; prognoze: {predicted}; "
            f"Pārliecība: {confidence:.2f}%"
        )
        print(test_texts[i][:500].replace("\n", " "))
        print("-" * 70)

    html_path = generate_word_highlight_html(
        best, test_texts, test_labels, error_indexes, OUTPUT_DIR
    )
    print(f"Grafiki saglabāti mapē: {OUTPUT_DIR}")
    print(f"Kļūdu HTML: {html_path}")

    if not args.no_interactive:
        interactive_check(best)


if __name__ == "__main__":
    main()
