"""
IMDB sentiment classifier.
Save this file as imdb/<your_name>/main.py.
It uses the existing imdb/load_data.py without changing it.
"""

from pathlib import Path
import sys
import re
import html

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report


# Find the existing load_data.py in the imdb folder.
MY_FOLDER = Path(__file__).resolve().parent
IMDB_FOLDER = MY_FOLDER.parent
sys.path.insert(0, str(IMDB_FOLDER))
from load_data import get_imdb_data

REPORT_FOLDER = MY_FOLDER / "atskaite"


def clean_text(text):
    """Remove HTML tags, decode HTML entities and normalize whitespace."""
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def explain_error(text, true_label, predicted_label):
    """Paskaidro kļūdu, balstoties uz atsauksmē atrastajiem sentimenta vārdiem."""
    positive_words = (
        "amazing", "beautiful", "best", "brilliant", "classic", "cute", "enjoyable",
        "excellent", "favorite", "fun", "funny", "good", "great", "love", "loved",
        "masterpiece", "memorable", "perfect", "powerful", "pure", "well done",
        "wonderful",
    )
    negative_words = (
        "awful", "bad", "boring", "contrived", "disappointing", "dull", "hate",
        "horrible", "no sense", "not like", "not so good", "pointless", "poor",
        "sleazy", "terrible", "unconvincing", "unhappily", "waste", "worst",
    )

    def found(words):
        return [word for word in words
                if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text)]

    positive = found(positive_words)
    negative = found(negative_words)
    pos_text = ", ".join(f"`{word}`" for word in positive[:5]) or "nav izteiktu pozitīvu vārdu"
    neg_text = ", ".join(f"`{word}`" for word in negative[:5]) or "nav izteiktu negatīvu vārdu"

    if true_label == 0 and predicted_label == 1:
        if not negative:
            return (f"Atsauksmē ir izteikti pozitīvi vārdi ({pos_text}) un šajā tekstā "
                    "nav skaidru negatīvu signālu. Teksta vērtējums tāpēc šķiet pretrunā "
                    "datu kopas negatīvajai birkai; iespējama birkas kļūda vai trūkstošs "
                    "konteksts. Modelis mācās no piešķirtajām birkām, nevis var pārbaudīt "
                    "vai tās atbilst atsauksmei.")
        return (f"Prognozi uz pozitīvu pusi varēja virzīt uzslavas ({pos_text}). "
                f"Atsauksmē ir arī negatīvi signāli ({neg_text}), bet TF-IDF modelis "
                "nesaprot, vai uzslava attiecas uz šo filmu, citu filmu vai atsevišķu "
                "aktiera sniegumu, un neizvērtē atsauksmes kopējo toni.")

    return (f"Prognozi uz negatīvu pusi varēja virzīt kritiskie vārdi ({neg_text}). "
            f"Tekstā ir arī pozitīvi signāli ({pos_text}); tie var raksturot atsevišķu "
            "sižeta elementu, kamēr kopējais atsauksmes vērtējums ir pozitīvs. "
            "Vārdu biežumu modelis vāji uztver noliegumu, kontrastu un kontekstu.")


def make_dataframe(texts, labels):
    return pd.DataFrame({
        "text": pd.Series(texts).astype(str),
        "label": pd.Series(labels).astype(int)
    })


def load_train_test():
    """
    Supports both common formats from get_imdb_data():
    1) (train_dataframe, test_dataframe)
    2) (X_train, y_train, X_test, y_test)
    """
    data = get_imdb_data()

    if isinstance(data, (tuple, list)) and len(data) == 2:
        train_data, test_data = data

        if isinstance(train_data, pd.DataFrame) and isinstance(test_data, pd.DataFrame):
            train_df = train_data.copy()
            test_df = test_data.copy()
        else:
            raise ValueError(
                "get_imdb_data() atgrieza 2 vērtības, bet tās nav divi DataFrame."
            )

    elif isinstance(data, (tuple, list)) and len(data) == 4:
        # The supplied loader returns four separate train/test arrays.
        X_train, y_train, X_test, y_test = data
        train_df = make_dataframe(X_train, y_train)
        test_df = make_dataframe(X_test, y_test)

    else:
        raise ValueError(
            "Neatpazīts get_imdb_data() rezultāts. "
            "Sagaidīju 2 DataFrame vai 4 vērtības (X_train, y_train, X_test, y_test)."
        )

    required = {"text", "label"}
    if not required.issubset(train_df.columns) or not required.issubset(test_df.columns):
        raise ValueError("Datu kopās jābūt kolonnām 'text' un 'label'.")

    return train_df, test_df


def create_model(ngram=(1, 1), max_features=20000, min_df=2,
                 sublinear_tf=False, algorithm="logreg"):
    vectorizer = TfidfVectorizer(
        ngram_range=ngram,
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=sublinear_tf
    )
    if algorithm == "nb":
        classifier = MultinomialNB()
    else:
        classifier = LogisticRegression(max_iter=1000, C=4.0)
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")

    REPORT_FOLDER.mkdir(exist_ok=True)

    print("Ielādē IMDB datus...")
    train_df, test_df = load_train_test()

    train_df["text"] = train_df["text"].apply(clean_text)
    test_df["text"] = test_df["text"].apply(clean_text)
    train_df["label"] = train_df["label"].astype(int)
    test_df["label"] = test_df["label"].astype(int)

    X = train_df["text"]
    y = train_df["label"]
    X_test = test_df["text"]
    y_test = test_df["label"]

    print(f"Treniņa ieraksti: {len(train_df)}; testa ieraksti: {len(test_df)}")

    # Required: inspect 3-5 random training examples.
    print("\nPieci nejauši treniņa piemēri:")
    for _, row in train_df.sample(5, random_state=42).iterrows():
        print(f"\nBirka: {row['label']}\n{row['text'][:350]}")

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Baseline plus at least three improvement experiments.
    experiments = [
        ("Bāzes modelis: TF-IDF unigrammas",
         create_model((1, 1), 20000, 2)),
        ("TF-IDF bigrammas",
         create_model((1, 2), 20000, 2)),
        ("Bigrammas, 50000 pazīmes",
         create_model((1, 2), 50000, 2)),
        ("Bigrammas, min_df=3",
         create_model((1, 2), 50000, 3)),
        ("Bigrammas, sublinear TF",
         create_model((1, 2), 50000, 2, True)),
        ("Multinomial Naive Bayes",
         create_model((1, 2), 30000, 2, algorithm="nb")),
    ]

    experiment_results = []
    best_model = None
    best_name = ""
    best_f1 = -1

    print("\nModeļu salīdzinājums (validācijas kopa):")
    for name, model in experiments:
        model.fit(X_train, y_train)
        valid_prediction = model.predict(X_valid)
        valid_accuracy = accuracy_score(y_valid, valid_prediction)
        valid_f1 = f1_score(y_valid, valid_prediction)
        experiment_results.append((name, valid_accuracy, valid_f1))
        print(f"{name}: Accuracy={valid_accuracy:.4f}, F1={valid_f1:.4f}")

        if valid_f1 > best_f1:
            best_model = model
            best_name = name
            best_f1 = valid_f1

    # Retrain selected model on all training data; choose all model settings on validation only.
    best_model.fit(X, y)
    prediction = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)
    confidence = probabilities.max(axis=1)

    test_accuracy = accuracy_score(y_test, prediction)
    test_f1 = f1_score(y_test, prediction)
    report = classification_report(
        y_test, prediction,
        target_names=["Negatīva", "Pozitīva"],
        zero_division=0
    )

    print(f"\nIzvēlētais modelis: {best_name}")
    print(f"Testa Accuracy: {test_accuracy:.4f}")
    print(f"Testa F1: {test_f1:.4f}")
    print(report)

    # Required graph 1: confusion matrix.
    matrix = confusion_matrix(y_test, prediction)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Negatīva", "Pozitīva"],
        yticklabels=["Negatīva", "Pozitīva"]
    )
    plt.xlabel("Prognozētā klase")
    plt.ylabel("Patiesā klase")
    plt.title("Kļūdu matrica")
    plt.tight_layout()
    plt.savefig(REPORT_FOLDER / "kludu_matrica.png", dpi=150)
    plt.close()

    # Optional visualization: confidence distribution for correct and incorrect predictions.
    correct = prediction == y_test.to_numpy()
    positive_probability = probabilities[:, 1]
    bins = np.linspace(0, 1, 21)
    plt.figure(figsize=(9, 5))
    plt.hist(
        [positive_probability[correct], positive_probability[~correct]],
        bins=bins,
        color=["#2e8b57", "#c0392b"],
        label=["Pareizas prognozes", "Kļūdainas prognozes"],
        alpha=0.75,
        edgecolor="white",
    )
    plt.xlabel("Prognozētā P(pozitīva)")
    plt.ylabel("Atsauksmju skaits")
    plt.title("Modeļa pārliecības sadalījums testa kopā")
    plt.xlim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_FOLDER / "parliecibas_histogramma.png", dpi=150)
    plt.close()

    # Required graph 2: comparison of experiments.
    results_df = pd.DataFrame(
        experiment_results,
        columns=["Eksperiments", "Accuracy", "F1"]
    ).set_index("Eksperiments")
    ax = results_df.plot(kind="bar", figsize=(11, 6), ylim=(0.85, 0.93), rot=25)
    ax.bar_label(ax.containers[0], fmt="%.3f", padding=2, fontsize=8)
    ax.bar_label(ax.containers[1], fmt="%.3f", padding=2, fontsize=8)
    plt.ylabel("Novērtējums (y ass sākas no 0.85)")
    plt.title("Bāzes modeļa un uzlabojumu salīdzinājums validācijas kopā")
    plt.tight_layout()
    plt.savefig(REPORT_FOLDER / "eksperimenti.png", dpi=150)
    plt.close()

    # Required graph 3: top 15 negative and positive feature weights.
    # Use the selected model when it has coefficients; otherwise use Logistic Regression.
    weights_model = best_model
    if not hasattr(weights_model.named_steps["classifier"], "coef_"):
        weights_model = create_model((1, 2), 50000, 2, sublinear_tf=True)
        weights_model.fit(X, y)
    feature_names = weights_model.named_steps["tfidf"].get_feature_names_out()
    weights = weights_model.named_steps["classifier"].coef_[0]
    negative_indices = weights.argsort()[:15]
    positive_indices = weights.argsort()[-15:]
    indices = list(negative_indices) + list(positive_indices)

    feature_df = pd.DataFrame({
        "Vārds": feature_names[indices],
        "Svars": weights[indices]
    }).sort_values("Svars")

    plt.figure(figsize=(9, 8))
    negative_features = feature_df[feature_df["Svars"] < 0]
    positive_features = feature_df[feature_df["Svars"] >= 0]
    plt.barh(negative_features["Vārds"], negative_features["Svars"],
             color="#c0392b", label="Negatīva")
    plt.barh(positive_features["Vārds"], positive_features["Svars"],
             color="#2e8b57", label="Pozitīva")
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Modeļa svars")
    plt.title("15 negatīvākie un 15 pozitīvākie vārdi")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_FOLDER / "vardu_svari.png", dpi=150)
    plt.close()

    # Required: analyze three wrong predictions with the highest confidence.
    errors_df = pd.DataFrame({
        "text": X_test.reset_index(drop=True),
        "true": y_test.reset_index(drop=True),
        "predicted": prediction,
        "confidence": confidence
    })
    errors_df = errors_df[errors_df["true"] != errors_df["predicted"]]
    errors_df = errors_df.nlargest(3, "confidence")

    report_lines = [
                "# IMDB filmu atsauksmju sentimenta klasifikatora atskaite",
        "",
        f"**Izvēlētais modelis:** {best_name}",
        f"**Testa accuracy:** {test_accuracy:.4f}",
        f"**Testa F1:** {test_f1:.4f}",
        "",
        "Modeļi tika salīdzināti validācijas kopā. Testa kopa izmantota bāzes un izvēlētā "
        "modeļa gala mērījumiem, nevis modeļa izvēlei.",
        "",
        "## Eksperimenti",
        "",
        "| Eksperiments | Validācijas accuracy | Validācijas F1 |",
        "|---|---:|---:|"
    ]
    for name, acc, score in experiment_results:
        report_lines.append(f"| {name} | {acc:.4f} | {score:.4f} |")

    baseline_model = create_model((1, 1), 20000, 2)
    baseline_model.fit(X, y)
    baseline_prediction = baseline_model.predict(X_test)
    baseline_test_accuracy = accuracy_score(y_test, baseline_prediction)
    baseline_test_f1 = f1_score(y_test, baseline_prediction)
    print(f"Bāzes modeļa testa Accuracy={baseline_test_accuracy:.4f}, "
          f"F1={baseline_test_f1:.4f}")

    report_lines += [
                     "", "## Bāzes modeļa testa rezultāti", "",
                     f"- Accuracy: {baseline_test_accuracy:.4f}",
                     f"- F1: {baseline_test_f1:.4f}", "",
                     "## Klasifikācijas pārskats", "", "```text", report, "```", "",
                     "## Trīs pārliecinātākās kļūdainās prognozes", "",
                     "## Papildu vizualizācija: pārliecības histogramma", "",
                     "Histogramma salīdzina pozitīvās klases varbūtības pareizajām un "
                     "kļūdainajām prognozēm.", "",
                     "![Pārliecības histogramma](parliecibas_histogramma.png)", "",
                     "![Eksperimentu salīdzinājums](eksperimenti.png)", "",
                     "![Kļūdu matrica](kludu_matrica.png)", "",
                     "![Vārdu svari](vardu_svari.png)", ""]

    if errors_df.empty:
        report_lines.append("Testa kopā kļūdainu prognožu nebija.")
    else:
        for number, (_, row) in enumerate(errors_df.iterrows(), start=1):
            true_label = "pozitīva" if row["true"] == 1 else "negatīva"
            predicted_label = "pozitīva" if row["predicted"] == 1 else "negatīva"
            report_lines += [
                f"### Kļūda {number}",
                f"- Patiesā klase: {true_label}",
                f"- Prognozētā klase: {predicted_label}",
                f"- Pārliecība: {row['confidence']:.2%}",
                f"- Atsauksme: {row['text'][:1000]}",
                f"- Iespējamais iemesls: {explain_error(row['text'], int(row['true']), int(row['predicted']))}",
                ""
            ]

    (REPORT_FOLDER / "atskaite.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    print(f"\nAtskaite un 3 grafiki saglabāti mapē: {REPORT_FOLDER}")

    # Required interactive review prediction with confidence.
    print("\nIevadi atsauksmi angļu valodā. Lai beigtu, raksti exit.")
    while True:
        review = input("\nAtsauksme: ").strip()
        if review.lower() == "exit":
            break
        if review:
            cleaned_review = clean_text(review)
            predicted_label = int(best_model.predict([cleaned_review])[0])
            predicted_probability = best_model.predict_proba([cleaned_review])[0][predicted_label]
            sentiment = "Pozitīva" if predicted_label == 1 else "Negatīva"
            print(f"Prognoze: {sentiment}; pārliecība: {predicted_probability:.2%}")


if __name__ == "__main__":
    main()
