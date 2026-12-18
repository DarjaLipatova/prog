"""IMDB atsauksmju sentimenta klasifikācija — Sabīne Turlaja.

Palaišana no IMDB projekta mapes:
    python Sabine/imdb.py --bez-dialoga
    python Sabine/imdb.py --tikai-dialogs
Nepieciešams projekta load_data.py ar funkciju get_imdb_data().
"""

import argparse
import csv
import html
import re
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, ConfusionMatrixDisplay,
                             RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

AUTHOR = "Sabine"
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
REPORT = HERE / "atskaite"
MODEL = HERE / "data" / "modelis.joblib"
SEED = 42
LABELS = ["negatīva", "pozitīva"]


def clean(text):
    """Noņem HTML tagus, liekās atstarpes un lielos burtus."""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower().replace("’", "'")
    text = re.sub(r"n't\b", " not", text)
    return " ".join(text.split())


def logistic(c=1):
    return LogisticRegression(C=c, max_iter=1000, solver="liblinear",
                              random_state=SEED)


def tfidf(limit=None, stop=None, bigrams=False):
    return TfidfVectorizer(max_features=limit, stop_words=stop,
                           ngram_range=(1, 2) if bigrams else (1, 1))


def tuned_vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                           max_df=0.9, sublinear_tf=True)


def save_chart(fig, name):
    fig.tight_layout()
    fig.savefig(REPORT / name, dpi=130)
    plt.close(fig)


def charts(results, model, texts, labels):
    """Izveido grafikus no faktiskajiem testa rezultātiem."""
    probabilities = model.predict_proba(texts)[:, 1]
    predictions = model.predict(texts)
    names = [name for name, acc, f1, features in results]
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, max(6, len(results) * .40)))
    ax.barh(positions - .18, [r[1] for r in results], .36,
            label="Accuracy", color="#507ac5")
    ax.barh(positions + .18, [r[2] for r in results], .36,
            label="F1", color="#8fb9db")
    ax.set_yticks(positions, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.axvline(.9, color="gray", linestyle="--")
    ax.legend()
    ax.set_title("Modeļu rezultātu salīdzinājums")
    save_chart(fig, "1_modeli.png")

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(labels, predictions, labels=[0, 1],
            display_labels=LABELS, cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("Kļūdu matrica")
    save_chart(fig, "2_kludu_matrica.png")

    words = model[0].get_feature_names_out()
    weights = model[1].coef_[0]
    order = np.argsort(weights)
    n = min(10, len(order) // 2)
    if n:
        indexes = np.r_[order[:n], order[-n:]]
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(words[indexes], weights[indexes],
                color=["#c94e55"] * n + ["#359773"] * n)
        ax.set_title("Svarīgākie negatīvie un pozitīvie vārdi")
        save_chart(fig, "3_vardi.png")

    correct = predictions == np.asarray(labels)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist([probabilities[correct], probabilities[~correct]],
            bins=np.linspace(0, 1, 21), stacked=True,
            label=["Pareizi", "Kļūdaini"], color=["#507ac5", "#c94e55"])
    ax.set_xlabel("Pozitīvas atsauksmes varbūtība")
    ax.set_ylabel("Atsauksmju skaits")
    ax.legend()
    save_chart(fig, "4_parlieciba.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_predictions(labels, probabilities, ax=axes[0])
    PrecisionRecallDisplay.from_predictions(labels, probabilities, ax=axes[1])
    save_chart(fig, "5_roc_pr.png")

    lengths = np.array([len(t.split()) for t in texts])
    groups = np.array_split(np.argsort(lengths), 5)
    groups = [g for g in groups if len(g)]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(groups)), [correct[g].mean() for g in groups], color="#507ac5")
    ax.set_xticks(range(len(groups)),
                  [f"{lengths[g].min()}–{lengths[g].max()}" for g in groups])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Atsauksmes garums vārdos")
    ax.set_ylabel("Accuracy")
    save_chart(fig, "6_garums.png")

    return predictions, probabilities


def important_words(model, text):
    vector = model[0].transform([clean(text)]).tocoo()
    words = model[0].get_feature_names_out()
    weights = model[1].coef_[0]
    items = [(words[i], value * weights[i])
             for i, value in zip(vector.col, vector.data)]
    items.sort(key=lambda item: abs(item[1]), reverse=True)
    return ", ".join(f"{word} ({weight:+.2f})" for word, weight in items[:6])


def train_and_report():
    sys.path.insert(0, str(PROJECT))
    from load_data import get_imdb_data

    REPORT.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    raw_train, y_train, raw_test, y_test = get_imdb_data()
    train = [clean(t) for t in raw_train]
    test = [clean(t) for t in raw_test]

    print("Teksta attīrīšanas piemērs:")
    print("Pirms:", raw_train[0][:150])
    print("Pēc:  ", train[0][:150])

    experiments = [
        ("Bāze: Count + NB", CountVectorizer(), MultinomialNB()),
        ("TF-IDF + LogReg", tfidf(), logistic()),
        ("Bez stop-vārdiem", tfidf(stop="english"), logistic()),
        ("Bigrammas 5000", tfidf(5000, bigrams=True), logistic()),
        ("Bigrammas 20000", tfidf(20000, bigrams=True), logistic()),
        ("Bigrammas 50000", tfidf(50000, bigrams=True), logistic()),
        ("Bigrammas bez ierobežojuma", tfidf(bigrams=True), logistic()),
        ("Bigrammas, min_df=2, max_df=.9",
         TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=.9), logistic()),
        ("Bigrammas, sublinear_tf", tuned_vectorizer(), logistic()),
        ("Bigrammas + NB", tuned_vectorizer(), MultinomialNB()),
        ("Bigrammas + SVC", tuned_vectorizer(), LinearSVC(random_state=SEED)),
    ]
    results = []

    def evaluate(name, model):
        pred = model.predict(test)
        accuracy = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, zero_division=0)
        features = len(model[0].get_feature_names_out())
        results.append((name, accuracy, f1, features))
        print(f"{name}: accuracy={accuracy:.2%}, F1={f1:.2%}")

    for name, vectorizer, classifier in experiments:
        model = make_pipeline(vectorizer, classifier)
        model.fit(train, y_train)
        evaluate(name, model)

    # C izvēlamies validācijas kopā, nevis testa datos.
    x1, x2, y1, y2 = train_test_split(train, y_train, test_size=.2,
                                     random_state=SEED, stratify=y_train)
    vec = tuned_vectorizer()
    v1 = vec.fit_transform(x1)
    v2 = vec.transform(x2)
    validation = {}
    for c in (.3, 1, 3, 10, 30, 100):
        clf = logistic(c).fit(v1, y1)
        validation[c] = accuracy_score(y2, clf.predict(v2))
        print(f"C={c}: validācija {validation[c]:.2%}")
    best_c = max(validation, key=validation.get)
    # Papildu eksperimenti: vārdnīcas lielums un retie vārdi.
    for limit in (5000, 20000, 50000, 200000):
        vec_limit = TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                   max_df=.9, sublinear_tf=True, max_features=limit)
        evaluate(f"Vārdnīca {limit}", make_pipeline(vec_limit, logistic(best_c)).fit(train, y_train))
    for minimum in (1, 5, 10):
        vec_df = TfidfVectorizer(ngram_range=(1, 2), min_df=minimum,
                                max_df=.9, sublinear_tf=True)
        evaluate(f"min_df={minimum}", make_pipeline(vec_df, logistic(best_c)).fit(train, y_train))

    model = make_pipeline(tuned_vectorizer(), logistic(best_c))
    model.fit(train, y_train)
    evaluate(f"Gala modelis, C={best_c}", model)
    joblib.dump(model, MODEL)

    pred, proba = charts(results, model, test, y_test)
    errors = np.flatnonzero(pred != np.asarray(y_test))
    errors = sorted(errors, key=lambda i: abs(proba[i] - .5), reverse=True)[:3]
    error_text = ["# Kļūdu analīze"]
    for i in errors:
        error_text.extend([
            f"\nPatiesā klase: {LABELS[int(y_test[i])]}",
            f"Prognoze: {LABELS[int(pred[i])]} ({max(proba[i], 1-proba[i]):.1%})",
            test[i], "Svarīgākās pazīmes: " + important_words(model, test[i])])
    if not errors:
        error_text.append("Testa kopā nav kļūdu.")
    (REPORT / "kludas.txt").write_text("\n\n".join(error_text), encoding="utf-8")

    with (REPORT / "rezultati.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Eksperiments", "Accuracy", "F1", "Pazīmes"])
        writer.writerows((name, f"{acc:.4f}", f"{f1:.4f}", n)
                         for name, acc, f1, n in results)

    accuracy = results[-1][1]
    lines = ["# IMDB sentimenta analīze — Sabīne Turlaja",
             f"Treniņa atsauksmes: {len(train)}; testa atsauksmes: {len(test)}.",
             f"Izvēlētais C: {best_c}.", "",
             "| Modelis | Accuracy | F1 | Pazīmes |",
             "|---|---:|---:|---:|"]
    lines += [f"| {name} | {acc:.2%} | {f1:.2%} | {n} |"
              for name, acc, f1, n in results]
    lines += ["", f"90% mērķis: {'sasniegts' if accuracy >= .9 else 'nav sasniegts'}.",
              "Mērķis pārbaudīts uz testa kopas. C izvēlēts validācijas kopā.",
              "Kļūdu piemēri un grafiki atrodas šajā pašā mapē."]
    (REPORT / "rezultati.md").write_text("\n".join(lines), encoding="utf-8")

    # HTML atskaite pārlūkā: faktiskie rādītāji, grafiki un kļūdas.
    rows = "".join(f"<tr><td>{html.escape(name)}</td><td>{acc:.2%}</td>"
                   f"<td>{f1:.2%}</td><td>{n}</td></tr>"
                   for name, acc, f1, n in results)
    images = "".join(f'<img src="{p.name}" alt="{p.stem}">'
                     for p in sorted(REPORT.glob("*.png")))
    # Teksta rentgens: atsevišķu vārdu ieguldījums gala modeļa prognozē.
    vocabulary = model[0].vocabulary_
    weights = model[1].coef_[0]

    def highlight(text):
        text = clean(text)
        vector = model[0].transform([text]).tocoo()
        contributions = {i: value * weights[i] for i, value in zip(vector.col, vector.data)}
        scale = max((abs(v) for v in contributions.values()), default=1) or 1
        def paint(match):
            word = match.group()
            weight = contributions.get(vocabulary.get(word), 0)
            color = "40,155,90" if weight > 0 else "225,77,85"
            opacity = min(.65, abs(weight) / scale * .65)
            return (f'<span style="background:rgba({color},{opacity:.2f})" '
                    f'title="Ieguldījums {weight:+.3f}">{html.escape(word)}</span>')
        parts = re.split(r"(\b\w+\b)", text)
        return "".join(paint(re.match(r"\w+", part)) if part.isalnum()
                       else html.escape(part) for part in parts)

    selected = []
    for label in (0, 1):
        pool = np.flatnonzero((pred == np.asarray(y_test)) & (np.asarray(y_test) == label))
        if len(pool):
            selected.append(min(pool, key=lambda i: len(test[i])))
    selected.extend(errors[:3])
    cards = []
    for i in selected:
        cards.append(f"<section><h3>Patiesā klase: {LABELS[int(y_test[i])]} · "
                     f"Prognoze: {LABELS[int(pred[i])]}</h3>"
                     f"<p>P(pozitīva) = {proba[i]:.1%}</p><p>{highlight(test[i])}</p>"
                     f"<p><b>Pazīmes:</b> {html.escape(important_words(model, test[i]))}</p></section>")
    demo = []
    for sentence in ("I loved the story and the acting.",
                     "The movie was not good.", "A boring film and a waste of time."):
        p = model.predict_proba([clean(sentence)])[0, 1]
        demo.append(f"<li>{html.escape(sentence)} — {LABELS[int(p >= .5)]} ({max(p, 1-p):.1%})</li>")

    page = f"""<!doctype html><html lang="lv"><meta charset="utf-8">
    <title>Sabīne — IMDB sentimenta analīze</title>
    <style>body{{font:16px Arial;max-width:950px;margin:40px auto;padding:20px}}
    table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:9px}}
    th{{background:#e8eef8}}img{{max-width:100%;display:block;margin:24px auto}}
    pre{{white-space:pre-wrap;overflow-wrap:anywhere}}</style>
    <h1>IMDB sentimenta analīze</h1><p>Sabīne Turlaja</p>
    <p>Treniņš: {len(train)} atsauksmes. Tests: {len(test)} atsauksmes.</p>
    <p>Gala modeļa accuracy: {accuracy:.2%}; F1: {results[-1][2]:.2%}.
    C={best_c}; 90% mērķis: {'sasniegts' if accuracy >= .9 else 'nav sasniegts'}.</p>
    <table><tr><th>Modelis</th><th>Accuracy</th><th>F1</th><th>Pazīmes</th></tr>
    {rows}</table><h2>Grafiki</h2>{images}
    <h2>Interaktīvās pārbaudes piemēri</h2><ul>{"".join(demo)}</ul>
    <h2>Teksta rentgens</h2>
    <p>Zaļš — pozitīvs ieguldījums, sarkans — negatīvs. Iekrāsoti atsevišķi vārdi;
    divu vārdu frāžu ieguldījums parādīts pazīmju sarakstā.</p>
    {"".join(cards)}
    <h2>Kļūdu analīze</h2><pre>{html.escape(chr(10).join(error_text))}</pre></html>"""
    (REPORT / "rentgens.html").write_text(page, encoding="utf-8")
    print("Atskaite saglabāta:", REPORT / "rentgens.html")
    return model


def interactive(model):
    print("Ieraksti filmas atsauksmi angliski. Tukša rinda – beigt.")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        cleaned = clean(text)
        if model[0].transform([cleaned]).nnz == 0:
            print("Modelis neatpazina nevienu vārdu.")
            continue
        p = model.predict_proba([cleaned])[0][1]
        print(f"{LABELS[int(p >= .5)].upper()} ({max(p, 1-p):.1%})")
        print("Svarīgākās pazīmes:", important_words(model, text))


def main():
    parser = argparse.ArgumentParser(description="Sabīnes IMDB sentimenta analīze")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--bez-dialoga", action="store_true")
    group.add_argument("--tikai-dialogs", "--dialogs", dest="dialogs", action="store_true")
    args = parser.parse_args()
    if args.dialogs and MODEL.exists():
        model = joblib.load(MODEL)
    elif args.dialogs:
        parser.error("Modelis nav saglabāts. Vispirms palaid bez --tikai-dialogs.")
    else:
        model = train_and_report()
    if not args.bez_dialoga:
        interactive(model)


if __name__ == "__main__":
    main()
