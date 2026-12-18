import argparse
import html
import random
import re
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits

MAPE = Path(__file__).resolve().parent
MODELIS = MAPE / "modelis.joblib"
KLASES = ["negatīva", "pozitīva"]


def attirit(teksts):
    teksts = re.sub(r"<[^>]+>", " ", html.unescape(teksts))
    return " ".join(teksts.lower().split())


def svari(x, y):
    # Katrā dokumentā katru pazīmi skaitām tikai vienreiz.
    y = np.asarray(y)
    pozitivi = np.bincount(x[y == 1].indices, minlength=x.shape[1])
    negativi = np.bincount(x[y == 0].indices, minlength=x.shape[1])
    return np.log((1 + pozitivi) / (1 + negativi))


def trenet():
    sys.path.insert(0, str(MAPE.parent))
    from load_data import get_imdb_data
    from atskaite import grafiki, kludas

    tren, y, tests, pareizas = get_imdb_data()
    pareizas = np.array(pareizas)
    with (MAPE / "paraugi.txt").open("w", encoding="utf-8") as fails:
        for i in random.Random(42).sample(range(len(tren)), 4):
            print(i, KLASES[y[i]], tren[i], attirit(tren[i]), sep="\n", end="\n\n", file=fails)
    tren = list(map(attirit, tren))
    tests = list(map(attirit, tests))
    rezultati = []
    varianti = [
        ("Bāze", 1, 20000, MultinomialNB(alpha=0.2)),
        ("Regresija", 1, 20000, LogisticRegression(alpha=0.25)),
        ("+ Vārdu pāri", 2, 20000, LogisticRegression(alpha=0.25)),
        ("Bez limita", 2, None, LogisticRegression(alpha=0.25)),
        ("NB + TF-IDF", 3, None, LogisticRegression(alpha=0.05, max_iter=300)),
    ]
    ieprieksejie = None
    for nosaukums, n, limits, modelis in varianti:
        print(f"Apmāca modeli «{nosaukums}»...")
        if ieprieksejie != (n, limits):
            tfidf = TfidfVectorizer(ngram_range=(1, n), min_df=2 if n == 3 else 3,
                                    max_features=limits, sublinear_tf=True)
            x = tfidf.fit_transform(tren)
            xt = tfidf.transform(tests)
            ieprieksejie = (n, limits)
        with threadpool_limits(limits=1):
            if n == 3:
                r = svari(x, y)
                modelis.fit(x.multiply(r).tocsr(), y)
                # Iekļaujam svarus koeficientos, lai prognozēm un grafikiem
                # varētu izmantot vienus un tos pašus TF-IDF vektorus.
                modelis.coef_ *= r
            else:
                modelis.fit(x, y)
        varbutibas = modelis.predict_proba(xt)
        prognozes = varbutibas.argmax(axis=1)
        acc = accuracy_score(pareizas, prognozes)
        f1 = f1_score(pareizas, prognozes)
        print(f"{x.shape[1]} pazīmes | Accuracy {acc:.3%} | F1 {f1:.3%}")
        rezultati.append((nosaukums, acc, f1))

    # Gala variants ir noteikts pirms testa datu novērtēšanas.
    joblib.dump((tfidf, modelis), MODELIS, compress=3)
    kludas(MAPE, tests, pareizas, prognozes, varbutibas, xt, tfidf, modelis)
    grafiki(MAPE, rezultati, pareizas, prognozes, tfidf, modelis)
    return tfidf, modelis


def prognozet(teksts, tfidf, modelis):
    x = tfidf.transform([attirit(teksts)])
    if not x.nnz:
        print("Nav atpazītu vārdu. Ievadi garāku atsauksmi angliski.")
        return
    p = modelis.predict_proba(x)[0]
    klase = p.argmax()
    print(f"Atsauksme ir {KLASES[klase]} ({klase}). Modeļa pārliecība {p[klase]:.2%}.")


def main():
    parser = argparse.ArgumentParser(description="IMDB atsauksmju klasifikators")
    parser.add_argument("--train", action="store_true", help="Apmācīt modeļus un saglabāt atskaiti")
    parser.add_argument("--text", help="Pārbaudīt vienu atsauksmi angliski")
    parser.add_argument("--gui", action="store_true", help="Atvērt darbvirsmas logu")
    args = parser.parse_args()
    if args.train or not MODELIS.exists():
        tfidf, modelis = trenet()
    else:
        tfidf, modelis = joblib.load(MODELIS)
    if args.text is not None:
        prognozet(args.text, tfidf, modelis)
    elif args.gui:
        from logs import atvert
        atvert(tfidf, modelis, attirit)
    elif not args.train:
        while True:
            try:
                teksts = input("Ievadi atsauksmi angliski (Enter, lai beigtu)\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not teksts:
                break
            prognozet(teksts, tfidf, modelis)


if __name__ == "__main__":
    main()
