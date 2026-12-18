"""Parametru salīdzinājums tikai treniņa datos."""
import sys
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from bots import MAPE, attirit, svari


def parbaude():
    sys.path.insert(0, str(MAPE.parent))
    from load_data import get_imdb_data
    teksti, klases = get_imdb_data()[:2]
    a, b, y, z = train_test_split(list(map(attirit, teksti)), np.array(klases),
                                 test_size=5000, random_state=42, stratify=klases)
    for n, minimums in [(2, 3), (2, 2), (3, 2)]:
        v = TfidfVectorizer(ngram_range=(1, n), min_df=minimums, sublinear_tf=True)
        x = v.fit_transform(a)
        t = v.transform(b)
        print(n, minimums, x.shape)
        def merit(x, t, alpha, veids):
            m = LogisticRegression(alpha=alpha, max_iter=300).fit(x, y)
            p = m.predict_proba(t)
            q = p.argmax(axis=1)
            print(veids, alpha, accuracy_score(z, q), round(f1_score(z, q), 5), round(log_loss(z, p), 4))
        for alpha in [0.25, 0.05]:
            merit(x, t, alpha, "TF-IDF")
        r = svari(x, y)
        merit(x.multiply(r).tocsr(), t.multiply(r).tocsr(), 0.05, "NB-TF-IDF")
        x.data[:] = r[x.indices]
        t.data[:] = r[t.indices]
        for alpha in [10, 1]:
            merit(x, t, alpha, "NB")
        del x, t, v


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        parbaude()
