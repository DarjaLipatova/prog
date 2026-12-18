import matplotlib
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def kludas(mape, testi, y, prognozes, p, x, tfidf, modelis):
    vardi = tfidf.get_feature_names_out()
    nepareizas = np.flatnonzero(y != prognozes)
    seciba = np.argsort(-p[nepareizas].max(axis=1))
    with (mape / "kludas.txt").open("w", encoding="utf-8") as fails:
        for i in nepareizas[seciba[:3]]:
            print(f"Tests #{i} | klase {y[i]} | prognoze {prognozes[i]} "
                  f"({p[i].max():.4%})", file=fails)
            rinda = x[i:i+1]
            ieguldijumi = rinda.data * modelis.coef_[0, rinda.indices]
            for z, virziens in [(1, "Pozitīvi"), (-1, "Negatīvi")]:
                indeksi = np.argsort(-z * ieguldijumi)
                pazimes = [f"{vardi[rinda.indices[j]]} ({ieguldijumi[j]:+.2f})"
                           for j in indeksi[:6] if z * ieguldijumi[j] > 0]
                print(virziens, ", ".join(pazimes), file=fails)
            print(testi[i], end="\n\n", file=fails)


def grafiki(mape, rezultati, y, prognozes, tfidf, modelis):
    svari = modelis.coef_[0]
    seciba = svari.argsort()
    top = np.r_[seciba[:15], seciba[-15:]]
    fig, ax = plt.subplots(figsize=(9, 9), layout="constrained")
    ax.barh(tfidf.get_feature_names_out()[top], svari[top],
            color=["#c53c46"] * 15 + ["#138457"] * 15)
    ax.axvline(0, color="#263448", lw=1)
    ax.set(title="15 negatīvākās un 15 pozitīvākās pazīmes",
           xlabel="Loģistiskās regresijas koeficients")
    fig.savefig(mape / "svari.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        y, prognozes, display_labels=["Negatīva", "Pozitīva"],
        cmap="Blues", colorbar=False, values_format="d", ax=ax)
    ax.set(title="Kļūdu matrica", ylabel="Patiesā klase", xlabel="Modeļa prognoze")
    fig.savefig(mape / "matrica.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    vietas = np.arange(len(rezultati))
    for j, nosaukums, krasa in [(1, "Accuracy", "#235990"), (2, "F1", "#128274")]:
        vertibas = [100 * r[j] for r in rezultati]
        stabi = ax.bar(vietas + (j - 1.5) * 0.38, vertibas, 0.38,
                       label=nosaukums, color=krasa)
        ax.bar_label(stabi, fmt="%.2f", padding=4)
    ax.set_xticks(vietas, [r[0] for r in rezultati])
    ax.set(title="IMDB testa rezultāti", ylabel="Rezultāts (%)", ylim=(0, 100))
    ax.legend(ncols=2, loc="lower center")
    fig.savefig(mape / "eksperimenti.png", dpi=150)
    plt.close(fig)
