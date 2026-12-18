"""Attēli atskaitei. Visas klases attēlotas ar GTSRB numuriem."""
import textwrap

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix

from dati import g
from train import REPORT, plt


def save(fig, name):
    fig.savefig(REPORT / name, dpi=135, bbox_inches="tight")
    plt.close(fig)


def izpete(df):
    fig, axes = plt.subplots(11, 4, figsize=(13, 16), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for k, group in df.groupby("ClassId"):
        ax = axes.flat[k]
        pics = []
        for path in group.sample(3, random_state=42).Path:
            with Image.open(g.DATA_DIR / path) as im:
                pics.append(np.array(im.resize((70, 70))))
        ax.imshow(np.hstack(pics))
        ax.set_title(f"{k} · {g.CLASS_NAMES[k]}", fontsize=8)
    save(fig, "classes.png")
    sizes = df.ClassId.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(sizes.index, sizes, color="#137b80")
    ax.set(xticks=sizes.index, xlabel="Klases numurs", ylabel="Attēlu skaits")
    ax.tick_params(labelsize=8)
    save(fig, "counts.png")


def matrica(y, pred):
    cm = confusion_matrix(y, pred, labels=range(43))
    fig, ax = plt.subplots(figsize=(13, 12))
    im = ax.imshow(np.log1p(cm), cmap="Blues")
    for a, b in zip(*cm.nonzero()):
        ax.text(b, a, str(cm[a,b]), ha="center", va="center", fontsize=6,
                color="white" if im.get_array()[a,b] > 3.8 else "#10334d")
    ax.set(xticks=range(43), yticks=range(43), xlabel="Prognoze", ylabel="Patiesā klase")
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    save(fig, "confusion_matrix.png")
    pairs = np.triu(cm + cm.T, 1)
    return [(g.CLASS_NAMES[a], g.CLASS_NAMES[b], int(pairs[a,b]))
            for a,b in [np.unravel_index(i, pairs.shape) for i in pairs.ravel().argsort()[:-4:-1]]]


def rezgis(images, y, p, idx, name):
    fig, axes = plt.subplots(len(idx)//3, 3, figsize=(11, 3.7*len(idx)//3 + 0.8),
                             squeeze=False, layout="constrained")
    for ax, i in zip(axes.flat, idx):
        a,b = p[i].argsort()[-2:][::-1]
        ax.imshow(images[i], interpolation="nearest")
        ax.set_title(f"#{i} · {g.CLASS_NAMES[y[i]]}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set(color="#119265" if a == y[i] else "#d93251", linewidth=4)
        def percent(v):
            return ">99,99 %" if v > .9999 else "<0,01 %" if v < .0001 else f"{v:.2%}"
        caption = "\n".join(textwrap.fill(f"{g.CLASS_NAMES[k]} · {percent(p[i,k])}", 42) for k in (a,b))
        ax.set_xlabel(caption, fontsize=9)
    save(fig, name)


def filtri(im, maps):
    fig, axes = plt.subplots(3, 3, figsize=(8, 8), layout="constrained")
    axes.flat[0].imshow(im)
    axes.flat[0].set_title("Ievade")
    for k, ax in enumerate(list(axes.flat)[1:]):
        ax.imshow(maps[k], cmap="gray")
        ax.set_title(f"Filtrs {k+1}")
    for ax in axes.flat:
        ax.axis("off")
    save(fig, "features.png")
