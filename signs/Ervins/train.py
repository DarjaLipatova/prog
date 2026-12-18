"""Pilnie eksperimenti. Svaru atlasei izmanto tikai validāciju."""
import json
import os

from dati import ROOT
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data/mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from atteli import dalit
from cnn import DEVICE, dati, modelis, seed, trenet

REPORT = ROOT / "report"
# nosaukums, BatchNorm, Dropout, augmentācija, dziļāks CNN, epohas
PLANS = [
    ("Bāze", False, False, False, False, 8),
    ("+ BatchNorm", True, False, False, False, 8),
    ("+ Dropout", True, True, False, False, 8),
    ("+ Augmentācija", True, True, True, False, 8),
    ("6 konvolūcijas un ilgāks treniņš", True, True, True, True, 26),
]


def parmacisanas(h):
    # Divas secīgas epohas ar augošu validācijas un krītošu treniņa zudumu.
    for a, b, c in zip(h, h[1:], h[2:]):
        if a["loss"] > b["loss"] > c["loss"] and a["val_loss"] < b["val_loss"] < c["val_loss"]:
            return b["epoch"]
    return None


def liknes(h, name, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    fig.suptitle(name, fontweight="bold")
    ep = [d["epoch"] for d in h]
    start = parmacisanas(h)
    for ax, key, title in zip(axes, ["loss", "acc"], ["Zudums", "Precizitāte"]):
        for prefix, color, label in [("", "#156b88", "Treniņš"), ("val_", "#cb5724", "Validācija")]:
            ax.plot(ep, [d[prefix+key] for d in h], ".-", color=color, label=label)
        if start:
            ax.axvline(start, ls="--", color="#a3224b", label=f"Pārmācīšanās risks ({start})")
        ax.set(xlabel="Epoha", ylabel=title)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=115)
    plt.close(fig)


def main():
    REPORT.mkdir(exist_ok=True)
    seed()
    tr, va = dalit()
    print(DEVICE, len(tr), len(va))
    train, val = dati(tr, "train"), dati(va, "val")
    results = []
    best = -1
    for i, (name, bn, drop, aug, deep, epochs) in enumerate(PLANS):
        seed()
        net = modelis(bn, drop, deep)
        history = []

        def update(h, logits):
            nonlocal best
            row = h[-1]
            history.append(row)
            print(f"{name} {len(h)}/{epochs} | {row['val_acc']:.3%}", flush=True)
            if row["val_acc"] > best:
                best = row["val_acc"]
                torch.save(dict(state=net.state_dict(), config=(bn, drop, deep),
                                experiment=i, epoch=len(h)), ROOT / "best.pt")
            liknes(h, name, REPORT / f"curve{i}.png")

        trenet(net, train, val, epochs, update, aug)
        results.append(dict(name=name, history=history))
        (REPORT / "history.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
