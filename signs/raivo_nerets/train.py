import os
import random
import sys

from pathlib import Path

import numpy as np

from PIL import Image, ImageOps

import torch

from torch import nn
import torch.nn.functional as F


# ==========================================
# GTSRB - RAIVO NERETS
# ==========================================

D = Path(__file__).resolve().parent

R = D / "report"

sys.path.insert(0, str(D.parent))

from load_data import (
    CLASS_NAMES as names,
    DATA_DIR,
    get_gtsrb_data,
    split_train_val
)


device = "cuda" if torch.cuda.is_available() else "cpu"

torch.set_num_threads(
    min(6, os.cpu_count() or 2)
)

variants = [
    "Bāze",
    "+ BatchNorm",
    "+ Dropout",
    "+ Augmentācija"
]


# ==========================================
# 1. REPRODUCEJAMIBA
# ==========================================

def seed():

    random.seed(42)

    np.random.seed(42)

    torch.manual_seed(42)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ==========================================
# 2. ATTELU SAGATAVOSANA
# ==========================================

def images(df):

    data = []

    columns = [
        "Path",
        "Roi.X1",
        "Roi.Y1",
        "Roi.X2",
        "Roi.Y2"
    ]

    for path, x, y, u, v in df[columns].values:

        with Image.open(DATA_DIR / path) as im:

            crop = im.convert("RGB").crop(
                (x, y, u + 1, v + 1)
            )

            crop = crop.resize((32, 32))

            crop = ImageOps.autocontrast(
                crop,
                cutoff=1
            )

            data.append(np.asarray(crop))

    X = torch.tensor(
        np.stack(data)
    )

    X = X.permute(
        0, 3, 1, 2
    ).float()

    X = X / 127.5 - 1

    y = torch.tensor(
        df.ClassId.values,
        dtype=torch.long
    )

    return X, y


# ==========================================
# 3. CNN NEIRONU TIKLS
# ==========================================

def cnn(k):

    layers = []

    channels = 3

    for width in (32, 64, 128):

        layers.append(
            nn.Conv2d(
                channels,
                width,
                3,
                padding=1
            )
        )

        if k:

            layers.append(
                nn.BatchNorm2d(width)
            )

        layers += [
            nn.ReLU(),
            nn.MaxPool2d(2)
        ]

        channels = width

    return nn.Sequential(

        *layers,

        nn.Flatten(),

        nn.Linear(2048, 192),

        nn.ReLU(),

        nn.Dropout(
            0.35 if k >= 2 else 0
        ),

        nn.Linear(192, 43)

    ).to(device)


# ==========================================
# 4. DATU AUGMENTACIJA
# ==========================================

def augment(x):

    a, s, dx, dy = (
        torch.rand(
            4,
            len(x),
            device=device
        ) * 2 - 1
    )

    c = (a * 0.16).cos() * (1 + s * 0.10)

    b = (a * 0.16).sin() * (1 + s * 0.10)

    mat = torch.stack(
        [
            c,
            -b,
            dx * 0.10,
            b,
            c,
            dy * 0.10
        ],
        1
    ).view(-1, 2, 3)

    grid = F.affine_grid(
        mat,
        x.size(),
        align_corners=False
    )

    return F.grid_sample(
        x,
        grid,
        padding_mode="border",
        align_corners=False
    )


# ==========================================
# 5. PROGNOZES
# ==========================================

@torch.no_grad()
def predict(net, X):

    net.eval()

    return torch.cat([
        net(x.to(device)).cpu()
        for x in X.split(256)
    ])


# ==========================================
# 6. MODELA APMACIBA
# ==========================================

def fit(k, train, val, epochs, update):

    seed()

    net = cnn(k)

    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.002
    )

    schedule = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            epochs
        )
    )

    X, y = train

    V, z = val

    hist = []

    for epoch in range(epochs):

        net.train()

        total = 0

        hits = 0

        for ids in torch.randperm(
            len(y)
        ).split(128):

            x = X[ids].to(device)

            t = y[ids].to(device)

            if k == 3:

                x = augment(x)

            out = net(x)

            loss = F.cross_entropy(
                out,
                t
            )

            opt.zero_grad()

            loss.backward()

            opt.step()

            total += loss.item() * len(t)

            hits += (
                out.argmax(1) == t
            ).sum().item()

        schedule.step()

        # Validacija

        logits = predict(net, V)

        acc = (
            logits.argmax(1) == z
        ).float().mean().item()

        validation_loss = F.cross_entropy(
            logits,
            z
        ).item()

        hist.append([
            total / len(y),
            validation_loss,
            hits / len(y),
            acc
        ])

        print(
            variants[k],
            "Epoha:",
            epoch + 1,
            f"Validacija: {acc:.2%}",
            flush=True
        )

        update(
            net,
            hist,
            logits.softmax(1)
        )

    return hist


# ==========================================
# 7. APMACIBAS GRAFIKI
# ==========================================

def curves(axes, hist):

    h = np.array(hist)

    for ax, col, title in zip(
        axes,
        (0, 2),
        ("Loss", "Accuracy")
    ):

        ax.clear()

        for i, label in enumerate([
            "Treniņš",
            "Validācija"
        ]):

            ax.plot(
                range(1, len(h) + 1),
                h[:, col + i],
                ".-",
                label=label
            )

        ax.set(
            title=title,
            xlabel="Epoha"
        )

        ax.legend(fontsize=8)

    # Iespejamas parmacisanas noteiksana

    for j in range(2, len(h)):

        if (
            h[j, 1] > h[j - 1, 1] > h[j - 2, 1]
            and h[j, 0] < h[j - 2, 0]
        ):

            axes[0].axvline(
                j,
                ls="--",
                color="red"
            )

            return (
                f"Iespējama pārmācīšanās "
                f"no {j}. epohas."
            )

    return (
        "Noturīgs validācijas zuduma "
        "kāpums nav konstatēts."
    )


# ==========================================
# 8. PILNAIS TRENINS
# ==========================================

def main():

    import matplotlib.pyplot as plt

    print("=" * 50)
    print("GTSRB - RAIVO NERETS")
    print("Ierice:", device)
    print("=" * 50)

    R.mkdir(exist_ok=True)

    tr, va = split_train_val(
        get_gtsrb_data()[0],
        seed=42
    )

    print("Trenina atteli:", len(tr))

    print("Validacijas atteli:", len(va))

    print("Sagatavo attelus...")

    train = images(tr)

    val = images(va)

    best = -1

    runs = []

    for k in range(4):

        print("\n" + "=" * 50)

        print(
            "Eksperiments:",
            variants[k]
        )

        def save(net, hist, prob):

            nonlocal best

            acc = hist[-1][3]

            # Saglaba labako modeli
            # pec validacijas rezultata

            if acc > best:

                best = acc

                torch.save(
                    (
                        k,
                        len(hist),
                        net.state_dict()
                    ),
                    D / "best.pt"
                )

            fig, axes = plt.subplots(
                1,
                2,
                figsize=(10, 4),
                layout="constrained"
            )

            curves(axes, hist)

            fig.suptitle(variants[k])

            fig.savefig(
                R / f"curve{k}.png"
            )

            plt.close(fig)

        runs.append(
            fit(
                k,
                train,
                val,
                20,
                save
            )
        )

    torch.save(
        runs,
        D / "runs.pt"
    )

    print("\n" + "=" * 50)

    print(
        f"Labaka validacija: {best:.2%}"
    )

    print("Gatavs. Palaid evaluate.py")


if __name__ == "__main__":

    main()