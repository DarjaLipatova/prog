# Pilnais treniņš: 4 eksperimenti. Labāko modeli izvēlas pēc VALIDĀCIJAS precizitātes.
#
# Palaišana: python train.py   (~10 minūtes)
# Saglabā: best.pt      - labākā modeļa svari (Git tos neliek);
#          results.json - līknes un rezultāti katram eksperimentam (vajag evaluate.py).
# Testa kopa šeit NETIEK lietota - tikai evaluate.py beigās.

import json
import os

import numpy as np
import torch

from common import HERE, get_gtsrb_data, load_images, make_model, split_train_val, train_epoch, val_loss_acc

EPOCHS = 10   # cik reizes modelis redz visus treniņa attēlus

# ---------------------------------------------------------------
# 1. Dati
# split_train_val dala pa SĒRIJĀM (katra zīme nofotografēta ~30 reizes pēc kārtas),
# lai gandrīz vienādi attēli nenonāktu gan treniņā, gan validācijā.
# ---------------------------------------------------------------
train_df, test_df = get_gtsrb_data()
train_df, val_df = split_train_val(train_df, seed=42)
x_train, y_train = load_images(train_df, "train_split")
x_val, y_val = load_images(val_df, "val_split")
print(len(x_train), "treniņa un", len(x_val), "validācijas attēli")

# ---------------------------------------------------------------
# 2. Eksperimenti: (nosaukums, BatchNorm?, Dropout daļa, augmentācija?)
# Katrs nākamais pievieno vienu uzlabojumu iepriekšējam.
# ---------------------------------------------------------------
EXPERIMENTS = [
    ("A. Bāzes CNN", False, 0.0, False),
    ("B. + BatchNorm", True, 0.0, False),
    ("C. + Dropout 0,5", True, 0.5, False),
    ("D. + augmentācija", True, 0.5, True),
]

results = []
best_acc = 0
best = None
for experiment in EXPERIMENTS:
    name = experiment[0]
    batchnorm = experiment[1]
    dropout = experiment[2]
    use_augment = experiment[3]

    # Vienāds nejaušības sākums visiem eksperimentiem - lai salīdzinājums būtu godīgs.
    torch.manual_seed(42)
    np.random.seed(42)

    model = make_model(batchnorm, dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)   # Adam - metode, kā mainīt svarus
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, optimizer, x_train, y_train, use_augment)
        val_loss, val_acc = val_loss_acc(model, x_val, y_val)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(name, "| epoha", epoch, ": train acc", round(train_acc, 4), ", val acc", round(val_acc, 4),
              flush=True)

        # Ja šis ir labākais modelis līdz šim (pēc validācijas!) - saglabājam to.
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(HERE, "best.pt"))
            best = {"name": name, "batchnorm": batchnorm, "dropout": dropout}

    results.append({"name": name, "best_val_acc": max(history["val_acc"]), "history": history})

# ---------------------------------------------------------------
# 3. Rezultāti failā results.json
# ---------------------------------------------------------------
file = open(os.path.join(HERE, "results.json"), "w", encoding="utf-8")
json.dump({"experiments": results, "best": best}, file, ensure_ascii=False, indent=2)
file.close()
print("Labākais:", best["name"], "(val acc", round(best_acc, 4), ")")
