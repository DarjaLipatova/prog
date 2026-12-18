# Kopīgās funkcijas, ko izmanto train.py, evaluate.py un live.py:
#   load_images  - nolasa attēlus un pārvērš tos skaitļos;
#   make_model   - izveido neironu tīklu (CNN);
#   augment      - nedaudz izmaina attēlus treniņam;
#   train_epoch  - viena treniņa kārta pār visiem attēliem;
#   predict      - modeļa minējumi.

import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

# load_data.py ir mapē signs/ (vienu līmeni augstāk), pievienojam to meklēšanas ceļam.
sys.path.insert(0, os.path.join(HERE, ".."))
from load_data import CLASS_NAMES, DATA_DIR, get_gtsrb_data, split_train_val

SIZE = 32   # visus attēlus pārveidojam 32x32 pikseļos


# ---------------------------------------------------------------
# 1. Attēlu ielāde
# df ir tabula (pandas), kur katrā rindā ir viena attēla informācija:
#   Path - faila ceļš, ClassId - zīmes numurs (0-42),
#   Roi.X1, Roi.Y1, Roi.X2, Roi.Y2 - rāmītis ap zīmi.
# Atgriež: x - attēli kā skaitļi, y - klašu numuri.
#
# Ja dots cache_name, rezultātu saglabā failā mapē signs/data/ (Git to ignorē),
# lai nākamreiz nebūtu jālasa desmitiem tūkstošu attēlu atkal.
# ---------------------------------------------------------------
def load_images(df, cache_name=None):
    cache_file = None
    if cache_name is not None:
        cache_file = os.path.join(DATA_DIR, "..", cache_name + ".npz")
        if os.path.exists(cache_file):
            data = np.load(cache_file)
            return data["x"], data["y"]

    images = []
    for i in range(len(df)):
        row = df.iloc[i]
        image = Image.open(DATA_DIR / row["Path"]).convert("RGB")
        # Izgriežam tikai zīmi (bez fona) pēc rāmīša.
        box = (row["Roi.X1"], row["Roi.Y1"], row["Roi.X2"] + 1, row["Roi.Y2"] + 1)
        image = image.crop(box)
        image = image.resize((SIZE, SIZE))
        images.append(np.array(image))     # attēls -> skaitļi, forma (32, 32, 3)

    x = np.array(images)
    # PyTorch grib krāsas pirmās: (attēls, krāsa, augstums, platums).
    x = x.transpose(0, 3, 1, 2)
    y = df["ClassId"].to_numpy()

    if cache_file is not None:
        np.savez(cache_file, x=x, y=y)
    return x, y


def to_tensor(x):
    # Pikseļi 0..255 -> 0..1 (neironu tīkls labāk mācās ar maziem skaitļiem).
    return torch.tensor(x, dtype=torch.float32) / 255


# ---------------------------------------------------------------
# 2. Modelis: konvolūcijas neironu tīkls (CNN)
#
# Conv2d   - "slīd" ar mazu 3x3 filtru pa attēlu un meklē rakstus (malas, krāsas).
# ReLU     - negatīvos skaitļus aizstāj ar 0 (bez tā tīkls būtu pārāk vienkāršs).
# MaxPool2d- samazina attēlu 2 reizes (32 -> 16 -> 8 -> 4).
# BatchNorm- normalizē skaitļus, treniņš kļūst stabilāks.
# Dropout  - treniņā nejauši izslēdz daļu neironu, lai modelis neiemācās no galvas.
# Linear   - parasts slānis, kas beigās dod 43 skaitļus (pa vienam katrai zīmei).
# ---------------------------------------------------------------
def make_model(batchnorm=False, dropout=0.0):
    layers = []

    # 1. bloks: 3 krāsas -> 32 filtri, attēls 32x32 -> 16x16
    layers.append(nn.Conv2d(3, 32, 3, padding=1))
    if batchnorm:
        layers.append(nn.BatchNorm2d(32))
    layers.append(nn.ReLU())
    layers.append(nn.MaxPool2d(2))

    # 2. bloks: 32 -> 64 filtri, 16x16 -> 8x8
    layers.append(nn.Conv2d(32, 64, 3, padding=1))
    if batchnorm:
        layers.append(nn.BatchNorm2d(64))
    layers.append(nn.ReLU())
    layers.append(nn.MaxPool2d(2))

    # 3. bloks: 64 -> 128 filtri, 8x8 -> 4x4
    layers.append(nn.Conv2d(64, 128, 3, padding=1))
    if batchnorm:
        layers.append(nn.BatchNorm2d(128))
    layers.append(nn.ReLU())
    layers.append(nn.MaxPool2d(2))

    # Beigas: 128 * 4 * 4 skaitļi -> 256 -> 43 klases
    layers.append(nn.Flatten())              # attēlu "izstiepj" vienā garā rindā
    layers.append(nn.Linear(128 * 4 * 4, 256))
    layers.append(nn.ReLU())
    layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(256, 43))

    return nn.Sequential(*layers)            # slāņi tiek izpildīti pēc kārtas


# ---------------------------------------------------------------
# 3. Augmentācija: nedaudz pabīda attēlus un maina spilgtumu.
# Tā modelis iemācās atpazīt zīmi arī tad, ja tā nav tieši centrā vai ir tumša.
# Spoguļot nedrīkst: "pa labi" zīme kļūtu par "pa kreisi"!
# ---------------------------------------------------------------
def augment(batch):
    dx = int(np.random.randint(-3, 4))       # nobīde pa labi/kreisi līdz 3 pikseļiem
    dy = int(np.random.randint(-3, 4))       # nobīde uz augšu/leju
    batch = torch.roll(batch, shifts=(dy, dx), dims=(2, 3))
    brightness = 0.6 + 0.8 * torch.rand(len(batch), 1, 1, 1)   # katram attēlam 0.6 .. 1.4
    batch = batch * brightness
    return batch.clamp(0, 1)                 # lai pikseļi paliek robežās 0..1


# ---------------------------------------------------------------
# 4. Viena treniņa epoha: modelis vienreiz redz visus treniņa attēlus
# Attēlus dodam pa 128 gabaliem ("batch"). Atgriež (vidējais loss, accuracy).
# loss = cik ļoti modelis kļūdās (jo mazāks, jo labāk).
# ---------------------------------------------------------------
def train_epoch(model, optimizer, x, y, use_augment=False):
    model.train()                            # treniņa režīms (Dropout ieslēgts)
    order = np.random.permutation(len(x))    # katru reizi cita secība
    total_loss = 0
    correct = 0
    for start in range(0, len(x), 128):
        idx = order[start:start + 128]
        images = to_tensor(x[idx])
        labels = torch.tensor(y[idx])
        if use_augment:
            images = augment(images)

        outputs = model(images)                               # modelis min
        loss = nn.functional.cross_entropy(outputs, labels)   # cik slikti uzminēja
        optimizer.zero_grad()                                 # notīra vecos aprēķinus
        loss.backward()                                       # aprēķina, kā mainīt svarus
        optimizer.step()                                      # nomaina svarus

        total_loss = total_loss + loss.item() * len(idx)
        guesses = outputs.argmax(1)                           # klase ar lielāko skaitli
        correct = correct + (guesses == labels).sum().item()
    return total_loss / len(x), correct / len(x)


# ---------------------------------------------------------------
# 5. Prognoze: katram attēlam 43 varbūtības (summā 1)
# ---------------------------------------------------------------
def predict(model, x):
    model.eval()                             # vērtēšanas režīms (Dropout izslēgts)
    parts = []
    with torch.no_grad():                    # nav jāmācās, tāpēc ātrāk
        for start in range(0, len(x), 512):
            outputs = model(to_tensor(x[start:start + 512]))
            parts.append(torch.softmax(outputs, 1).numpy())   # softmax: skaitļi -> varbūtības
    return np.concatenate(parts)


def val_loss_acc(model, x, y):
    # Loss un accuracy validācijas attēliem.
    probs = predict(model, x)
    correct_probs = probs[np.arange(len(y)), y]          # varbūtība, ko modelis deva PAREIZAJAI klasei
    loss = -np.log(correct_probs + 1e-9).mean()          # tā pati formula kā cross_entropy
    accuracy = (probs.argmax(1) == y).mean()
    return float(loss), float(accuracy)
