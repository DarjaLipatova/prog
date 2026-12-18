# Gala vērtējums testa kopā un atskaite report/report.html.
#
# Palaišana: python evaluate.py   (pēc train.py - vajag best.pt un results.json)
# Šī ir VIENĪGĀ vieta, kur lieto testa kopu.

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from common import CLASS_NAMES, HERE, get_gtsrb_data, load_images, make_model, predict, to_tensor

REPORT = os.path.join(HERE, "report")
os.makedirs(REPORT, exist_ok=True)


def save(name):
    # Saglabā pašreizējo attēlu mapē report/ un aizver to.
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT, name))
    plt.close()


def show_image(ax, image):
    # Mūsu attēli ir formā (krāsa, augstums, platums), matplotlib grib (augstums, platums, krāsa).
    ax.imshow(image.transpose(1, 2, 0))
    ax.set_xticks([])
    ax.set_yticks([])


def frame(ax, color):
    # Krāsains rāmītis ap attēlu: zaļš = pareizi, sarkans = kļūda.
    for side in ax.spines.values():
        side.set_edgecolor(color)
        side.set_linewidth(5)


# ---------------------------------------------------------------
# 1. Ielādējam labāko modeli un testa attēlus
# ---------------------------------------------------------------
file = open(os.path.join(HERE, "results.json"), encoding="utf-8")
results = json.load(file)
file.close()
best = results["best"]

model = make_model(best["batchnorm"], best["dropout"])
model.load_state_dict(torch.load(os.path.join(HERE, "best.pt")))   # ieliekam iemācītos svarus

train_df, test_df = get_gtsrb_data()
x_test, y_test = load_images(test_df, "test_roi")

probs = predict(model, x_test)          # katram attēlam 43 varbūtības
pred = probs.argmax(1)                  # minējums = klase ar lielāko varbūtību
acc = accuracy_score(y_test, pred)
macro_f1 = f1_score(y_test, pred, average="macro")   # vidējais F1 pa visām 43 klasēm
print("Testa accuracy", round(acc, 4), ", macro F1", round(macro_f1, 4))


# ---------------------------------------------------------------
# 2. 1. attēls: cik attēlu ir katrā klasē
# ---------------------------------------------------------------
counts = train_df["ClassId"].value_counts().sort_index()
plt.figure(figsize=(10, 4))
plt.bar(counts.index, counts.values)
plt.xlabel("Klase")
plt.ylabel("Attēli treniņā")
save("1_classes.png")

# Pa vienai zīmei no katras klases (no testa kopas, jo tā jau ir ielādēta).
fig, axes = plt.subplots(5, 9, figsize=(13, 8))
for k in range(45):
    ax = axes.flat[k]
    ax.axis("off")
    if k < 43:
        first = np.where(y_test == k)[0][0]    # pirmais attēls ar klasi k
        ax.imshow(x_test[first].transpose(1, 2, 0))
        ax.set_title(str(k), fontsize=8)
save("0_examples.png")


# ---------------------------------------------------------------
# 3. 2. attēls: treniņa līknes
# Pārmācīšanās sākas tur, kur validācijas loss vairs nekrītas.
# ---------------------------------------------------------------
history = None
for e in results["experiments"]:
    if e["name"] == best["name"]:
        history = e["history"]
epochs = range(1, len(history["train_loss"]) + 1)
overfit = int(np.argmin(history["val_loss"])) + 1      # epoha ar mazāko validācijas loss

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
left = axes[0]
right = axes[1]
left.plot(epochs, history["train_loss"], "o-", label="treniņa loss")
left.plot(epochs, history["val_loss"], "o-", label="validācijas loss")
left.axvline(overfit, color="red", linestyle="--", label="sākas pārmācīšanās")
left.set_xlabel("Epoha")
left.legend()
right.plot(epochs, history["train_acc"], "k--", label="treniņa acc (" + best["name"] + ")")
for e in results["experiments"]:
    right.plot(epochs, e["history"]["val_acc"], "o-", label=e["name"])
right.set_title("Accuracy (validācija visiem eksperimentiem)")
right.set_xlabel("Epoha")
right.legend()
save("2_curves.png")


# ---------------------------------------------------------------
# 4. 3. attēls: 4x4 testa zīmes ar minējumu
# Izvēlamies 6 tumšākās, 5 mazākās (izplūdušās) un 5 nejaušas.
# ---------------------------------------------------------------
brightness = x_test.mean(axis=(1, 2, 3))       # vidējais pikseļu gaišums katram attēlam
widths = test_df["Width"].to_numpy()           # oriģinālā attēla platums
np.random.seed(42)
picks = list(brightness.argsort()[:6])
picks = picks + list(widths.argsort()[:5])
picks = picks + list(np.random.choice(len(x_test), 5, replace=False))

fig, axes = plt.subplots(4, 4, figsize=(11, 12))
for k in range(16):
    ax = axes.flat[k]
    i = picks[k]
    top = probs[i].argsort()[::-1]             # klases no ticamākās uz mazāk ticamo
    first = top[0]
    second = top[1]
    show_image(ax, x_test[i])
    if first == y_test[i]:
        frame(ax, "green")
    else:
        frame(ax, "red")
    title = CLASS_NAMES[first] + ": " + str(round(probs[i][first] * 100)) + "%\n"
    title = title + CLASS_NAMES[second] + ": " + str(round(probs[i][second] * 100)) + "%"
    ax.set_title(title, fontsize=8)
save("3_grid.png")


# ---------------------------------------------------------------
# 5. 4. attēls: kļūdu matrica 43x43
# Rinda = patiesā klase, kolonna = minējums. Uz diagonāles = pareizi.
# ---------------------------------------------------------------
cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(10, 9))
plt.imshow(np.log1p(cm), cmap="Blues")         # log, lai būtu redzamas arī retas kļūdas
plt.xlabel("Modeļa minējums")
plt.ylabel("Patiesā klase")
save("4_confusion.png")

# 5 biežāk sajauktie pāri: diagonāli nonullējam un 5 reizes ņemam lielāko.
np.fill_diagonal(cm, 0)
confused = []
for k in range(5):
    position = np.unravel_index(cm.argmax(), cm.shape)   # (rinda, kolonna) lielākajam skaitlim
    t = position[0]
    p = position[1]
    confused.append(CLASS_NAMES[t] + " → " + CLASS_NAMES[p] + ": " + str(cm[t, p]) + " reizes")
    cm[t, p] = 0


# ---------------------------------------------------------------
# 6. 5. attēls: ko "redz" pirmā slāņa filtri (STOP zīmei, klase 14)
# ---------------------------------------------------------------
stop_sign = x_test[y_test == 14][0]
with torch.no_grad():
    first_layer = model[0]                              # pirmais Conv2d slānis
    maps = first_layer(to_tensor(stop_sign[None]))[0]   # [None] - pieliek "1 attēls" dimensiju

fig, axes = plt.subplots(1, 9, figsize=(16, 2.4))
show_image(axes[0], stop_sign)
for k in range(8):
    axes[k + 1].imshow(maps[k], cmap="gray")            # gaišs = filtrs šeit kaut ko atrada
    axes[k + 1].set_title("Filtrs " + str(k))
    axes[k + 1].axis("off")
save("5_feature_maps.png")


# ---------------------------------------------------------------
# 7. 6. attēls: 3 kļūdas, kurās modelis bija visdrošākais
# ---------------------------------------------------------------
errors = []
for i in range(len(y_test)):
    if pred[i] != y_test[i]:
        errors.append((probs[i, pred[i]], i))   # (pārliecība, attēla numurs)
errors.sort(reverse=True)

fig, axes = plt.subplots(1, 3, figsize=(10, 4))
worst = []
for k in range(3):
    i = errors[k][1]
    worst.append(i)
    show_image(axes[k], x_test[i])
    title = "Patiesi: " + CLASS_NAMES[y_test[i]] + "\nMinēja: " + CLASS_NAMES[pred[i]]
    title = title + " (" + str(round(probs[i, pred[i]] * 100)) + "%)"
    axes[k].set_title(title, fontsize=9)
save("6_errors.png")


# ---------------------------------------------------------------
# 8. HTML atskaite
# ---------------------------------------------------------------
figures = [
    ("0_examples.png", "Zīmju piemēri", "Pa vienai zīmei no katras no 43 klasēm (1. att.); daudzas ir tumšas vai mazas."),
    ("1_classes.png", "Klašu lielums", "Klases ir nelīdzsvarotas (2. att.), tāpēc skatāmies arī macro F1."),
    ("2_curves.png", "Treniņa līknes",
     "Validācijas loss mazākais ir " + str(overfit) + ". epohā, pēc tās sākas pārmācīšanās (3. att.)."),
    ("3_grid.png", "Zīmju minēšana", "Arī tumšas un mazas zīmes lielākoties atpazītas (4. att.)."),
    ("4_confusion.png", "Kļūdu matrica", "Gandrīz viss ir uz diagonāles; biežāk jauktie pāri ir sarakstā (5. att.)."),
    ("5_feature_maps.png", "Filtru redze",
     "Daži filtri reaģē uz sarkano malu, citi uz balto fonu vai burtiem (6. att.)."),
    ("6_errors.png", "3 drošākās kļūdas", "Kļūdas ir ļoti tumšos vai izplūdušos attēlos (7. att.)."),
]

html = '<!DOCTYPE html><html lang="lv"><head><meta charset="utf-8"><title>Ceļa zīmes</title></head>\n'
html = html + '<body style="font-family:sans-serif; max-width:1000px; margin:auto">\n'
html = html + "<h1>Ceļa zīmju atpazīšana (GTSRB)</h1>\n"
html = html + "<p><b>Testa accuracy: " + str(round(acc * 100, 2)) + "%, macro F1: " + str(round(macro_f1, 4))
html = html + "</b> (modelis: " + best["name"] + ")</p>\n"

# Satura rādītājs ar saitēm
html = html + "<h2>Saturs</h2><ol>\n"
for k in range(len(figures)):
    html = html + '<li><a href="#f' + str(k + 1) + '">' + figures[k][1] + "</a></li>\n"
html = html + "</ol>\n"

# Eksperimentu tabula
html = html + "<h2>Eksperimenti</h2><table border='1' cellpadding='4'><tr><th>Eksperiments</th><th>Val acc</th></tr>\n"
for e in results["experiments"]:
    html = html + "<tr><td>" + e["name"] + "</td><td>" + str(round(e["best_val_acc"], 4)) + "</td></tr>\n"
html = html + "</table>\n"

# Biežāk sajauktās zīmes
html = html + "<h2>Biežāk sajauktās zīmes</h2><ul>\n"
for line in confused:
    html = html + "<li>" + line + "</li>\n"
html = html + "</ul>\n"

# Attēli ar numuriem un secinājumiem
for k in range(len(figures)):
    number = str(k + 1)
    html = html + '<h2 id="f' + number + '">' + number + ". att. " + figures[k][1] + "</h2>\n"
    html = html + '<img src="' + figures[k][0] + '" style="max-width:100%">\n'
    html = html + "<p>" + figures[k][2] + "</p>\n"
html = html + "</body></html>"

file = open(os.path.join(REPORT, "report.html"), "w", encoding="utf-8")
file.write(html)
file.close()
print("Atskaite: report/report.html")
print("Sajauktie pāri:", confused)
