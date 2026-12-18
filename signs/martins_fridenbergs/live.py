# Grafiskā vide: ātrs treniņš tiešraidē (~1 minūte).
#
# Palaišana: python live.py
# Lieto katru 8. treniņa attēlu un 8 epohas. Testa kopu NElieto.
# Logā: kreisajā pusē loss un accuracy līknes, labajā 9 zīmes ar modeļa minējumu
# (zaļš rāmītis = pareizi, sarkans = kļūda).

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import CLASS_NAMES, get_gtsrb_data, load_images, make_model, predict, split_train_val
from common import train_epoch, val_loss_acc

EPOCHS = 8

# ---------------------------------------------------------------
# 1. Dati: katrs 8. attēls ([::8])
# Dati ir sakārtoti pa klasēm, tāpēc NEDRĪKST ņemt pirmos N attēlus -
# tad būtu tikai dažas zīmes.
# ---------------------------------------------------------------
train_df, test_df = get_gtsrb_data()
train_df, val_df = split_train_val(train_df, seed=42)
# cache_name - pēc pirmās palaišanas attēli tiek nolasīti no faila daudz ātrāk.
x_train, y_train = load_images(train_df.iloc[::8], "live_train")
x_val, y_val = load_images(val_df.iloc[::4], "live_val")

np.random.seed(42)
shown = np.random.choice(len(x_val), 9, replace=False)   # 9 zīmes, ko rādīsim visu laiku

# ---------------------------------------------------------------
# 2. Modelis
# ---------------------------------------------------------------
torch.manual_seed(42)
model = make_model(batchnorm=True, dropout=0.5)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ---------------------------------------------------------------
# 3. Logs
# plt.ion() ieslēdz interaktīvo režīmu: logs atjaunojas, kamēr kods strādā tālāk.
# Logs sadalīts režģī: kreisajā pusē 2 līknes, labajā 3x3 zīmes.
# ---------------------------------------------------------------
plt.ion()
fig = plt.figure(figsize=(13, 6.5))
ax_loss = fig.add_subplot(2, 2, 1)      # augšā pa kreisi
ax_acc = fig.add_subplot(2, 2, 3)       # apakšā pa kreisi
sign_axes = []
for k in range(9):
    row = k // 3                        # 0, 0, 0, 1, 1, 1, 2, 2, 2
    col = k % 3                         # 0, 1, 2, 0, 1, 2, 0, 1, 2
    position = row * 6 + 4 + col        # vieta 3x6 režģī (labā puse)
    sign_axes.append(fig.add_subplot(3, 6, position))

train_losses = []
val_losses = []
val_accs = []

# ---------------------------------------------------------------
# 4. Treniņš: pēc katras epohas pārzīmējam logu
# ---------------------------------------------------------------
for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc = train_epoch(model, optimizer, x_train, y_train, use_augment=True)
    val_loss, val_acc = val_loss_acc(model, x_val, y_val)
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_accs.append(val_acc)

    # Līknes
    ax_loss.clear()
    ax_loss.plot(train_losses, "o-", label="treniņa loss")
    ax_loss.plot(val_losses, "o-", label="validācijas loss")
    ax_loss.legend()
    ax_acc.clear()
    ax_acc.plot(val_accs, "o-", color="green")
    ax_acc.set_ylim(0, 1)
    ax_acc.set_title("Validācijas accuracy: " + str(round(val_acc * 100, 1)) + "%")

    # 9 zīmes ar minējumu
    probs = predict(model, x_val[shown])
    for k in range(9):
        ax = sign_axes[k]
        i = shown[k]
        guess = probs[k].argmax()
        ax.clear()
        ax.imshow(x_val[i].transpose(1, 2, 0))
        ax.set_xticks([])
        ax.set_yticks([])
        if guess == y_val[i]:
            color = "green"
        else:
            color = "red"
        for side in ax.spines.values():
            side.set_edgecolor(color)
            side.set_linewidth(4)
        ax.set_title(CLASS_NAMES[guess] + "\n" + str(round(probs[k][guess] * 100)) + "%", fontsize=8)

    fig.suptitle("Epoha " + str(epoch) + "/" + str(EPOCHS))
    plt.pause(0.1)                      # ļauj logam pārzīmēties

plt.ioff()
plt.show()                              # logs paliek atvērts, līdz to aizver
