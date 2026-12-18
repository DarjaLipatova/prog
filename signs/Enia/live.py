"""Īss GTSRB CNN treniņš ar atjaunojamu logu; testa kopa netiek ielādēta."""
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "signs"))
from load_data import CLASS_NAMES, DATA_DIR, get_gtsrb_data, split_train_val
from model import RoadSignDataset, build_model

SEED, EPOCHS, BATCH = 42, 3, 128
QUICK_CONFIG = {"roi": True, "augment": True, "batch_norm": True, "dropout": 0.2}
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    train_rows, _ = get_gtsrb_data()
    train_rows, val_rows = split_train_val(train_rows, seed=SEED)
    # Izlase no visa saraksta, nevis tā pirmās daļas, lai aptvertu klašu dažādību.
    quick_train = train_rows.iloc[::8].reset_index(drop=True)
    quick_val = val_rows.iloc[::8].reset_index(drop=True)
    train_set = RoadSignDataset(quick_train, DATA_DIR, roi=True, augment=True)
    val_set = RoadSignDataset(quick_val, DATA_DIR, roi=True, augment=False)
    train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True,
                              generator=torch.Generator().manual_seed(SEED), num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(QUICK_CONFIG).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)
    criterion = torch.nn.CrossEntropyLoss()

    rng = np.random.default_rng(SEED)
    chosen = rng.choice(len(quick_val), size=min(9, len(quick_val)), replace=False)
    # Kompaktāks logs, lai validācijas piemēru attēli ietilptu arī parastā ekrānā.
    fig = plt.figure(figsize=(13, 6))
    layout = fig.add_gridspec(2, 2, height_ratios=(0.75, 1.25))
    loss_ax, accuracy_ax = fig.add_subplot(layout[0, 0]), fig.add_subplot(layout[0, 1])
    signs_ax = fig.add_subplot(layout[1, :])
    losses, val_losses, val_accuracies = [], [], []
    plt.ion()
    fig.show()
    plt.pause(0.1)

    for epoch in range(1, EPOCHS + 1):
        started = time.monotonic()
        model.train()
        sum_loss, seen = 0.0, 0
        for batch_no, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            sum_loss += float(loss.detach()) * len(labels)
            seen += len(labels)
            print(f"\rEpohā {epoch}/{EPOCHS}: partija {batch_no}/{len(train_loader)}",
                  end="", flush=True)
        losses.append(sum_loss / seen)

        model.eval()
        v_loss_sum, v_count, v_correct = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in DataLoader(val_set, batch_size=BATCH, shuffle=False):
                logits = model(images.to(device))
                v_loss_sum += float(criterion(logits, labels.to(device))) * len(labels)
                v_count += len(labels)
                v_correct += int((logits.argmax(1).cpu() == labels).sum())
        val_losses.append(v_loss_sum / v_count)
        val_accuracies.append(v_correct / v_count)

        loss_ax.clear()
        loss_ax.plot(losses, marker="o", label="Treniņš")
        loss_ax.plot(val_losses, marker="o", label="Validācija")
        loss_ax.set_title("Loss"); loss_ax.set_xlabel("Epohas"); loss_ax.legend()
        accuracy_ax.clear()
        accuracy_ax.plot(val_accuracies, marker="o", color="teal")
        accuracy_ax.set_ylim(0, 1); accuracy_ax.set_title("Validācijas accuracy")
        accuracy_ax.set_xlabel(f"Epohas (pašlaik {epoch}/{EPOCHS})")

        signs_ax.clear()
        signs_ax.axis("off")
        signs_ax.set_title("Validācijas piemēri: zaļš = pareizi, sarkans = kļūda")
        for position, row_index in enumerate(chosen):
            row = quick_val.iloc[int(row_index)]
            image, truth = val_set[int(row_index)]
            with torch.no_grad():
                probs = torch.softmax(model(image.unsqueeze(0).to(device))[0], dim=0)
            guess = int(probs.argmax())
            confidence = float(probs[guess])
            with Image.open(DATA_DIR / row["Path"]) as original:
                shown = original.convert("RGB").copy()
            axis = signs_ax.inset_axes([0.01 + position * 0.109, 0.08, 0.10, 0.82])
            axis.imshow(shown)
            axis.set_xticks([]); axis.set_yticks([])
            color = "#16833b" if guess == truth else "#cf3030"
            axis.set_title(f"{CLASS_NAMES[guess]}\n{confidence:.0%}", color=color, fontsize=8)
            for spine in axis.spines.values():
                spine.set_edgecolor(color); spine.set_linewidth(3)
        fig.suptitle(f"Ceļa zīmju modeļa demonstrācija — {epoch}. epoha")
        fig.tight_layout()
        fig.canvas.draw_idle(); plt.pause(0.1)
        print(f" — train loss {losses[-1]:.3f}, val loss {val_losses[-1]:.3f}, "
              f"val accuracy {val_accuracies[-1]:.1%}, {time.monotonic()-started:.1f} s",
              flush=True)

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
