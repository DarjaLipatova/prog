import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset


def _setup_paths() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "load_data.py").is_file():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
        signs_dir = parent / "signs"
        if (signs_dir / "load_data.py").is_file():
            if str(signs_dir) not in sys.path:
                sys.path.insert(0, str(signs_dir))
            return signs_dir
    raise FileNotFoundError("Neizdevās atrast load_data.py.")


SIGNS_ROOT = _setup_paths()
from load_data import CLASS_NAMES, DATA_DIR, get_gtsrb_data, split_train_val  # noqa: E402

SEED = 42
IMG_SIZE = 32
NUM_CLASSES = 43


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LiveSignDataset(Dataset):
    def __init__(self, df, data_dir: Path, img_size: int = IMG_SIZE):
        self.records = list(zip(df["Path"].tolist(), df["ClassId"].astype(int).tolist()))
        self.data_dir = data_dir
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rel_path, label = self.records[idx]
        with Image.open(self.data_dir / rel_path) as img:
            img = img.convert("RGB").resize((self.img_size, self.img_size), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)))
        return tensor, label


class FastLiveCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128 * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def run_live() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_full, _ = get_gtsrb_data()
    tr_split, va_split = split_train_val(train_full, seed=SEED)

    # Katrs 8. ieraksts (neņem pirmos N, jo dati ir sakārtoti pa klasēm)
    tr_sub = tr_split.iloc[::8].reset_index(drop=True)
    va_sub = va_split.iloc[::8].reset_index(drop=True)

    train_ds = LiveSignDataset(tr_sub, DATA_DIR)
    val_ds = LiveSignDataset(va_sub, DATA_DIR)

    gen = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    model = FastLiveCNN(NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)

    sample_indices = list(range(min(9, len(val_ds))))
    sample_tensors = torch.stack([val_ds[i][0] for i in sample_indices]).to(device)
    sample_labels = [val_ds[i][1] for i in sample_indices]

    plt.ion()
    fig = plt.figure(figsize=(13, 7))
    left_gs = fig.add_gridspec(2, 1, left=0.06, right=0.43, top=0.90, bottom=0.10, hspace=0.35)
    right_gs = fig.add_gridspec(3, 3, left=0.48, right=0.98, top=0.90, bottom=0.08, wspace=0.25, hspace=0.55)
    ax_loss = fig.add_subplot(left_gs[0, 0])
    ax_acc = fig.add_subplot(left_gs[1, 0])
    sample_axes = [fig.add_subplot(right_gs[i // 3, i % 3]) for i in range(9)]

    epochs_ran = []
    train_losses = []
    val_accs = []
    num_epochs = 6

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            out = model(x_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x_b.size(0)

        avg_loss = running_loss / max(1, len(train_ds))

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v, y_v = x_v.to(device), y_v.to(device)
                preds = model(x_v).argmax(dim=1)
                correct += (preds == y_v).sum().item()
                total += y_v.size(0)

        val_acc = (correct / max(1, total)) * 100.0
        epochs_ran.append(epoch)
        train_losses.append(avg_loss)
        val_accs.append(val_acc)

        with torch.no_grad():
            probs = torch.softmax(model(sample_tensors), dim=1).cpu().numpy()

        ax_loss.clear()
        ax_loss.plot(epochs_ran, train_losses, marker="o", color="#1f77b4")
        ax_loss.set_title("Treniņa loss")
        ax_loss.set_xlabel("Epoha")
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(True, alpha=0.3)

        ax_acc.clear()
        ax_acc.plot(epochs_ran, val_accs, marker="s", color="#2ca02c")
        ax_acc.set_title("Validācijas precizitāte (%)")
        ax_acc.set_xlabel("Epoha")
        ax_acc.set_ylabel("Precizitāte (%)")
        ax_acc.set_ylim(0, 105)
        ax_acc.grid(True, alpha=0.3)

        for idx, ax in enumerate(sample_axes):
            ax.clear()
            img_disp = (sample_tensors[idx].cpu().numpy().transpose(1, 2, 0) * 0.5 + 0.5).clip(0, 1)
            p_vec = probs[idx]
            pred_cls = int(np.argmax(p_vec))
            conf = float(p_vec[pred_cls]) * 100.0
            true_cls = sample_labels[idx]
            is_ok = pred_cls == true_cls
            border_color = "#2ca02c" if is_ok else "#d62728"

            ax.imshow(img_disp)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(3.0)

            short_pred = CLASS_NAMES[pred_cls][:18]
            ax.set_title(f"{short_pred} ({conf:.0f}%)", fontsize=8, color=border_color)

        fig.suptitle(f"GTSRB tiešraides treniņš — Epoha {epoch}/{num_epochs} (Val Acc: {val_acc:.1f}%)", fontsize=12)
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.1)

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    run_live()
