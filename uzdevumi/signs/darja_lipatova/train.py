import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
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
NUM_CLASSES = 43


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_pil_image(img: Image.Image, rng: random.Random) -> Image.Image:
    """Vieglas augmentācijas bez horizontālās spoguļošanas, lai nesajauktu virziena zīmes."""
    angle = rng.uniform(-12.0, 12.0)
    img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=(128, 128, 128))
    if rng.random() < 0.5:
        factor = rng.uniform(0.8, 1.2)
        arr = np.asarray(img, dtype=np.float32) * factor
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img


class GtsrbDataset(Dataset):
    def __init__(self, df, data_dir: Path, img_size: int = 32, augment: bool = False, seed: int = SEED):
        self.paths = df["Path"].tolist()
        self.labels = df["ClassId"].astype(int).tolist()
        self.data_dir = data_dir
        self.img_size = img_size
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.data_dir / self.paths[idx]) as img:
            img = img.convert("RGB")
            if self.augment:
                img = augment_pil_image(img, self.rng)
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)))
        return tensor, self.labels[idx]


class BaselineCNN(nn.Module):
    """Bāzes CNN ar 2 konvolūcijas slāņiem."""

    def __init__(self, img_size: int = 32, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        feat_dim = 64 * (img_size // 4) * (img_size // 4)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


class ImprovedCNN(nn.Module):
    """Uzlabots CNN ar BatchNorm, 3 konvolūcijas blokiem un Dropout."""

    def __init__(self, img_size: int = 40, num_classes: int = NUM_CLASSES, dropout: float = 0.35):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        pooled = img_size // 8
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * pooled * pooled, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def train_and_eval_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    save_best_path: Path | None = None,
):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    best_val_acc = -1.0
    best_state = None

    for _ in range(epochs):
        model.train()
        tr_loss_sum = 0.0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            tr_loss_sum += loss.item() * x_b.size(0)

        scheduler.step()
        tr_loss = tr_loss_sum / max(1, len(train_loader.dataset))

        model.eval()
        va_loss_sum = 0.0
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v, y_v = x_v.to(device), y_v.to(device)
                logits = model(x_v)
                loss = criterion(logits, y_v)
                va_loss_sum += loss.item() * x_v.size(0)
                all_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
                all_targets.extend(y_v.cpu().numpy().tolist())

        va_loss = va_loss_sum / max(1, len(val_loader.dataset))
        va_acc = accuracy_score(all_targets, all_preds)
        va_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

        history["train_loss"].append(round(float(tr_loss), 5))
        history["val_loss"].append(round(float(va_loss), 5))
        history["val_acc"].append(round(float(va_acc), 5))
        history["val_macro_f1"].append(round(float(va_f1), 5))

        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if save_best_path is not None:
            torch.save(best_state, save_best_path)

    return best_val_acc, history


def main() -> None:
    set_seed(SEED)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(__file__).resolve().parent

    train_full, _ = get_gtsrb_data()
    tr_df, va_df = split_train_val(train_full, seed=SEED)

    experiments = []

    # 1. Bāzes modelis (32x32, bez augmentācijām)
    set_seed(SEED)
    g1 = torch.Generator().manual_seed(SEED)
    tr_l1 = DataLoader(GtsrbDataset(tr_df, DATA_DIR, 32, augment=False, seed=SEED), batch_size=128, shuffle=True, generator=g1)
    va_l1 = DataLoader(GtsrbDataset(va_df, DATA_DIR, 32, augment=False, seed=SEED), batch_size=256, shuffle=False)
    base_acc, _ = train_and_eval_model(BaselineCNN(32, NUM_CLASSES).to(device), tr_l1, va_l1, epochs=10, lr=1e-3, device=device)
    experiments.append({"name": "1. Bāzes CNN (32x32)", "val_acc": round(base_acc, 4)})
    print(f"Eksperiments 1 (Bāzes CNN) Val Acc: {base_acc:.4f}")

    # 2. + BatchNorm & Dropout (32x32)
    set_seed(SEED)
    g2 = torch.Generator().manual_seed(SEED)
    tr_l2 = DataLoader(GtsrbDataset(tr_df, DATA_DIR, 32, augment=False, seed=SEED), batch_size=128, shuffle=True, generator=g2)
    va_l2 = DataLoader(GtsrbDataset(va_df, DATA_DIR, 32, augment=False, seed=SEED), batch_size=256, shuffle=False)
    bn_acc, _ = train_and_eval_model(ImprovedCNN(32, NUM_CLASSES, dropout=0.35).to(device), tr_l2, va_l2, epochs=12, lr=1.5e-3, device=device)
    experiments.append({"name": "2. + BatchNorm & Dropout (32x32)", "val_acc": round(bn_acc, 4)})
    print(f"Eksperiments 2 (+ BatchNorm & Dropout) Val Acc: {bn_acc:.4f}")

    # 3. + Augmentācija (rotācija, spilgtums, bez spoguļošanas) & 40x40 izšķirtspēja
    set_seed(SEED)
    g3 = torch.Generator().manual_seed(SEED)
    tr_l3 = DataLoader(GtsrbDataset(tr_df, DATA_DIR, 40, augment=True, seed=SEED), batch_size=128, shuffle=True, generator=g3)
    va_l3 = DataLoader(GtsrbDataset(va_df, DATA_DIR, 40, augment=False, seed=SEED), batch_size=256, shuffle=False)
    weights_path = out_dir / "model_weights.pt"
    best_model = ImprovedCNN(40, NUM_CLASSES, dropout=0.35).to(device)
    best_acc, best_history = train_and_eval_model(
        best_model, tr_l3, va_l3, epochs=18, lr=1.5e-3, device=device, save_best_path=weights_path
    )
    experiments.append({"name": "3. + Augmentācija & 40x40 (Labākais)", "val_acc": round(best_acc, 4)})
    print(f"Eksperiments 3 (Labākais modelis) Val Acc: {best_acc:.4f}")

    summary = {
        "seed": SEED,
        "img_size": 40,
        "num_classes": NUM_CLASSES,
        "elapsed_sec": round(time.time() - t0, 1),
        "experiments": experiments,
        "history": best_history,
        "weights_file": weights_path.name,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saglabāts {weights_path.name} un training_summary.json ({summary['elapsed_sec']} s).")


if __name__ == "__main__":
    main()