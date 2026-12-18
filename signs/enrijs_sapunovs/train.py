"""GTSRB: CNN treniņš un eksperimenti.   Palaišana:  python train.py   (izveido model.pt un results.json)"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_data import CLASS_NAMES, DATA_DIR, get_gtsrb_data, split_train_val  # noqa: E402

SEED = 42
SIZE = 32
EPOCHS = 10
HERE = Path(__file__).resolve().parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_images(df, size=SIZE):
    """Izgriež zīmi pēc Roi un pārveido uz size×size. Atgriež uint8 masīvu (N, size, size, 3)."""
    out = np.zeros((len(df), size, size, 3), np.uint8)
    rows = zip(df["Path"], df["Roi.X1"], df["Roi.Y1"], df["Roi.X2"], df["Roi.Y2"])
    for i, (path, x1, y1, x2, y2) in enumerate(rows):
        im = Image.open(DATA_DIR / path).convert("RGB").crop((int(x1), int(y1), int(x2) + 1, int(y2) + 1))
        out[i] = np.asarray(im.resize((size, size), Image.Resampling.BILINEAR))
    return out


class Net(nn.Module):
    """3 konvolūcijas bloki (Conv → [BatchNorm] → ReLU → MaxPool) un 2 pilnsavienotie slāņi."""

    def __init__(self, bn=True, drop=0.3):
        super().__init__()
        norm = (lambda c: nn.BatchNorm2d(c)) if bn else (lambda c: nn.Identity())
        self.c1 = nn.Conv2d(3, 32, 3, padding=1)        # pirmais slānis: no tā zīmē feature maps
        self.rest = nn.Sequential(
            norm(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), norm(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), norm(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(drop), nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Dropout(drop), nn.Linear(256, 43))

    def forward(self, x):                                # x: (N, 3, 32, 32), vērtības 0..1
        return self.rest(self.c1((x - 0.5) / 0.5))


def augment(x, g):
    """Nejauša rotācija (±11°), mērogs (±10%), nobīde (±10%) un spilgtums. Spoguļošanas nav."""
    n = x.size(0)

    def rnd(a):
        return ((torch.rand(n, generator=g) * 2 - 1) * a).to(x.device)

    ang, sc, tx, ty = rnd(0.2), 1 + rnd(0.1), rnd(0.1), rnd(0.1)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    bright = (0.7 + 0.6 * torch.rand(n, 1, 1, 1, generator=g)).to(x.device)
    return (x * bright).clamp(0, 1)


@torch.no_grad()
def predict(net, X, bs=512):
    """Klašu varbūtības (N, 43) uint8 attēliem (N, 32, 32, 3)."""
    net.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).permute(0, 3, 1, 2).float().div(255).to(DEV)
        out.append(torch.softmax(net(xb), 1).cpu())
    return torch.cat(out).numpy()


def fit(Xtr, ytr, Xva, yva, epochs, aug=True, bn=True, drop=0.3, weights=False, on_epoch=None):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    net = Net(bn, drop).to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    w = None
    if weights:                                           # retākām klasēm lielāks svars
        cnt = np.bincount(ytr, minlength=43).astype(np.float32)
        w = torch.tensor(cnt.sum() / (43 * cnt)).to(DEV)
    lossf = nn.CrossEntropyLoss(weight=w)
    g = torch.Generator().manual_seed(SEED)
    xt = torch.from_numpy(Xtr).permute(0, 3, 1, 2).contiguous()
    yt = torch.from_numpy(np.asarray(ytr)).long()
    hist = {"loss": [], "acc": [], "val_loss": [], "val_acc": []}
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), generator=g)
        total = hit = 0.0
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            xb = xt[idx].to(DEV).float() / 255
            yb = yt[idx].to(DEV)
            if aug:
                xb = augment(xb, g)
            out = net(xb)
            loss = lossf(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            hit += (out.argmax(1) == yb).sum().item()
        vp = predict(net, Xva)
        hist["loss"].append(total / len(xt))
        hist["acc"].append(hit / len(xt))
        hist["val_loss"].append(float(-np.log(vp[np.arange(len(yva)), yva] + 1e-9).mean()))
        hist["val_acc"].append(float((vp.argmax(1) == yva).mean()))
        if on_epoch:
            on_epoch(ep, net, hist)
    return net, hist


EXPERIMENTS = [
    ("1. Bāze: 3 Conv slāņi", dict(aug=False, bn=False, drop=0.0, weights=False)),
    ("2. + augmentācija", dict(aug=True, bn=False, drop=0.0, weights=False)),
    ("3. + BatchNorm", dict(aug=True, bn=True, drop=0.0, weights=False)),
    ("4. + Dropout 0,3", dict(aug=True, bn=True, drop=0.3, weights=False)),
    ("5. + klašu svari", dict(aug=True, bn=True, drop=0.3, weights=True)),
]


def main():
    t0 = time.time()
    train_df, _ = get_gtsrb_data()                       # testa kopu šeit neaiztiek
    train_df, val_df = split_train_val(train_df)         # seed=42, dala pa sērijām
    print("Ielādē attēlus...", flush=True)
    Xtr, ytr = load_images(train_df), train_df["ClassId"].values
    Xva, yva = load_images(val_df), val_df["ClassId"].values
    print(f"Treniņam {len(Xtr)}, validācijai {len(Xva)} attēli ({time.time() - t0:.0f}s). Ierīce: {DEV}", flush=True)
    exps, best = [], None
    for name, cfg in EXPERIMENTS:
        net, hist = fit(Xtr, ytr, Xva, yva, EPOCHS, **cfg)
        val = hist["val_acc"][-1]
        exps.append({"name": name, "cfg": cfg, "hist": hist, "val_acc": val})
        print(f"{name:26s} val acc {val:.4f}  val loss {hist['val_loss'][-1]:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if best is None or val > best[0]:
            best = (val, len(exps) - 1)
            torch.save(net.state_dict(), HERE / "model.pt")
    (HERE / "results.json").write_text(json.dumps({"experiments": exps, "best": best[1]}), encoding="utf-8")
    print(f"Labākais: {exps[best[1]]['name']} (val acc {best[0]:.4f}). Saglabāts model.pt un results.json")


if __name__ == "__main__":
    main()
