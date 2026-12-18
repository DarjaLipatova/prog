import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from atteli import ieladet
from dati import g

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)


def dati(df, nosaukums):
    raw = ieladet(df, nosaukums)
    x = torch.from_numpy(raw).permute(0, 3, 1, 2).to(DEVICE).float() / 255
    # Kopīgs vidējais RGB kanāliem saglabā krāsu atšķirības.
    std, mean = torch.std_mean(x, dim=(1, 2, 3), keepdim=True)
    y = torch.tensor(df.ClassId.to_numpy(), device=DEVICE, dtype=torch.long)
    return (x - mean) / std.clamp_min(0.04), y


def modelis(bn=False, dropout=False, deep=False):
    layers = []
    channels = 3
    for width in (32, 64, 96):
        for _ in range(2 if deep else 1):
            layers.append(nn.Conv2d(channels, width, 3, padding=1, bias=not bn))
            if bn:
                layers.append(nn.BatchNorm2d(width))
            layers.append(nn.ReLU())
            channels = width
        layers.append(nn.MaxPool2d(2))
    layers.extend([nn.Flatten(), nn.Linear(96 * 4 * 4, 192), nn.ReLU(),
                   nn.Dropout(0.4 if dropout else 0), nn.Linear(192, g.NUM_CLASSES)])
    return nn.Sequential(*layers).to(DEVICE)


def augment(x):
    # ±12 grādi, mēroga un novietojuma maiņa bez spoguļošanas.
    a, s, dx, dy = torch.rand(4, len(x), device=DEVICE) * 2 - 1
    a = a * math.pi / 15
    s = 1 + 0.13 * s
    c, t = a.cos() * s, a.sin() * s
    theta = torch.stack([c, -t, dx * 0.10, t, c, dy * 0.10], 1).view(-1, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


@torch.no_grad()
def prognoze(net, x):
    net.eval()
    return torch.cat([net(batch) for batch in x.split(256)])


def trenet(net, train, val, epochs, update, aug=False):
    x, y = train
    vx, vy = val
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00008)
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        total = torch.zeros(2, device=DEVICE)
        for idx in torch.randperm(len(x), device=DEVICE).split(192):
            batch = x[idx]
            opt.zero_grad(set_to_none=True)
            out = net(augment(batch) if aug else batch)
            loss = F.cross_entropy(out, y[idx])
            loss.backward()
            opt.step()
            total[0] += loss.detach() * len(idx)
            total[1] += (out.argmax(1) == y[idx]).sum()
        schedule.step()
        logits = prognoze(net, vx)
        row = dict(epoch=epoch, loss=total[0].item()/len(x), acc=total[1].item()/len(x),
                   val_loss=F.cross_entropy(logits, vy).item(),
                   val_acc=(logits.argmax(1) == vy).float().mean().item())
        history.append(row)
        update(history, logits)
