"""Sabīne Turlaja — CNN, datu sagatavošana un kopīgas treniņa funkcijas."""
import random
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
SEED = 42
SIZE = 32
N_CLASSES = 43
ARTIFACTS = HERE / "data"
WEIGHTS = ARTIFACTS / "best.pt"
HISTORY = ARTIFACTS / "history.json"

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_frames():
    from load_data import CLASS_NAMES, DATA_DIR, get_gtsrb_data, split_train_val
    train, test = get_gtsrb_data()
    train, val = split_train_val(train)  # pasniedzēja dalījums pa sērijām
    if isinstance(CLASS_NAMES, dict):
        names = [str(CLASS_NAMES.get(i, CLASS_NAMES.get(str(i), i))) for i in range(N_CLASSES)]
    else:
        names = list(map(str, CLASS_NAMES))
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), Path(DATA_DIR), names


def image_from_row(row, folder, crop=False, size=SIZE):
    with Image.open(folder / str(row["Path"])) as source:
        im = source.convert("RGB")
    if crop:
        x1 = max(0, int(row["Roi.X1"])); y1 = max(0, int(row["Roi.Y1"]))
        x2 = min(im.width, int(row["Roi.X2"])+1); y2 = min(im.height, int(row["Roi.Y2"])+1)
        if x2 > x1 and y2 > y1:
            im = im.crop((x1, y1, x2, y2))
    return im.resize((size,size), Image.Resampling.BILINEAR)


def prepare(df, folder, crop=False, size=SIZE):
    # Saglabā uint8; normalizācija uz [0,1] notiek katrā batch.
    arrays = np.empty((len(df),size,size,3), dtype=np.uint8)
    for i, (_, row) in enumerate(df.iterrows()):
        arrays[i] = np.asarray(image_from_row(row,folder,crop,size))
    images = torch.from_numpy(arrays).permute(0,3,1,2).contiguous()
    labels = torch.tensor(df["ClassId"].to_numpy(dtype=np.int64))
    return TensorDataset(images, labels)


def loader(data, batch=128, shuffle=False):
    return DataLoader(data, batch_size=batch, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(SEED),
                      pin_memory=torch.cuda.is_available())


class SignCNN(nn.Module):
    """Trīs konvolūciju bloki. Svari vienmēr inicializēti no nulles."""
    def __init__(self, batchnorm=False, dropout=0., deep=False):
        super().__init__()
        channels = (24,48,96) if not deep else (32,64,128)
        layers = []
        prev = 3
        for c in channels:
            layers.append(nn.Conv2d(prev,c,3,padding=1))
            if batchnorm: layers.append(nn.BatchNorm2d(c))
            layers.append(nn.ReLU())
            if deep:
                layers.append(nn.Conv2d(c,c,3,padding=1))
                if batchnorm: layers.append(nn.BatchNorm2d(c))
                layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(2))
            prev=c
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),
            nn.Linear(channels[-1]*16,128),nn.ReLU(),nn.Dropout(dropout),nn.Linear(128,N_CLASSES))

    def forward(self,x):
        return self.classifier(self.features(x))


def make_model(cfg):
    return SignCNN(cfg.get("batchnorm",False), cfg.get("dropout",0.), cfg.get("deep",False))


def augment(x):
    """Neizmanto spoguļošanu. Neliela pagriešana, mērogs, nobīde un gaišums."""
    n=len(x); dev=x.device
    angle=(torch.rand(n,device=dev)-.5)*.24
    scale=.90+torch.rand(n,device=dev)*.20
    matrix=torch.zeros(n,2,3,device=dev)
    matrix[:,0,0]=torch.cos(angle)*scale; matrix[:,1,1]=matrix[:,0,0]
    matrix[:,0,1]=-torch.sin(angle)*scale; matrix[:,1,0]=-matrix[:,0,1]
    matrix[:,:,2]=(torch.rand(n,2,device=dev)-.5)*.14
    grid=F.affine_grid(matrix,x.shape,align_corners=False)
    x=F.grid_sample(x,grid,padding_mode="border",align_corners=False)
    brightness=.78+.44*torch.rand(n,1,1,1,device=dev)
    return (x*brightness).clamp(0,1)


def epoch(model, data, dev, optimizer=None, augmentation=False, on_batch=None):
    training=optimizer is not None
    model.train(training)
    loss_sum=correct=count=0
    criterion=nn.CrossEntropyLoss()
    with torch.set_grad_enabled(training):
        for step,(x,y) in enumerate(data):
            x=x.to(dev,dtype=torch.float32)/255.; y=y.to(dev)
            if training and augmentation: x=augment(x)
            if training: optimizer.zero_grad(set_to_none=True)
            out=model(x); loss=criterion(out,y)
            if training: loss.backward(); optimizer.step()
            count+=len(y); loss_sum+=loss.item()*len(y)
            correct+=int((out.argmax(1)==y).sum().item())
            if on_batch and step%10==0: on_batch(step+1,len(data),loss_sum/count)
    return loss_sum/count,correct/count
