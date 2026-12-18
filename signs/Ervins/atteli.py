import os

import numpy as np
import pandas as pd
from PIL import Image
from dati import ROOT, g


def ieladet(df, nosaukums):
    cache = ROOT / "data" / (nosaukums + "_32_roi.npy")
    if cache.exists():
        return np.load(cache)
    cache.parent.mkdir(exist_ok=True)
    atteli = np.empty((len(df), 32, 32, 3), dtype=np.uint8)
    for i, row in enumerate(df.itertuples(index=False, name=None)):
        w, h, x1, y1, x2, y2, _, path = row
        with Image.open(g.DATA_DIR / path) as im:
            roi = im.crop((x1, y1, min(w, x2+1), min(h, y2+1)))
            atteli[i] = roi.resize((32, 32), Image.Resampling.BILINEAR)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp, atteli)
    tmp.replace(cache)
    return atteli


def dalit():
    if not g.TRAIN_CSV.exists():
        g.download()
    df = pd.read_csv(g.TRAIN_CSV)
    return g.split_train_val(df, seed=42)


if __name__ == "__main__":
    tr, va = dalit()
    print(ieladet(tr, "train").shape, ieladet(va, "val").shape)
