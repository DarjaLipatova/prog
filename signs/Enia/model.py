"""Neliels CNN un kopīga datu sagatavošana Enia GTSRB darbam."""
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_SIZE = 40
MEAN = (0.3403, 0.3121, 0.3214)
STD = (0.2724, 0.2608, 0.2669)


class RoadSignDataset(Dataset):
    def __init__(self, rows, data_dir, roi=True, augment=False):
        self.rows = rows.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.roi = roi
        ops = []
        if augment:
            ops += [
                transforms.RandomAffine(degrees=9, translate=(0.07, 0.07),
                                        scale=(0.92, 1.08), shear=4),
                transforms.ColorJitter(brightness=0.18, contrast=0.18,
                                       saturation=0.12),
            ]
        ops += [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
        self.transform = transforms.Compose(ops)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        with Image.open(self.data_dir / row["Path"]) as source:
            image = source.convert("RGB")
            if self.roi:
                width, height = image.size
                x1 = max(0, min(width - 1, int(row["Roi.X1"])))
                y1 = max(0, min(height - 1, int(row["Roi.Y1"])))
                x2 = max(x1 + 1, min(width, int(row["Roi.X2"]) + 1))
                y2 = max(y1 + 1, min(height, int(row["Roi.Y2"]) + 1))
                image = image.crop((x1, y1, x2, y2))
            tensor = self.transform(image)
        return tensor, int(row["ClassId"])


class SignClassifier(nn.Module):
    """Trīs konvolūciju slāņi ar global pooling vai telpisku klasifikācijas galvu."""
    def __init__(self, batch_norm=True, dropout=0.25, classes=43,
                 architecture="global_pool"):
        super().__init__()

        def stage(in_channels, out_channels, downsample=True):
            layers = [nn.Conv2d(in_channels, out_channels, 3, padding=1,
                                bias=not batch_norm)]
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            if downsample:
                layers.append(nn.MaxPool2d(2))
            return layers

        self.architecture = architecture
        if architecture == "spatial_head":
            self.first_conv = nn.Conv2d(3, 32, kernel_size=3, padding=1)
            self.first_norm = nn.BatchNorm2d(32) if batch_norm else nn.Identity()
            self.features = nn.Sequential(
                *stage(32, 64), *stage(64, 128),
                nn.AdaptiveAvgPool2d((5, 5)), nn.Flatten(),
            )
            self.classifier = nn.Sequential(
                nn.Linear(128 * 5 * 5, 256), nn.ReLU(inplace=True),
                nn.Dropout(dropout), nn.Linear(256, classes),
            )
        else:
            self.first_conv = nn.Conv2d(3, 24, kernel_size=3, padding=1)
            self.first_norm = nn.BatchNorm2d(24) if batch_norm else nn.Identity()
            self.features = nn.Sequential(
                *stage(24, 48), *stage(48, 96, downsample=False),
                nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            )
            self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(96, classes))

    def forward(self, image):
        x = self.first_norm(self.first_conv(image))
        x = torch.relu(x)
        x = nn.functional.max_pool2d(x, 2)
        x = self.features(x)
        return self.classifier(x)


def build_model(config):
    return SignClassifier(batch_norm=config["batch_norm"],
                          dropout=config["dropout"],
                          architecture=config.get("architecture", "global_pool"))
