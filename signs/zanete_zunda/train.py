
# GTSRB Traffic Sign Recognition
# Autore: Zanete Zunda
# Latvijas Universitate

import sys
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
REPORT = BASE / "report"
MODEL_FILE = BASE / "best_model.pt"

sys.path.insert(0, str(BASE.parent))

from load_data import (
    CLASS_NAMES,
    DATA_DIR,
    get_gtsrb_data,
    split_train_val
)

SEED = 42
IMAGE_SIZE = 32
BATCH_SIZE = 128
EPOCHS = 15
NUM_CLASSES = 43

BG = "#FFF0F5"
PINK = "#D85A94"
DARK = "#B83E77"
GREEN = "#248A50"


# Reproducējamība
def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# Procesora izvēle
def get_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# Attēlu ielāde atmiņā
def load_images(dataframe):

    images = np.empty(
        (len(dataframe), IMAGE_SIZE, IMAGE_SIZE, 3),
        dtype=np.uint8
    )

    labels = dataframe["ClassId"].to_numpy(
        dtype=np.int64
    )

    for i, path in enumerate(dataframe["Path"]):

        with Image.open(DATA_DIR / path) as image:

            image = image.convert("RGB")

            image = image.resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                Image.Resampling.BILINEAR
            )

            images[i] = np.asarray(image)

    return images, labels


# Datu sagatavošana
class SignsDataset(Dataset):

    def __init__(
        self,
        images,
        labels,
        augmentation=False
    ):

        self.images = images
        self.labels = labels

        steps = []

        if augmentation:

            steps.extend([
                transforms.RandomAffine(
                    degrees=12,
                    translate=(0.08, 0.08),
                    scale=(0.9, 1.1),
                    interpolation=(
                        transforms.InterpolationMode.BILINEAR
                    )
                ),

                transforms.ColorJitter(
                    brightness=0.25,
                    contrast=0.25,
                    saturation=0.15
                )
            ])

        steps.extend([
            transforms.ToTensor(),

            transforms.Normalize(
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5)
            )
        ])

        self.transform = transforms.Compose(steps)


    def __len__(self):

        return len(self.labels)


    def __getitem__(self, index):

        image = Image.fromarray(
            self.images[index]
        )

        image = self.transform(image)

        label = int(self.labels[index])

        return image, label


# CNN modelis
class SignCNN(nn.Module):

    def __init__(
        self,
        batchnorm=False,
        dropout=0.0,
        deeper=False
    ):

        super().__init__()

        layers = []

        channels = [3, 32, 64, 128]

        for i in range(3):

            input_channels = channels[i]
            output_channels = channels[i + 1]

            layers.append(
                nn.Conv2d(
                    input_channels,
                    output_channels,
                    kernel_size=3,
                    padding=1
                )
            )

            if batchnorm:

                layers.append(
                    nn.BatchNorm2d(output_channels)
                )

            layers.append(nn.ReLU())

            # Papildu konvolūcijas slāņi
            if deeper:

                layers.append(
                    nn.Conv2d(
                        output_channels,
                        output_channels,
                        kernel_size=3,
                        padding=1
                    )
                )

                if batchnorm:

                    layers.append(
                        nn.BatchNorm2d(output_channels)
                    )

                layers.append(nn.ReLU())

            layers.append(nn.MaxPool2d(2))

        self.features = nn.Sequential(*layers)

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128 * 4 * 4,
                256
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(256, NUM_CLASSES)
        )


    def forward(self, x):

        x = self.features(x)

        return self.classifier(x)


# Viena treniņa vai validācijas epoha
def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            if training:

                optimizer.zero_grad()

            output = model(images)

            loss = criterion(output, labels)

            if training:

                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)

            predicted = output.argmax(dim=1)

            correct += (
                predicted == labels
            ).sum().item()

            total += len(labels)

    return (
        total_loss / total,
        correct / total
    )


# Iespējamās pārmācīšanās sākums
def find_overfitting(history):

    val_loss = history["val_loss"]
    train_loss = history["train_loss"]

    for i in range(2, len(val_loss)):

        if (
            val_loss[i] > val_loss[i - 1]
            > val_loss[i - 2]

            and train_loss[i] < train_loss[i - 1]
            < train_loss[i - 2]
        ):

            return i

    return None


# Treniņa līknes
def plot_history(history, name):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5),
        facecolor=BG
    )

    epochs = range(
        1,
        len(history["train_loss"]) + 1
    )

    axes[0].plot(
        epochs,
        history["train_loss"],
        color=DARK,
        marker="o",
        label="Training loss"
    )

    axes[0].plot(
        epochs,
        history["val_loss"],
        color=PINK,
        marker="o",
        label="Validation loss"
    )

    axes[0].set_title("Loss")

    axes[1].plot(
        epochs,
        np.array(history["train_acc"]) * 100,
        color=DARK,
        marker="o",
        label="Training accuracy"
    )

    axes[1].plot(
        epochs,
        np.array(history["val_acc"]) * 100,
        color=GREEN,
        marker="o",
        label="Validation accuracy"
    )

    axes[1].set_title("Accuracy")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)

    overfit = find_overfitting(history)

    if overfit is not None:

        for ax in axes:

            ax.axvline(
                overfit,
                color="#D83C4B",
                linestyle="--",
                label="Possible overfitting"
            )

    for ax in axes:

        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)

    fig.suptitle(
        name,
        fontsize=18,
        color=DARK
    )

    fig.tight_layout()

    fig.savefig(
        REPORT / "training_curves.png",
        dpi=170,
        bbox_inches="tight"
    )

    plt.close(fig)


# Klašu sadalījuma diagramma
def plot_classes(labels):

    counts = np.bincount(
        labels,
        minlength=NUM_CLASSES
    )

    fig, ax = plt.subplots(
        figsize=(15, 6),
        facecolor=BG
    )

    ax.bar(
        range(NUM_CLASSES),
        counts,
        color=PINK
    )

    ax.set_xticks(range(NUM_CLASSES))

    ax.set_xlabel("Klases ID")
    ax.set_ylabel("Attēlu skaits")

    ax.set_title(
        "GTSRB klašu sadalījums",
        color=DARK,
        fontsize=17
    )

    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        REPORT / "class_distribution.png",
        dpi=170
    )

    plt.close(fig)


# Attēlu piemēri no visām 43 klasēm
def plot_samples(images, labels):

    rng = np.random.default_rng(SEED)

    fig, axes = plt.subplots(
        9, 5,
        figsize=(13, 21),
        facecolor=BG
    )

    axes = axes.flatten()

    for ax in axes:
        ax.axis("off")

    for class_id in range(NUM_CLASSES):

        indices = np.where(
            labels == class_id
        )[0]

        if len(indices) == 0:
            continue

        selected = rng.choice(
            indices,
            size=min(3, len(indices)),
            replace=False
        )

        combined = np.concatenate(
            [images[i] for i in selected],
            axis=1
        )

        axes[class_id].imshow(combined)

        axes[class_id].set_title(
            f"{class_id}: {CLASS_NAMES[class_id]}",
            fontsize=8,
            wrap=True
        )

    fig.suptitle(
        "Visas 43 ceļa zīmju klases",
        color=DARK,
        fontsize=20
    )

    fig.tight_layout()

    fig.savefig(
        REPORT / "class_samples.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# Eksperimentu rezultātu diagramma
def plot_experiments(results):

    names = [r["name"] for r in results]

    accuracies = [
        r["best_val_accuracy"] * 100
        for r in results
    ]

    fig, ax = plt.subplots(
        figsize=(12, 6),
        facecolor=BG
    )

    bars = ax.bar(
        names,
        accuracies,
        color=["#E9A0C2", PINK, DARK, GREEN]
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4
    )

    ax.set_ylim(0, 105)

    ax.set_ylabel(
        "Validation accuracy (%)"
    )

    ax.set_title(
        "CNN eksperimentu salīdzinājums",
        color=DARK,
        fontsize=18
    )

    ax.tick_params(
        axis="x",
        labelrotation=15
    )

    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        REPORT / "experiments.png",
        dpi=170
    )

    plt.close(fig)


# Galvenā apmācības funkcija
def main():

    set_seed()

    REPORT.mkdir(exist_ok=True)

    device = get_device()

    print("QUEEN Z | GTSRB")
    print("Device:", device)
    print("Ielādē datus...")

    train_df, _ = get_gtsrb_data()

    train_df, val_df = split_train_val(
        train_df
    )

    print("Treniņa attēli:", len(train_df))
    print("Validācijas attēli:", len(val_df))

    train_images, train_labels = load_images(
        train_df
    )

    val_images, val_labels = load_images(
        val_df
    )

    plot_classes(train_labels)

    plot_samples(
        train_images,
        train_labels
    )

    val_data = SignsDataset(
        val_images,
        val_labels
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    experiments = [

        {
            "name": "Baseline CNN",
            "batchnorm": False,
            "augmentation": False,
            "dropout": 0.0,
            "deeper": False
        },

        {
            "name": "+ BatchNorm",
            "batchnorm": True,
            "augmentation": False,
            "dropout": 0.0,
            "deeper": False
        },

        {
            "name": "+ Augmentation",
            "batchnorm": True,
            "augmentation": True,
            "dropout": 0.0,
            "deeper": False
        },

        {
            "name": "+ Dropout and deeper CNN",
            "batchnorm": True,
            "augmentation": True,
            "dropout": 0.35,
            "deeper": True
        }
    ]

    results = []

    best_accuracy = -1.0
    best_history = None
    best_name = None

    for number, config in enumerate(
        experiments, 1
    ):

        set_seed()

        print("\n" + "=" * 50)

        print(
            f"EKSPERIMENTS {number}/4: "
            f"{config['name']}"
        )

        train_data = SignsDataset(
            train_images,
            train_labels,
            augmentation=config["augmentation"]
        )

        generator = torch.Generator()
        generator.manual_seed(SEED)

        train_loader = DataLoader(
            train_data,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator,
            num_workers=0
        )

        model_config = {
            "batchnorm": config["batchnorm"],
            "dropout": config["dropout"],
            "deeper": config["deeper"]
        }

        model = SignCNN(
            **model_config
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.001,
            weight_decay=0.0001
        )

        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=EPOCHS
            )
        )

        criterion = nn.CrossEntropyLoss()

        history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": []
        }

        experiment_best = -1
        best_epoch = 0

        start = time.perf_counter()

        for epoch in range(1, EPOCHS + 1):

            train_loss, train_acc = run_epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer
            )

            val_loss, val_acc = run_epoch(
                model,
                val_loader,
                criterion,
                device
            )

            scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            if val_acc > experiment_best:

                experiment_best = val_acc
                best_epoch = epoch

            # Saglabā labāko modeli pēc validācijas
            if val_acc > best_accuracy:

                best_accuracy = val_acc
                best_name = config["name"]

                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "config": model_config,
                        "name": best_name,
                        "epoch": epoch,
                        "val_accuracy": val_acc
                    },
                    MODEL_FILE
                )

            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Train loss: {train_loss:.4f} | "
                f"Train acc: {train_acc:.2%} | "
                f"Val loss: {val_loss:.4f} | "
                f"Val acc: {val_acc:.2%}",
                flush=True
            )

            plot_history(
                history,
                config["name"]
            )

        duration = time.perf_counter() - start

        results.append({
            "name": config["name"],
            "settings": config,
            "best_val_accuracy": experiment_best,
            "best_epoch": best_epoch,
            "duration_seconds": duration,
            "overfitting_epoch": find_overfitting(history),
            "history": history
        })

        if config["name"] == best_name:

            best_history = history

        (REPORT / "training_results.json").write_text(
            json.dumps(
                results,
                indent=4,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        plot_experiments(results)

        print(
            f"Labākā validācijas precizitāte: "
            f"{experiment_best:.2%}"
        )

    plot_history(
        best_history,
        best_name
    )

    print("\n" + "=" * 50)
    print("APMĀCĪBA PABEIGTA!")
    print("Labākais modelis:", best_name)
    print(f"Validation accuracy: {best_accuracy:.2%}")
    print("Modelis saglabāts:", MODEL_FILE)
    print("Diagrammas saglabātas:", REPORT)


if __name__ == "__main__":

    main()
