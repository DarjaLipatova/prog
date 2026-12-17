
import sys
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from load_data import (
    CLASS_NAMES,
    DATA_DIR,
    get_gtsrb_data,
    split_train_val
)

SEED = 42
EPOCHS = 4
BATCH_SIZE = 128

PINK = "#B53673"
LIGHT_PINK = "#FFF0F5"
WHITE = "#FFFFFF"
GREEN = "#248A50"
RED = "#D83C4B"


class SignsDataset(Dataset):

    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

        self.transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        with Image.open(DATA_DIR / row["Path"]) as img:
            image = img.convert("RGB")
            image = self.transform(image)

        return image, int(row["ClassId"])


class SignCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 43)
        )

    def forward(self, x):
        return self.network(x)


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    plt.ion()

    fig = plt.figure(figsize=(12, 9))
    fig.patch.set_facecolor(LIGHT_PINK)

    fig.suptitle(
        "QUEEN Z\nTRAFFIC SIGN RECOGNITION",
        fontsize=23,
        fontweight="bold",
        color=PINK
    )

    status = fig.text(
        0.5, 0.87,
        "Loading GTSRB dataset...",
        ha="center",
        fontsize=13,
        color=PINK
    )

    plt.show(block=False)
    plt.pause(0.1)

    train_df, _ = get_gtsrb_data()
    train_df, val_df = split_train_val(train_df)

    train_df = train_df.iloc[::8]

    train_data = SignsDataset(train_df)
    val_data = SignsDataset(val_df.iloc[::4])

    generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = SignCNN().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    grid = fig.add_gridspec(
        4, 6,
        top=0.82,
        bottom=0.08,
        hspace=0.9,
        wspace=0.8
    )

    loss_ax = fig.add_subplot(grid[0, :3])
    acc_ax = fig.add_subplot(grid[0, 3:])

    image_axes = [
        fig.add_subplot(
            grid[1 + i // 3, (i % 3)*2:(i % 3)*2+2]
        )
        for i in range(9)
    ]

    indices = np.random.default_rng(SEED).choice(
        len(val_data), 9, replace=False
    )

    samples = [val_data[int(i)] for i in indices]

    sample_images = torch.stack(
        [item[0] for item in samples]
    ).to(device)

    sample_labels = [item[1] for item in samples]

    train_losses = []
    val_losses = []
    val_accuracies = []

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        for batch, (images, labels) in enumerate(train_loader):

            if not plt.fignum_exists(fig.number):
                return

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            output = model(images)
            loss = criterion(output, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)

            if batch % 5 == 0:
                status.set_text(
                    f"Epoch {epoch+1}/{EPOCHS} | "
                    f"Batch {batch+1}/{len(train_loader)}"
                )
                fig.canvas.draw_idle()
                plt.pause(0.001)

        train_losses.append(
            total_loss / len(train_data)
        )

        model.eval()

        correct = 0
        total = 0
        validation_loss = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                output = model(images)

                validation_loss += (
                    criterion(output, labels).item()
                    * len(labels)
                )

                predictions = output.argmax(dim=1)

                correct += (
                    predictions == labels
                ).sum().item()

                total += len(labels)

            probabilities = torch.softmax(
                model(sample_images), dim=1
            )

            confidence, predictions = probabilities.max(dim=1)

        accuracy = correct / total * 100

        val_losses.append(validation_loss / total)
        val_accuracies.append(accuracy)

        epochs = range(1, epoch + 2)

        loss_ax.clear()
        loss_ax.plot(
            epochs, train_losses,
            color=PINK, marker="o",
            label="Training"
        )

        loss_ax.plot(
            epochs, val_losses,
            color="#E99ABB", marker="o",
            label="Validation"
        )

        loss_ax.set_title("LOSS", color=PINK)
        loss_ax.set_xlabel("Epoch")
        loss_ax.legend(fontsize=8)
        loss_ax.grid(alpha=0.2)

        acc_ax.clear()
        acc_ax.plot(
            epochs, val_accuracies,
            color=PINK, marker="o",
            linewidth=2
        )

        acc_ax.set_title(
            "VALIDATION ACCURACY",
            color=PINK
        )

        acc_ax.set_xlabel("Epoch")
        acc_ax.set_ylim(0, 100)
        acc_ax.grid(alpha=0.2)

        for i, ax in enumerate(image_axes):

            ax.clear()

            image = sample_images[i].cpu()
            image = image.permute(1, 2, 0).numpy()

            predicted = int(predictions[i].item())
            actual = sample_labels[i]
            percent = confidence[i].item() * 100

            color = GREEN if predicted == actual else RED

            ax.imshow(image)

            ax.set_title(
                f"Prediction: {CLASS_NAMES[predicted]}\n"
                f"Confidence: {percent:.1f}%",
                fontsize=8,
                color=color
            )

            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_color(color)
                spine.set_linewidth(3)

        status.set_text(
            f"EPOCH {epoch+1}/{EPOCHS}  |  "
            f"VALIDATION ACCURACY: {accuracy:.2f}%  |  "
            f"43 CLASSES"
        )

        fig.canvas.draw_idle()
        plt.pause(0.1)

        print(
            f"Epoch {epoch+1}/{EPOCHS}: "
            f"Loss = {train_losses[-1]:.4f}, "
            f"Validation accuracy = {accuracy:.2f}%"
        )

    status.set_text(
        f"TRAINING COMPLETE | "
        f"VALIDATION ACCURACY: {val_accuracies[-1]:.2f}%"
    )

    fig.text(
        0.5, 0.025,
        "Designed by Zanete Zunda",
        ha="center",
        color=PINK,
        fontsize=11
    )

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
