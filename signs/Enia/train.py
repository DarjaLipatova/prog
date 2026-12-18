"""Pilnais GTSRB treniņš un četru variantu salīdzinājums.

No repozitorija saknes palaid: python signs/Enia/train.py
"""
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "signs"))
from load_data import DATA_DIR, get_gtsrb_data, split_train_val
from model import RoadSignDataset, build_model

HERE = Path(__file__).resolve().parent
SEED, EPOCHS, BATCH_SIZE, WORKERS = 42, 8, 128, 2
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Katrs nākamais variants pārbauda citu datu sagatavošanas vai regularizācijas izvēli.
TRIALS = [
    {"name": "baseline", "roi": False, "augment": False,
     "batch_norm": False, "dropout": 0.0, "balanced": False},
    {"name": "roi_crop", "roi": True, "augment": False,
     "batch_norm": False, "dropout": 0.0, "balanced": False},
    {"name": "roi_augmentation", "roi": True, "augment": True,
     "batch_norm": True, "dropout": 0.20, "balanced": False},
    {"name": "roi_balanced", "roi": True, "augment": True,
     "batch_norm": True, "dropout": 0.30, "balanced": True},
    # Telpiska galva saglabā zīmes elementu izvietojumu; to trenē ilgāk,
    # jo iepriekšējās līknes vēl auga arī pēdējās epohās.
    {"name": "spatial_roi_aug", "roi": True, "augment": True,
     "batch_norm": True, "dropout": 0.30, "balanced": False,
     "architecture": "spatial_head", "epochs": 24},
]


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(rows, config, training):
    dataset = RoadSignDataset(rows, DATA_DIR, roi=config["roi"],
                              augment=training and config["augment"])
    common = {"dataset": dataset, "batch_size": BATCH_SIZE,
              "num_workers": WORKERS}
    if WORKERS:
        common["persistent_workers"] = True
    if training and config["balanced"]:
        counts = rows["ClassId"].value_counts().to_dict()
        sample_weights = [1.0 / counts[int(label)] for label in rows["ClassId"]]
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights), replacement=True,
            generator=torch.Generator().manual_seed(SEED))
        return DataLoader(**common, sampler=sampler)
    generator = torch.Generator().manual_seed(SEED) if training else None
    return DataLoader(**common, shuffle=training, generator=generator)


def one_pass(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, truth, guesses = 0.0, [], []
    started = time.monotonic()
    total_batches = len(loader)
    for batch_no, (images, labels) in enumerate(loader, start=1):
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        loss_sum += float(loss.detach()) * len(labels)
        truth.extend(labels.detach().cpu().tolist())
        guesses.extend(logits.detach().argmax(1).cpu().tolist())
        if training and (batch_no % 20 == 0 or batch_no == total_batches):
            elapsed = time.monotonic() - started
            eta = elapsed / batch_no * (total_batches - batch_no)
            print(f"\r    partija {batch_no:>3}/{total_batches}  "
                  f"{batch_no / total_batches:5.1%}  atlikušas ~{eta / 60:.1f} min",
                  end="", flush=True)
    if training:
        print(flush=True)
    return (loss_sum / len(loader.dataset),
            accuracy_score(truth, guesses),
            f1_score(truth, guesses, average="macro", zero_division=0))


def fit_trial(config, training_rows, validation_rows, device):
    seed_everything()
    train_loader = make_loader(training_rows, config, True)
    val_loader = make_loader(validation_rows, config, False)
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=2, factor=0.5)
    history = {key: [] for key in
               ("train_loss", "val_loss", "train_accuracy", "val_accuracy", "val_macro_f1")}
    best_accuracy, best_epoch, best_state, best_f1 = -1.0, 0, None, 0.0
    epochs = config.get("epochs", EPOCHS)
    began = time.monotonic()

    for epoch in range(1, epochs + 1):
        train_loss, train_acc, _ = one_pass(model, train_loader, device, optimizer)
        val_loss, val_acc, val_f1 = one_pass(model, val_loader, device)
        scheduler.step(val_acc)
        for key, value in (("train_loss", train_loss), ("val_loss", val_loss),
                           ("train_accuracy", train_acc), ("val_accuracy", val_acc),
                           ("val_macro_f1", val_f1)):
            history[key].append(float(value))
        if val_acc > best_accuracy:
            best_accuracy, best_epoch, best_f1 = val_acc, epoch, val_f1
            best_state = {key: tensor.detach().cpu().clone()
                          for key, tensor in model.state_dict().items()}
        print(f"    epohā {epoch}/{epochs}: loss {train_loss:.3f}/{val_loss:.3f}; "
              f"accuracy {train_acc:.3f}/{val_acc:.3f}; val macro F1 {val_f1:.3f}",
              flush=True)

    history["best_epoch"] = best_epoch
    history["best_val_accuracy"] = best_accuracy
    history_path = HERE / f"{config['name']}_history.json"
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    checkpoint = {"state_dict": best_state, "config": config,
                  "best_epoch": best_epoch, "val_accuracy": best_accuracy,
                  "val_macro_f1": best_f1}
    torch.save(checkpoint, HERE / f"{config['name']}.pt")
    return {"experiment": config["name"], "best_epoch": best_epoch,
            "val_accuracy": best_accuracy, "val_macro_f1": best_f1,
            "minutes": round((time.monotonic() - began) / 60, 1)}


def main():
    seed_everything()
    train_rows, _ = get_gtsrb_data()
    train_rows, validation_rows = split_train_val(train_rows, val_fraction=0.2, seed=SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Apmācība: {len(train_rows)} attēli; validācija: {len(validation_rows)}; "
          f"ierīce: {device}", flush=True)
    result_path = HERE / "experiments.csv"
    prior = []
    if result_path.exists():
        with result_path.open(encoding="utf-8", newline="") as handle:
            prior = list(csv.DictReader(handle))
    finished = {str(row["experiment"]) for row in prior}
    results = prior[:]
    pending = [config for config in TRIALS if config["name"] not in finished]
    planned_epochs = sum(config.get("epochs", EPOCHS) for config in pending)
    print(f"Plāns: {len(pending)} jauni eksperimenti, kopā {planned_epochs} epohas. "
          "Testa kopa modeļa izvēlē netiek izmantota.", flush=True)
    for index, config in enumerate(pending, start=1):
        print(f"\nEKSPERIMENTS {index}/{len(pending)} — {config['name']}", flush=True)
        results.append(fit_trial(config, train_rows, validation_rows, device))

    results.sort(key=lambda result: (float(result["val_accuracy"]),
                                     float(result["val_macro_f1"])), reverse=True)
    with result_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    winner = results[0]["experiment"]
    best_checkpoint = torch.load(HERE / f"{winner}.pt", map_location="cpu")
    torch.save(best_checkpoint, HERE / "best_model.pt")
    print("\nEksperimentu kopsavilkums:", flush=True)
    for result in results:
        print(result, flush=True)
    print(f"Labākais pēc validācijas accuracy: {winner}; saglabāts best_model.pt", flush=True)


if __name__ == "__main__":
    main()
