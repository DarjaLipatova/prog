import html
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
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
from load_data import CLASS_NAMES, DATA_DIR, get_gtsrb_data  # noqa: E402
from train import ImprovedCNN, NUM_CLASSES, SEED, set_seed  # noqa: E402


class TestGtsrbDataset(Dataset):
    def __init__(self, df, data_dir: Path, img_size: int = 40):
        self.paths = df["Path"].tolist()
        self.labels = df["ClassId"].astype(int).tolist()
        self.data_dir = data_dir
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.data_dir / self.paths[idx]) as img:
            img_rgb = img.convert("RGB")
            disp_arr = np.asarray(img_rgb.resize((64, 64), Image.BILINEAR), dtype=np.uint8)
            resized = img_rgb.resize((self.img_size, self.img_size), Image.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)))
        return tensor, self.labels[idx], disp_arr


def plot_training_curves(history: dict, out_png: Path) -> int:
    epochs = list(range(1, len(history["train_loss"]) + 1))
    val_losses = history["val_loss"]
    min_val_epoch = int(np.argmin(val_losses)) + 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(epochs, history["train_loss"], marker="o", label="Treniņa loss")
    ax1.plot(epochs, val_losses, marker="s", label="Validācijas loss")
    ax1.axvline(min_val_epoch, color="crimson", linestyle="--", label=f"Min val loss (epoha {min_val_epoch})")
    ax1.set_title("Treniņa un validācijas loss")
    ax1.set_xlabel("Epoha")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    val_acc_pct = [v * 100.0 for v in history["val_acc"]]
    ax2.plot(epochs, val_acc_pct, marker="s", color="seagreen", label="Validācijas precizitāte (%)")
    ax2.axvline(min_val_epoch, color="crimson", linestyle="--", label=f"Min val loss (epoha {min_val_epoch})")
    ax2.set_title("Validācijas precizitāte pa epohām")
    ax2.set_xlabel("Epoha")
    ax2.set_ylabel("Precizitāte (%)")
    ax2.set_ylim(0, 105)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    return min_val_epoch


def plot_prediction_grid(disp_images, y_true, y_pred, probs, out_png: Path) -> None:
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(y_true), size=min(9, len(y_true)), replace=False)

    fig, axes = plt.subplots(3, 3, figsize=(11, 11))
    for ax, idx in zip(axes.flat, indices):
        p_vec = probs[idx]
        top2 = np.argsort(p_vec)[::-1][:2]
        c1, c2 = int(top2[0]), int(top2[1])
        ok = int(y_pred[idx]) == int(y_true[idx])
        color = "seagreen" if ok else "crimson"

        ax.imshow(disp_images[idx])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(3.5)

        n1 = CLASS_NAMES[c1][:16]
        n2 = CLASS_NAMES[c2][:16]
        ax.set_xlabel(f"{n1}: {p_vec[c1]*100:.0f}%, {n2}: {p_vec[c2]*100:.0f}%", fontsize=8.5, color=color)
        ax.set_title(f"Patiesā: {CLASS_NAMES[int(y_true[idx])][:18]}", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, out_png: Path) -> list[tuple[int, int, int]]:
    fig, ax = plt.subplots(figsize=(13, 13))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, include_values=False)
    ax.set_title("43×43 kļūdu matrica (testa kopa)")
    ax.set_xlabel("Prognozētā klase (0–42)")
    ax.set_ylabel("Patiesā klase (0–42)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)

    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    flat_top = np.argsort(cm_off.ravel())[::-1][:5]
    pairs = []
    for pos in flat_top:
        r, c = divmod(int(pos), cm.shape[1])
        count = int(cm_off[r, c])
        if count > 0:
            pairs.append((r, c, count))
    return pairs


def plot_feature_maps(model: ImprovedCNN, sample_tensor: torch.Tensor, disp_img: np.ndarray, device: torch.device, out_png: Path) -> None:
    model.eval()
    with torch.no_grad():
        fmap = model.features[0](sample_tensor.unsqueeze(0).to(device)).squeeze(0).cpu().numpy()

    n_maps = min(8, fmap.shape[0])
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    axes_flat = axes.flat

    axes_flat[0].imshow(disp_img)
    axes_flat[0].set_title("Ieejas zīme", fontsize=9)
    axes_flat[0].set_xticks([])
    axes_flat[0].set_yticks([])

    for i in range(n_maps):
        ax = axes_flat[i + 1]
        fm = fmap[i]
        fm_norm = (fm - fm.min()) / (fm.max() - fm.min() + 1e-8)
        ax.imshow(fm_norm, cmap="gray")
        ax.set_title(f"Filtrs #{i + 1}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    for j in range(n_maps + 1, len(axes_flat)):
        axes_flat[j].axis("off")

    plt.suptitle("Pirmā Conv2D slāņa aktivācijas kartes (feature maps)", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    here = Path(__file__).resolve().parent
    report_dir = here / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    summary_path = here / "training_summary.json"
    weights_path = here / "model_weights.pt"
    if not summary_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError("Vispirms palaid train.py, lai izveidotu model_weights.pt un training_summary.json.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    img_size = int(summary.get("img_size", 40))

    model = ImprovedCNN(img_size=img_size, num_classes=NUM_CLASSES, dropout=0.35).to(device)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    _, test_df = get_gtsrb_data()
    test_ds = TestGtsrbDataset(test_df, DATA_DIR, img_size=img_size)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    all_probs = []
    all_targets = []
    all_disp = []
    with torch.no_grad():
        for x_b, y_b, d_b in test_loader:
            logits = model(x_b.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_targets.extend(y_b.numpy().tolist())
            all_disp.extend(d_b.numpy())

    probs_arr = np.vstack(all_probs)
    y_true = np.array(all_targets, dtype=int)
    y_pred = probs_arr.argmax(axis=1)

    test_acc = float(accuracy_score(y_true, y_pred))
    test_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    min_loss_ep = plot_training_curves(summary["history"], report_dir / "training_curves.png")
    plot_prediction_grid(all_disp, y_true, y_pred, probs_arr, report_dir / "prediction_grid.png")
    top_confused = plot_confusion_matrix(cm, report_dir / "confusion_matrix.png")

    sample_t, _, sample_d = test_ds[0]
    plot_feature_maps(model, sample_t, sample_d, device, report_dir / "feature_maps.png")

    # 3 kļūdas testa kopā ar vislielāko pārliecību
    wrong_indices = np.where(y_pred != y_true)[0]
    wrong_confs = probs_arr[wrong_indices, y_pred[wrong_indices]]
    top_err_order = wrong_indices[np.argsort(wrong_confs)[::-1][:3]]

    err_items_html = []
    for idx in top_err_order:
        t_lbl = CLASS_NAMES[int(y_true[idx])]
        p_lbl = CLASS_NAMES[int(y_pred[idx])]
        conf_pct = float(probs_arr[idx, y_pred[idx]]) * 100.0
        rel_p = html.escape(str(test_df.iloc[int(idx)]["Path"]))
        err_items_html.append(
            f"<li><strong>{rel_p}</strong>: patiesā klase <em>{html.escape(t_lbl)}</em>, "
            f"prognozēts <em>{html.escape(p_lbl)}</em> ar {conf_pct:.1f}% pārliecību "
            f"(līdzīga forma, krāsa vai zems attēla kontrasts).</li>"
        )

    confused_text = ", ".join(
        f"{CLASS_NAMES[r]} → {CLASS_NAMES[c]} ({cnt} gad.)" for r, c, cnt in top_confused
    ) or "Nav izteiktu pāru."

    exp_rows = "\n".join(
        f"<tr><td>{html.escape(e['name'])}</td><td>{e['val_acc']*100:.2f}%</td></tr>"
        for e in summary.get("experiments", [])
    )

    report_html = f"""<!DOCTYPE html>
<html lang="lv">
<head>
  <meta charset="utf-8">
  <title>GTSRB ceļa zīmju atpazīšanas atskaite</title>
  <style>
    body {{ font-family: Arial, sans-serif; max-width: 980px; margin: 32px auto; padding: 0 16px; line-height: 1.5; color: #222; }}
    h1, h2 {{ color: #1b365d; }}
    table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
    th, td {{ border: 1px solid #ccc; padding: 8px 12px; text-align: left; }}
    th {{ background: #f2f5f9; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #ddd; margin-top: 8px; }}
    .caption {{ font-size: 0.95em; color: #444; margin-top: 6px; }}
  </style>
</head>
<body>
  <h1>GTSRB (43 klases) ceļa zīmju klasifikatora atskaite</h1>
  <p><strong>Testa precizitāte (Accuracy):</strong> {test_acc*100:.2f}% |
     <strong>Testa macro F1:</strong> {test_macro_f1*100:.2f}%</p>

  <h2>Satura rādītājs</h2>
  <ul>
    <li><a href="#fig1">1. att. — Treniņa un validācijas līknes</a></li>
    <li><a href="#fig2">2. att. — Zīmju minēšanas režģis (3×3)</a></li>
    <li><a href="#fig3">3. att. — Kļūdu matrica (43×43)</a></li>
    <li><a href="#fig4">4. att. — Pirmā Conv2D slāņa filtru aktivācijas kartes</a></li>
    <li><a href="#errors">Kļūdu analīze (3 vispārliecinošākās kļūdas)</a></li>
  </ul>

  <h2>Eksperimentu kopsavilkums</h2>
  <table>
    <thead><tr><th>Eksperiments</th><th>Validācijas precizitāte</th></tr></thead>
    <tbody>{exp_rows}</tbody>
  </table>

  <h2 id="fig1">1. att. Treniņa un validācijas līknes</h2>
  <img src="training_curves.png" alt="Treniņa un validācijas līknes">
  <p class="caption">1. att. Zemākais validācijas <em>loss</em> sasniegts ap {min_loss_ep}. epohu; tālākā epohu skaita palielināšana pie nemainīga mācīšanās ātruma var veicināt pārmācīšanos, ko mazina <em>BatchNorm</em>, <em>Dropout</em> un kosinusoidālais mācīšanās ātruma samazinājums.</p>

  <h2 id="fig2">2. att. Zīmju minēšanas režģis</h2>
  <img src="prediction_grid.png" alt="Zīmju minēšanas režģis">
  <p class="caption">2. att. Zaļš rāmītis norāda pareizu klasifikāciju, sarkans — kļūdu, bet parakstā redzamas divas visvarbūtīgākās klases (skat. arī 1. att. un 3. att.). Modelis pārliecinoši atpazīst skaidri redzamas zīmes, bet pie izplūdušiem kadriem var sadalīt varbūtību starp radniecīgām klasēm.</p>

  <h2 id="fig3">3. att. Kļūdu matrica (43×43)</h2>
  <img src="confusion_matrix.png" alt="Kļūdu matrica">
  <p class="caption">3. att. Visbiežākās savstarpējās kļūdas: {html.escape(confused_text)} (skat. 2. att. un kļūdu analīzi zemāk). Tās rodas, kad dažādu ātruma ierobežojumu vai virzienu zīmes vizuāli ir ļoti tuvas.</p>

  <h2 id="fig4">4. att. Pirmā Conv2D slāņa filtru aktivācijas kartes</h2>
  <img src="feature_maps.png" alt="Pirmā Conv2D slāņa filtru aktivācijas kartes">
  <p class="caption">4. att. Pirmā konvolūcijas slāņa filtri izceļ robežas, kontrastus un kontūru virzienus zīmes iekšienē un pie tās ārējās malas (salīdzini ar 3. att. kļūdu matricu).</p>

  <h2 id="errors">Kļūdu analīze (3 testa attēli ar vislielāko pārliecību)</h2>
  <ul>{''.join(err_items_html)}</ul>
</body>
</html>
"""
    (report_dir / "report.html").write_text(report_html, encoding="utf-8")

    eval_out = {
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_macro_f1, 4),
        "top_confused_pairs": [
            {"true": CLASS_NAMES[r], "pred": CLASS_NAMES[c], "count": cnt} for r, c, cnt in top_confused
        ],
    }
    (here / "eval_results.json").write_text(json.dumps(eval_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Testa Accuracy: {test_acc*100:.2f}%, macro F1: {test_macro_f1*100:.2f}%")
    print(f"Atskaite izveidota: {report_dir / 'report.html'}")


if __name__ == "__main__":
    main()