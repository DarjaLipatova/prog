"""Grafiskā vide: ātrs treniņš tiešraidē (testa kopu nelieto).   Palaišana:  python live.py"""
import matplotlib.pyplot as plt
import numpy as np

from train import CLASS_NAMES, fit, get_gtsrb_data, load_images, predict, split_train_val

EPOCHS = 8


def short(k, n=22):
    return CLASS_NAMES[k][:n]


def main():
    plt.ion()
    fig = plt.figure(figsize=(13, 7))
    fig.canvas.manager.set_window_title("GTSRB: modelis mācās")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.1])
    ax_loss, ax_acc = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    sub = gs[:, 1].subgridspec(3, 3)
    axs = [fig.add_subplot(sub[i, j]) for i in range(3) for j in range(3)]
    fig.suptitle("Ielādē datus...")
    plt.pause(0.1)

    train_df, _ = get_gtsrb_data()
    train_df, val_df = split_train_val(train_df)
    tr, va = train_df.iloc[::8], val_df.iloc[::4]         # ātrs paraugs (ne pirmie N attēli)
    Xtr, ytr = load_images(tr), tr["ClassId"].values
    Xva, yva = load_images(va), va["ClassId"].values
    show = np.linspace(0, len(Xva) - 1, 9).astype(int)
    fig.suptitle("Treniņš sākas...")
    plt.pause(0.1)

    def on_epoch(ep, net, h):
        x = range(1, len(h["loss"]) + 1)
        ax_loss.clear()
        ax_loss.plot(x, h["loss"], label="treniņš")
        ax_loss.plot(x, h["val_loss"], label="validācija")
        ax_loss.set_title("Loss")
        ax_loss.legend()
        ax_acc.clear()
        ax_acc.plot(x, h["acc"], label="treniņš")
        ax_acc.plot(x, h["val_acc"], label="validācija")
        ax_acc.set_title("Precizitāte")
        ax_acc.set_xlabel("epoha")
        ax_acc.legend()
        probs = predict(net, Xva[show])
        for k, ax in enumerate(axs):
            i = show[k]
            guess = int(probs[k].argmax())
            color = "#2f9e44" if guess == yva[i] else "#e03131"
            ax.clear()
            ax.imshow(Xva[i])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(color)
                s.set_linewidth(4)
            ax.set_title(f"{short(guess)}\n{probs[k][guess] * 100:.0f}%", fontsize=8)
        fig.suptitle(f"Epoha {ep + 1}/{EPOCHS} · validācijas precizitāte {h['val_acc'][-1] * 100:.1f}%")
        fig.canvas.draw_idle()
        plt.pause(0.05)

    fit(Xtr, ytr, Xva, yva, EPOCHS, on_epoch=on_epoch)
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
