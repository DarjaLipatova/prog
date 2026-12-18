"""Īsa CNN apmācība. Logu atver pirms datu un PyTorch ielādes."""
import queue
import threading
import tkinter as tk
from PIL import Image, ImageTk

BG, PANEL, WHITE = "#101827", "#1b2940", "#eef4ff"
GREEN, RED, GOLD = "#53e2af", "#ff808c", "#ffce62"
events = queue.Queue()
EPOCHS = 8


def worker():
    try:
        from atteli import dalit, ieladet
        from cnn import DEVICE, dati, modelis, seed, trenet
        from dati import g
        seed()
        tr, va = dalit()
        tr = tr.iloc[::8]
        events.put(f"Sagatavo {len(tr)} treniņa un {len(va)} validācijas attēlus…")
        train, val = dati(tr, "live"), dati(va, "val")
        idx = va.sample(9, random_state=42).index.to_list()
        images = ieladet(va, "val")[idx]
        net = modelis(bn=True)

        def update(history, logits):
            p, k = logits[idx].softmax(1).max(1)
            print(f"Epoha {len(history)} · validācija {history[-1]['val_acc']:.2%}", flush=True)
            cards = [(im, g.CLASS_NAMES[pred], conf, pred == va.ClassId.iloc[i])
                     for i, im, pred, conf in zip(idx, images, k.tolist(), p.tolist())]
            events.put((history.copy(), cards, str(DEVICE)))

        trenet(net, train, val, EPOCHS, update)
    except Exception as exc:
        events.put(f"Kļūda: {exc}")
        raise


def chart(canvas, data, key, title, limit):
    canvas.delete("all")
    canvas.create_text(16, 20, text=title, fill=WHITE, anchor="w", font=("Segoe UI", 13, "bold"))
    for j in range(5):
        y = 55 + j * 34
        canvas.create_line(52, y, 375, y, fill="#34445d")
        canvas.create_text(44, y, anchor="e", text=f"{limit*(4-j)/4:.2f}", fill=WHITE)
    for i in range(EPOCHS):
        canvas.create_text(52+46*i, 207, text=i+1, fill=WHITE)
    for name, color in [(key, GOLD), ("val_"+key, GREEN)]:
        points = [(52+46*i, 191-136*d[name]/limit) for i, d in enumerate(data)]
        if len(points) > 1:
            canvas.create_line(points, fill=color, width=3)
        for x, y in points:
            canvas.create_oval(x-3, y-3, x+3, y+3, fill=color, outline="")


def main():
    win = tk.Tk()
    win.title("GTSRB   /   Ceļa zīmju atpazīšana")
    win.configure(bg=BG, padx=14, pady=12)
    status = tk.Label(win, text="Ielādē datus… Pirmā lejupielāde var aizņemt vairākas minūtes.",
                      bg=BG, fg=WHITE, font=("Segoe UI", 13, "bold"), wraplength=900)
    status.grid(row=0, columnspan=2, pady=(0, 10))
    left = tk.Frame(win, bg=BG)
    left.grid(row=1, column=0)
    plots = [tk.Canvas(left, width=395, height=222, bg=PANEL, highlightthickness=0) for _ in range(2)]
    for plot in plots:
        plot.pack(pady=4)
    right = tk.Frame(win, bg=BG)
    right.grid(row=1, column=1, padx=(10, 0))
    labels = []
    for i in range(9):
        box = tk.Frame(right, width=166, height=150, bg=PANEL)
        box.grid(row=i//3, column=i%3, padx=3, pady=3)
        box.pack_propagate(False)
        card = tk.Label(box, compound="top", bg=PANEL, fg=WHITE, wraplength=158,
                        font=("Segoe UI", 9), highlightthickness=3)
        card.pack(fill="both", expand=True)
        labels.append(card)
    for i, (name, color) in enumerate([("Treniņš", GOLD), ("Validācija", GREEN)]):
        tk.Label(left, text=name, bg=BG, fg=color).pack(side="left", padx=12)
    tk.Label(right, text="Zaļš rāmis — pareizi     •     Sarkans — kļūda", bg=BG, fg=WHITE).grid(
        row=3, columnspan=3)
    chart(plots[0], [], "loss", "Zudums (loss)", 4)
    chart(plots[1], [], "acc", "Precizitāte", 1)

    def poll():
        if not events.empty():
            item = events.get()
            if isinstance(item, str):
                status.configure(text=item)
            else:
                history, cards, device = item
                row = history[-1]
                status.configure(text=f"Epoha {len(history)} / {EPOCHS}    •    Validācija {row['val_acc']:.2%}    •    {device.upper()}")
                chart(plots[0], history, "loss", "Zudums (loss)", max(4, max(d["val_loss"] for d in history)))
                chart(plots[1], history, "acc", "Precizitāte", 1)
                for label, (im, name, conf, ok) in zip(labels, cards):
                    label.photo = ImageTk.PhotoImage(Image.fromarray(im).resize((88, 88)))
                    label.configure(image=label.photo, text=f"{name} · {conf:.1%}",
                                    highlightbackground=GREEN if ok else RED)
                if len(history) == EPOCHS:
                    return
        win.after(150, poll)

    threading.Thread(target=worker, daemon=True).start()
    poll()
    win.mainloop()


if __name__ == "__main__":
    main()
