"""Show a short GTSRB training run as it learns."""

import queue
import threading
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk
import torch

from common import CLASS_NAMES, SEED, get_gtsrb_data, prepare, probabilities, split_train_val, tensors, train_model

BG = "#142329"
PANEL = "#223640"
TEXT = "#eef5f2"
MINT = "#98e3be"
AMBER = "#efb188"
ERROR = "#f4a0a5"
EPOCHS = 4


def train(updates):
    try:
        torch.set_num_threads(3)
        device = prepare()
        all_train, _ = get_gtsrb_data()
        train, val = split_train_val(all_train)
        fit = tensors(train.iloc[::8], True)
        validation = tensors(val, True)
        indices = np.random.default_rng(SEED).choice(len(val), 9, replace=False)
        images, labels = validation.tensors
        images, labels = images[indices], labels[indices]
        updates.put(("images", (images, labels)))
        config = dict(bn=True, deep=False, aug=False)

        def epoch_report(values, model):
            updates.put(("epoch", (values, probabilities(model, images, device))))

        train_model(fit, validation, config, EPOCHS, device, epoch_report)
        updates.put(("done", None))
    except Exception as error:
        updates.put(("error", f"Treniņu nevarēja pabeigt: {error}"))


class Dashboard:
    def __init__(self, root):
        self.root = root
        root.title("Ceļa zīmju klasifikators")
        root.geometry("1000x675")
        root.minsize(800, 595)
        root.configure(bg=BG)
        self.updates = queue.Queue()
        self.history = []
        self.photos = []
        self.timer = None
        header = tk.Frame(root, bg=BG)
        header.pack(fill="x", padx=22, pady=14)
        tk.Label(header, text="Ceļa zīmju atpazīšana", bg=BG, fg=TEXT, font=("Georgia", 28)).pack(anchor="w")
        self.status = tk.Label(header, text="Sagatavo GTSRB datus…", bg=BG, fg=MINT, font=("Segoe UI", 11))
        self.status.pack(anchor="w", pady=4)
        tk.Label(header, text="Ātrais treniņš ar katru 8. treniņa attēlu", bg=BG, fg="#b9c9cb",
                 font=("Segoe UI", 10)).pack(anchor="w")
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=22, pady=(0, 20))
        left = tk.Frame(body, bg=PANEL)
        left.pack(side="left", fill="both", expand=True, padx=(0, 14))
        self.plots = []
        for title in ("Treniņa un validācijas zudums", "Treniņa un validācijas precizitāte"):
            tk.Label(left, text=title, bg=PANEL, fg=TEXT, font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=12, pady=8)
            canvas = tk.Canvas(left, height=155, bg="#17262e", highlightthickness=0)
            canvas.pack(fill="both", expand=True, padx=12, pady=(0, 10))
            self.plots.append(canvas)
            canvas.bind("<Configure>", lambda _: self.draw_charts())
        grid = tk.Frame(body, bg=BG)
        grid.pack(side="right", fill="y")
        tk.Label(grid, text="Validācijas prognozes", bg=BG, fg=TEXT, font=("Segoe UI", 12, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 5))
        self.tiles = []
        for index in range(9):
            tile = tk.Frame(grid, bg=PANEL, highlightthickness=2, highlightbackground=PANEL)
            tile.grid(row=1 + index // 3, column=index % 3, padx=3, pady=3, sticky="nsew")
            pic = tk.Label(tile, bg=PANEL)
            pic.pack(padx=10, pady=(7, 0))
            caption = tk.Label(tile, bg=PANEL, fg=TEXT, text="Gaidu treniņu", wraplength=110, width=16, height=3,
                               font=("Segoe UI", 9))
            caption.pack(fill="x")
            confidence = tk.Label(tile, bg=PANEL, fg=TEXT, font=("Segoe UI", 9, "bold"))
            confidence.pack(fill="x", pady=(0, 4))
            self.tiles.append((tile, pic, caption, confidence))
        threading.Thread(target=train, args=(self.updates,), daemon=True).start()
        self.poll()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def poll(self):
        finished = False
        while not self.updates.empty():
            kind, value = self.updates.get_nowait()
            if kind == "images":
                images, self.labels = value
                self.photos = [ImageTk.PhotoImage(Image.fromarray(img.permute(1, 2, 0).numpy()).resize((70, 70)))
                               for img in images]
                for (_, pic, _, _), photo in zip(self.tiles, self.photos):
                    pic.configure(image=photo)
                self.status.configure(text="Trenē CNN · demonstrācijā izmanto katru astoto attēlu")
            elif kind == "epoch":
                values, probabilities = value
                self.history.append(values)
                self.status.configure(text=f'Epoha {values["epoch"]} / {EPOCHS} · validācija {values["val_accuracy"]:.1%}')
                for (tile, _, caption, confidence), expected, row in zip(self.tiles, self.labels, probabilities):
                    guess = int(row.argmax())
                    correct = guess == int(expected)
                    tile.configure(highlightbackground="#54a67c" if correct else "#d6666e")
                    result = "Pareizi" if correct else "Kļūda"
                    caption.configure(text=CLASS_NAMES[guess])
                    confidence.configure(text=f"{result} · {row[guess]:.1%}", fg=MINT if correct else ERROR)
                self.draw_charts()
            elif kind == "done":
                finished = True
                accuracy = self.history[-1]["val_accuracy"]
                self.status.configure(text=f"Pabeigts · {EPOCHS} epohas · validācija {accuracy:.1%}")
            elif kind == "error":
                finished = True
                self.status.configure(text=value, fg=ERROR, wraplength=700, justify="left")
        self.timer = None if finished else self.root.after(125, self.poll)

    def draw_charts(self):
        if self.history:
            loss_keys = ("loss", "val_loss")
            ceiling = max(1, max(row[key] for row in self.history for key in loss_keys))
            self.graph(self.plots[0], loss_keys, ceiling)
            self.graph(self.plots[1], ("accuracy", "val_accuracy"), 1)

    def close(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.root.destroy()

    def graph(self, canvas, keys, max_value):
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if min(width, height) < 60:
            return
        accuracy = keys[0] == "accuracy"
        for level in (.25, .5, .75, 1):
            y = height - 19 - (height - 32) * level
            canvas.create_line(31, y, width - 18, y, fill="#344751")
            canvas.create_text(16, y, text=f"{level:.0%}" if accuracy else f"{max_value * level:.1f}", fill="#b9c9cb")
        for key, color in zip(keys, (MINT, AMBER)):
            points = []
            for index, row in enumerate(self.history):
                x = 33 + index * (width - 51) / (EPOCHS - 1)
                y = height - 19 - (height - 32) * row[key] / max_value
                points.extend((x, y))
                canvas.create_oval(x-3, y-3, x+3, y+3, fill=color, outline="")
            if len(points) > 2:
                canvas.create_line(*points, fill=color, width=2)
        if len(keys) == 2:
            canvas.create_text(37, height - 8, fill=MINT, text="Treniņš", anchor="w")
            canvas.create_text(100, height - 8, fill=AMBER, text="Validācija", anchor="w")


if __name__ == "__main__":
    root = tk.Tk()
    Dashboard(root)
    root.mainloop()
