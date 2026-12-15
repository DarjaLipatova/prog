
# QUEEN Z IMDb GUI
# Autore: Zanete Zunda

import tkinter as tk
from tkinter import messagebox
import webbrowser
import joblib

from main import (
    clean_text,
    MODEL_FILE,
    REPORTS
)

BG = "#FFF0F5"
WHITE = "#FFFFFF"
PINK = "#D85A94"
DARK = "#B83E77"
GREEN = "#23834B"
RED = "#D95365"


class SentimentApp:

    def __init__(self, root):

        self.root = root

        root.title("QUEEN Z | IMDb")
        root.geometry("850x760")
        root.configure(bg=BG)

        if not MODEL_FILE.exists():

            messagebox.showerror(
                "Modelis nav atrasts",
                "Vispirms palaid main.py!"
            )

            root.destroy()
            return

        data = joblib.load(MODEL_FILE)

        self.model = data["model"]

        self.label(
            root, "♛ QUEEN Z", 36
        ).pack(pady=(15, 0))

        self.label(
            root,
            "IMDb • SENTIMENT ANALYSIS",
            14
        ).pack(pady=5)

        stats = tk.Frame(root, bg=BG)
        stats.pack(pady=15)

        for name, value in [
            (
                "ACCURACY",
                f'{data["accuracy"]:.2%}'
            ),
            (
                "F1-SCORE",
                f'{data["f1"]:.2%}'
            ),
            (
                "DATASET",
                "50 000"
            )
        ]:

            frame = tk.Frame(
                stats,
                bg=WHITE,
                width=240,
                height=80
            )

            frame.pack(side="left", padx=5)
            frame.pack_propagate(False)

            self.label(
                frame, name, 11, WHITE
            ).pack(pady=(8, 0))

            self.label(
                frame, value, 25, WHITE
            ).pack()

        self.label(
            root,
            "Ievadi atsauksmi anglu valoda",
            14
        ).pack(pady=5)

        self.review = tk.Text(
            root,
            height=7,
            width=70,
            font=("Arial", 14),
            bg=WHITE,
            fg="#333333",
            insertbackground=DARK,
            wrap="word",
            relief="flat",
            padx=12,
            pady=12
        )

        self.review.pack(
            fill="x",
            padx=40,
            pady=8
        )

        self.review.insert(
            "1.0",
            "The movie was absolutely amazing. "
            "I loved the acting and the ending!"
        )

        self.button(
            root,
            "Analizet atsauksmi",
            self.analyze
        ).pack(pady=8)

        self.result = self.label(
            root, "Gatava analizei!", 26
        )

        self.result.pack(pady=8)

        self.confidence = self.label(
            root, "", 15
        )

        self.confidence.pack()

        self.bar = tk.Canvas(
            root,
            width=500,
            height=20,
            bg=WHITE,
            highlightthickness=0
        )

        self.bar.pack(pady=10)

        self.label(
            root, "GRAFISKA ATSKAITE", 15
        ).pack(pady=8)

        buttons = tk.Frame(root, bg=BG)
        buttons.pack()

        files = [
            ("Eksperimenti", "experiments.png"),
            ("Vardu svari", "feature_importance.png"),
            ("Kludu matrica", "confusion_matrix.png"),
            ("Parlieciba", "confidence.png"),
            ("ROC likne", "roc_curve.png"),
            ("Teksta rentgens", "word_highlighting.html"),
            ("Kludu analize", "error_analysis.txt"),
            ("Rezultati", "summary.txt")
        ]

        for i, (name, filename) in enumerate(files):

            self.button(
                buttons,
                name,
                lambda f=filename: self.open_report(f)
            ).grid(
                row=i // 4,
                column=i % 4,
                padx=4,
                pady=4,
                sticky="ew"
            )

        self.label(
            root,
            "Designed by Žanete Zunda ♡",
            10
        ).pack(side="bottom", pady=12)


    def label(self, parent, text, size, bg=BG):

        return tk.Label(
            parent,
            text=text,
            font=("Arial", size, "bold"),
            bg=bg,
            fg=DARK
        )


    def button(self, parent, text, command):

        return tk.Button(
            parent,
            text=text,
            command=command,
            font=("Arial", 12, "bold"),
            bg=WHITE,
            fg=DARK,
            activebackground=PINK,
            relief="flat",
            padx=12,
            pady=8,
            cursor="hand2"
        )


    def analyze(self):

        text = self.review.get(
            "1.0", "end"
        ).strip()

        if not text:

            messagebox.showwarning(
                "Tukss teksts",
                "Ievadi filmas atsauksmi!"
            )

            return

        text = clean_text(text)

        prediction = self.model.predict(
            [text]
        )[0]

        probability = self.model.predict_proba(
            [text]
        )[0]

        confidence = float(probability.max())

        if prediction == 1:

            result = "POSITIVE ♡"
            color = GREEN

        else:

            result = "NEGATIVE"
            color = RED

        self.result.config(
            text=result,
            fg=color
        )

        self.confidence.config(
            text=f"Modela parlieciba: "
                 f"{confidence:.2%}"
        )

        self.bar.delete("all")

        self.bar.create_rectangle(
            0, 0,
            500 * confidence,
            20,
            fill=color,
            outline=""
        )


    def open_report(self, filename):

        path = REPORTS / filename

        if path.exists():

            webbrowser.open(
                path.resolve().as_uri()
            )

        else:

            messagebox.showwarning(
                "Fails nav atrasts",
                "Vispirms palaid main.py!"
            )


if __name__ == "__main__":

    root = tk.Tk()

    SentimentApp(root)

    root.mainloop()
