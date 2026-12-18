"""Interaktīvā darbvirsmas saskarne."""
import tkinter as tk

import numpy as np

FONS = "#101522"
KARTE = "#1c2537"
GAISS = "#f4f6fb"
PELEKS = "#b4c0d5"
DZELTENS = "#ffca48"
ZALS = "#5fe1b4"
SARKANS = "#ff8796"


def atvert(tfidf, modelis, attirit):
    logs = tk.Tk()
    logs.title("IMDB  /  Atsauksmju analīze")
    logs.configure(bg=FONS)
    logs.minsize(630, 545)
    logs.geometry("760x610")
    logs.columnconfigure(0, weight=1)
    logs.rowconfigure(2, weight=1)
    vardi = tfidf.get_feature_names_out()

    def teksts(vieta, nosaukums, lielums=11, krasa=GAISS, trekns=False):
        return tk.Label(vieta, text=nosaukums, bg=vieta["bg"], fg=krasa, anchor="w",
                        font=("Segoe UI", lielums, "bold" if trekns else "normal"))

    teksts(logs, "IMDB    /    FILMU ATSAUKSMES", 10, DZELTENS, True).grid(
        row=0, sticky="w", padx=32, pady=(24, 4))
    teksts(logs, "Ievadi atsauksmi angliski", 21, trekns=True).grid(
        row=1, sticky="w", padx=32, pady=(0, 15))
    ievade = tk.Text(logs, wrap="word", undo=True, height=6, width=40, padx=16, pady=14,
                     bg=KARTE, fg=GAISS, insertbackground=DZELTENS, font=("Segoe UI", 13),
                     relief="flat", highlightthickness=1, highlightbackground=KARTE,
                     highlightcolor=DZELTENS)
    ievade.grid(row=2, sticky="nsew", padx=32)
    josla = tk.Frame(logs, bg=FONS)
    josla.grid(row=3, sticky="ew", padx=32, pady=16)
    karte = tk.Frame(logs, bg=KARTE, padx=20, pady=16)
    karte.grid(row=4, sticky="ew", padx=32, pady=(0, 28))
    karte.columnconfigure(0, weight=1)
    statuss = teksts(karte, "", 17, trekns=True)
    statuss.grid(row=0, column=0, sticky="w")
    procents = teksts(karte, "", 17, trekns=True)
    procents.grid(row=0, column=1, sticky="e")
    skala = tk.Frame(karte, height=7, bg="#354057")
    skala.grid(row=1, columnspan=2, sticky="ew", pady=(12, 14))
    limenis = tk.Frame(skala)
    plus = teksts(karte, "", 11, ZALS)
    minus = teksts(karte, "", 11, SARKANS)
    for i, lauks in enumerate((plus, minus), 2):
        lauks.grid(row=i, columnspan=2, sticky="ew")
        lauks.configure(justify="left", wraplength=500)
    karte.bind("<Configure>", lambda e: [v.configure(wraplength=max(200, e.width - 50))
                                          for v in (plus, minus)])

    def gatavs(zina="Modeļa prognoze"):
        statuss.configure(text=zina, fg=GAISS)
        procents.configure(text="")
        limenis.place_forget()
        plus.configure(text="Šeit redzēsi prognozi un modeļa pārliecību.", fg=PELEKS)
        minus.configure(text="Zem tās parādīsies ietekmīgākie vārdi.", fg=PELEKS)

    def analizet(event=None):
        x = tfidf.transform([attirit(ievade.get("1.0", "end-1c"))])
        if not x.nnz:
            gatavs("Nav atpazītu vārdu")
            return "break"
        p = modelis.predict_proba(x)[0]
        k = p.argmax()
        krasa = ZALS if k else SARKANS
        statuss.configure(text="Pozitīva (1)" if k else "Negatīva (0)", fg=krasa)
        procents.configure(text=f"{p[k]:.2%}", fg=krasa)
        limenis.configure(bg=krasa)
        limenis.place(relwidth=float(p[k]), relheight=1)
        s = x.data * modelis.coef_[0, x.indices]
        for z, lauks, nosaukums, tonis in [(1, plus, "Pozitīvi", ZALS), (-1, minus, "Negatīvi", SARKANS)]:
            top = [vardi[x.indices[j]] for j in np.argsort(-z * s)[:3] if z * s[j] > 0]
            lauks.configure(text=nosaukums + "    " + ("   ·   ".join(top) or "—"), fg=tonis)
        return "break"

    def aizvietot(saturs):
        ievade.delete("1.0", "end")
        ievade.insert("1.0", saturs)
        ievade.focus_set()

    def mainits(event):
        if ievade.edit_modified():
            gatavs()
            ievade.edit_modified(False)

    for nosaukums, darbiba, fons in [
        ("Analizēt", analizet, DZELTENS),
        ("Piemērs", lambda: aizvietot("The plot was slow, but I loved the acting and the wonderful ending."), KARTE),
        ("Notīrīt", lambda: aizvietot(""), KARTE),
    ]:
        tk.Button(josla, text=nosaukums, command=darbiba, bg=fons, relief="flat",
                  fg=FONS if fons == DZELTENS else GAISS, padx=15, pady=6,
                  cursor="hand2", font=("Segoe UI", 11, "bold")).pack(side="left", padx=(0, 8))
    teksts(josla, "Ctrl + Enter", 10, PELEKS).pack(side="right")
    gatavs()
    ievade.bind("<<Modified>>", mainits)
    ievade.bind("<Control-Return>", analizet)
    ievade.focus_set()
    logs.mainloop()
