"""Atver slēptu testa logu un pārbauda katras epohas rezultātus."""
from unittest.mock import patch
import tkinter as tk
import live


def parbaude():
    win = tk.Tk()
    win.withdraw()
    epochs = []
    errors = []

    def failed(kind, err, traceback):
        errors.append(err)
        win.quit()

    win.report_callback_exception = failed

    def check():
        status = win.grid_slaves(row=0)[0]["text"]
        if status.startswith("Kļūda"):
            raise RuntimeError(status)
        if status.startswith("Epoha"):
            n = int(status.split()[1])
            if not epochs or epochs[-1] != n:
                epochs.append(n)
            right = win.grid_slaves(row=1, column=1)[0]
            cards = [f.winfo_children()[0] for f in right.winfo_children() if isinstance(f, tk.Frame)]
            assert len(cards) == 9
            assert all(c["image"] and "%" in c["text"] and
                       c["highlightbackground"] in (live.RED, live.GREEN) for c in cards)
            if n == live.EPOCHS:
                win.quit()
                return
        win.after(50, check)

    win.after(100, check)
    win.after(600000, win.quit)
    with patch.object(live.tk, "Tk", return_value=win):
        live.main()
    win.destroy()
    if errors:
        raise errors[0]
    assert epochs == list(range(1, live.EPOCHS+1)), epochs
    print("OK · 9 prognozes katrā epohā")


if __name__ == "__main__":
    parbaude()
