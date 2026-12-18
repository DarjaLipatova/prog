"""Pārbauda darbvirsmas logu ar lokāli saglabāto modeli."""
import tkinter as tk
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from bots import MODELIS, attirit
from logs import atvert


class LogsTests(unittest.TestCase):
    def test_ievade(self):
        logs = tk.Tk()
        self.addCleanup(logs.destroy)
        logs.withdraw()
        tfidf, modelis = joblib.load(MODELIS)
        with patch("logs.tk.Tk", return_value=logs), patch.object(logs, "mainloop"):
            atvert(tfidf, modelis, attirit)
        ievade = next(w for w in logs.winfo_children() if isinstance(w, tk.Text))
        pogas = {p["text"]: p for r in logs.winfo_children()
                 for p in r.winfo_children() if isinstance(p, tk.Button)}
        def parbaudit(teksts):
            logs.update()
            self.assertIn(teksts, [p["text"] for r in logs.winfo_children()
                                   for p in r.winfo_children() if isinstance(p, tk.Label)])
        pogas["Piemērs"].invoke()
        logs.update()
        pogas["Analizēt"].invoke()
        parbaudit("Pozitīva (1)")
        pogas["Notīrīt"].invoke()
        parbaudit("Modeļa prognoze")
        pogas["Analizēt"].invoke()
        parbaudit("Nav atpazītu vārdu")
        ievade.insert("1.0", "Terrible acting.\nA complete waste of time.")
        logs.update()
        pogas["Analizēt"].invoke()
        parbaudit("Negatīva (0)")
        x = tfidf.transform([attirit(ievade.get("1.0", "end-1c"))])
        ieguldijumi = x.data * modelis.coef_[0, x.indices]
        logit = ieguldijumi.sum() + modelis.intercept_[0]
        parbaudit(f"{1 / (1 + np.exp(logit)):.2%}")
        vardi = tfidf.get_feature_names_out()
        top = [vardi[x.indices[j]] for j in np.argsort(ieguldijumi)[:3]
               if ieguldijumi[j] < 0]
        parbaudit("Negatīvi    " + "   ·   ".join(top))


if __name__ == "__main__":
    unittest.main()
