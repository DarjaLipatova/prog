"""Gala vērtējums un pārnesama HTML atskaite."""
import json
import sys

import numpy as np
import torch
from sklearn.metrics import f1_score

from atteli import ieladet
from cnn import dati, modelis, prognoze, seed
from dati import ROOT, g
from train import REPORT, parmacisanas
from grafiki import filtri, izpete, matrica, rezgis

CACHE = ROOT / "data/gala.npz"


def novertet(test):
    checkpoint = torch.load(ROOT / "best.pt", map_location="cpu", weights_only=True)
    net = modelis(*checkpoint["config"])
    net.load_state_dict(checkpoint["state"])
    x, _ = dati(test, "test")
    p = prognoze(net, x).softmax(1).cpu().numpy()
    stop = int(test.index[test.ClassId == 14][0])
    with torch.no_grad():
        maps = net[0](x[stop:stop+1])[0, :8].cpu().numpy()
    np.savez(CACHE, p=p, maps=maps, stop=stop, experiment=checkpoint["experiment"],
             epoch=checkpoint["epoch"])


def tabula(rows):
    return "\n".join("| " + " | ".join(row) + " |" for row in
                     [rows[0], ["---"]*len(rows[0]), *rows[1:]])


def atskaite(figures, rows, summary, errors, comparison, best):
    menu, body = [], []
    for i, (file, title, note) in enumerate(figures, 1):
        menu.append(f'<li><a href="#f{i}">{title}</a></li>')
        body.append(f'<section id="f{i}"><h2>{i}. att. {title}</h2>'
                    f'<p>{note} (skat. {i}. att.)</p><a href="{file}">'
                    f'<img src="{file}" alt="{title}"></a></section>')
    table = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    analysis = "".join(f"<li>{line}</li>" for line in errors)
    html = f"""<!doctype html><html lang="lv"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GTSRB · Ervins</title>
<style>
body{{margin:auto;max-width:1050px;background:#eef3f6;color:#152d42;font:17px/1.55 Segoe UI,sans-serif;padding:3%}}
header,section{{background:white;border-radius:16px;padding:4%;margin-bottom:24px}}
h1,h2{{line-height:1.2}} a{{color:#046a72}}img{{width:100%}}li{{margin:6px 0}}
table{{width:100%;border-collapse:collapse;font-size:clamp(11px,2vw,16px)}}
td{{padding:7px;border-bottom:1px solid #dce5eb}}tr:first-child{{background:#113955;color:white}}
</style><header><b>ERVINS · GTSRB / 43 KLASES</b><h1>Ceļa zīmju atpazīšana</h1>
<p>{summary}</p><h2>Saturs</h2><ol>{''.join(menu)}</ol>
<h2>Eksperimenti validācijas kopā</h2><table>{table}</table><p>{comparison}</p></header>
{''.join(body)}<section><h2>Trīs pārliecinošākās kļūdas</h2><ul>{analysis}</ul></section></html>"""
    (REPORT / "report.html").write_text(html, encoding="utf-8")
    md = f"""# Ceļa zīmju atpazīšana · Ervins

[Grafiskā atskaite](report/report.html)

{summary}

## Palaišana

No mapes `signs/Ervins` ar Python 3.12 un Tkinter. Vispirms izveido vidi ar
`python -m venv .venv` un aktivizē to ar `.venv\\Scripts\\Activate.ps1`.
Ja vide jau sagatavota, izmanto pogu `Palaist.bat` vai aktivizē vidi.

```powershell
python -m pip install -r requirements.txt
python live.py
python train.py
python evaluate.py
```

Pirmā lejupielāde un sagatavošana var aizņemt vairākas minūtes.
Tiešraide izmanto katru astoto treniņa attēlu un astoņas epohas. Tās rezultāti tabulā neietilpst.
Pilnajam treniņam ieteicama NVIDIA videokarte. Šeit izmantots PyTorch 2.6.0 ar CUDA 11.8.

## Eksperimenti validācijas kopā

{tabula(rows)}

{comparison}

Izmantoju kopīgo dalījumu pa zīmju sērijām ar seed=42. Vienas zīmes gandrīz identiski kadri
nedrīkst nonākt abās kopās. Izgriezu zīmes pēc ROI, mainīju izmēru uz 32×32 un standartizēju
katru RGB attēlu. Modelis izmanto trīs konvolūciju blokus ar 32, 64 un 96 kanāliem,
ReLU un MaxPool, pēc tam 192 neironus un 43 klašu izvadi. Svari inicializēti no nulles.
Optimizators ir AdamW, zudums ir šķērsentropija. Pirmās četras rindas secīgi pievieno
BatchNorm, Dropout (40 %) un nelielus pagriezienus, nobīdes un mēroga maiņu bez spoguļošanas.
Pēdējais variants apvieno dziļāku tīklu un ilgāku treniņu, tāpēc šo izmaiņu ietekmes nevar nošķirt.

{figures[1][2]}

### Pārmācīšanās

**Bāzes modelis** (3. att.) — {figures[2][2]}

**Gala modelis** ({best+3}. att.) — {figures[best+2][2]}

Īslaicīgs validācijas zuduma kāpums vēl nepierāda ilgstošu pārmācīšanos.
Risku mazināju ar Dropout, datu augmentāciju un labākās validācijas
epohas saglabāšanu. Treniņa laikā darbojas nejaušās transformācijas un Dropout, tāpēc
validācijas precizitāte dažās epohās var būt augstāka par treniņa precizitāti.

## Kļūdu analīze

{figures[-3][2]}

""" + "\n".join("- " + line for line in errors) + "\n\n" + figures[-2][2] + "\n"
    (ROOT / "README.md").write_text(md, encoding="utf-8")


def main():
    seed()
    results = json.loads((REPORT / "history.json").read_text(encoding="utf-8"))
    train, test = g.get_gtsrb_data()
    if "--report-only" not in sys.argv:
        novertet(test)
    data = np.load(CACHE)
    p = data["p"]
    y = test.ClassId.to_numpy()
    pred = p.argmax(1)
    images = ieladet(test, "test")
    best = int(data["experiment"])
    summary = (f"Testa precizitāte {(pred==y).mean():.3%}, macro F1 {f1_score(y, pred, average='macro'):.3%}. "
               f"Pareizi {sum(pred==y)} no {len(y)}. Pēc validācijas izvēlēts variants "
               f"«{results[best]['name']}», {int(data['epoch'])}. epoha.")
    print(summary)
    rows = [["Variants", "Epohas", "Labākā epoha", "Validācijas precizitāte", "Val. loss"]]
    figures = [
        ("classes.png", "Trīs piemēri no katras klases",
         "Vienas klases attēli atšķiras pēc apgaismojuma un izmēra. Zīmes piktogramma reizēm aizņem tikai dažus pikseļus."),
        ("counts.png", "Klašu lielums pirms dalīšanas",
         "Klasēs ir no 210 līdz 2250 attēliem. Macro F1 katrai klasei dod vienādu svaru, tāpēc retās zīmes rezultātu ietekmē vairāk nekā kopējā precizitātē.")
    ]
    for i, exp in enumerate(results):
        h = exp["history"]
        at = max(h, key=lambda a: a["val_acc"])
        risk = parmacisanas(h)
        rows.append([exp["name"], str(len(h)), str(at["epoch"]), f"{at['val_acc']:.3%}", f"{at['val_loss']:.4f}"])
        note = (f"No {risk}. epohas divreiz pēc kārtas pieauga validācijas zudums, bet treniņa zudums kritās, kas var liecināt par pārmācīšanos."
                if risk else "Nav divu secīgu epohu ar augošu validācijas zudumu un krītošu treniņa zudumu.")
        figures.append((f"curve{i}.png", exp["name"], note + f" Augstākā validācijas precizitāte bija {at['epoch']}. epohā."))
        print(rows[-1], note)
    wrong = np.flatnonzero(pred != y)
    top = wrong[np.argsort(-p[wrong].max(1))[:3]]
    notes = json.loads((ROOT / "piezimes.json").read_text(encoding="utf-8"))
    errors = []
    for i in top:
        a, b = y[i], pred[i]
        explanation = notes.get(str(i), f"Patiesās klases varbūtība bija {p[i,a]:.3%}.")
        confidence = f"{p[i,b]:.3%}" if p[i,b] < .999995 else "virs 99,999 %"
        errors.append(f"#{i} · {g.CLASS_NAMES[a]} → {g.CLASS_NAMES[b]} ({confidence}). {explanation}")
        print(errors[-1])
    izpete(train)
    twins = matrica(y, pred)
    print(twins)
    filtri(images[int(data["stop"])], data["maps"])
    rezgis(images, y, p, top, "errors.png")
    ids = notes.get("grid", test.sample(9, random_state=42).index.tolist())
    rezgis(images, y, p, ids, "grid.png")
    grid_correct = int((pred[ids] == y[ids]).sum())
    figures.extend([
        ("grid.png", "Deviņas testa zīmes",
         f"Modelis pareizi atpazina {grid_correct} no 9 atlasītajām zīmēm (zaļš rāmis), kļūdas iezīmētas sarkanā krāsā."
         " Slīpajai zīmei #45 trīsstūris ir labi saskatāms, bet tumšajos attēlos #2494 un #6177 ciparu kontūras ir grūti atšķirt."),
        ("confusion_matrix.png", "Kļūdu matrica · 43 × 43",
         "Biežāk jauktie pāri abos virzienos ir " + ", ".join(f"«{a}» un «{b}» ({n})" for a,b,n in twins) + ". " + notes.get("twins","")),
        ("features.png", "Pirmā konvolūcijas slāņa filtri",
         "Katrs filtrs ar 3×3 kodolu meklē lokālu rakstu, gaišākie punkti rāda tā spēcīgāko reakciju. " + notes.get("filters","")),
        ("errors.png", "Pārliecinošākās kļūdas", "Šajos trīs gadījumos nepareizā klase saņēma vislielāko varbūtību. Augsta pārliecība negarantē pareizu atbildi.")
    ])
    scores = [max(d["val_acc"] for d in exp["history"]) for exp in results]
    comparison = (f"Salīdzinājumā ar bāzes modeli labākais variants ieguva "
                  f"{100*(scores[best]-scores[0]):.3f} procentpunktus validācijā. "
                  "Pirmajos četros eksperimentos izmaiņas pret iepriekšējo variantu bija "
                  + ", ".join(f"{label} {100*(scores[i]-scores[i-1]):+.3f}"
                              for i, label in enumerate(["BatchNorm", "Dropout", "augmentācija"], 1))
                  + " procentpunkti (skat. 3.–6. att.).")
    atskaite(figures, rows, summary, errors, comparison, best)


if __name__ == "__main__":
    main()
