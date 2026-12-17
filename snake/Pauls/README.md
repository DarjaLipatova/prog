# Čūskas aģents — Pauls

Šis aģents apgūst čūskas kustības ar tabulas Q-learning metodi. Aģents uz katru gājienu iegūst
11 `basic_features` pazīmes un 3 papildu pazīmes par brīvo ceļa garumu no galvas katrā relatīvā virzienā.

## Eksperimenti

Treniņš tika veikts ar fiksētu graudu `seed=42`, 12 000 spēlēs uz trim kartēm. Mācīšanas parametri:

| Eksperiments | α | γ | ε sākums | ε gals | Kartes |
|---|---:|---:|---:|---:|---|
| Q tabula + ceļa attālumi | 0.15 | 0.97 | 1.00 | 0.03 | karte_1, karte_2, karte_3 |

## Turnīra rezultāti

| Karte | Pauls Q | Nejaušais |
|---|---:|---:|
| karte_1 | 2.9 | 0.0 |
| karte_2 | 3.3 | 0.1 |
| karte_3 | 1.3 | 0.0 |

## Palaišana

```powershell
cd snake\Pauls
python train.py
python live.py
python ..\tournament.py
```

Treniņa laikā `agent.py` netiek palaists. Turnīrā `agent.py` tikai ielādē `q_table.json`, tāpēc
gājiena laiks ir zem noteikto 0,05 sekundes.

## Secinājumi

- Bāzes stāvoklis apraksta čūskas trīs briesmas, kustības virzienu un ābola pusi.
- Ceļa attāluma pazīmes palīdz neizvēlēties tiešu aklu ķeksīti.
- Q-vērtības joprojām var neatcerēties situācijas, kas netika bieži izlasītas, tāpēc pārnese uz
  jaunu karti ir izmēģinājuma rezultāts, nevis garantēts ceļš uz ābolu.

Pilna atskaite ir failā [report/report.html](report/report.html).
