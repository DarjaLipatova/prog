# QUEEN Z Snake — Q-learning

**Autore:** Žanete Zunda

## Eksperimenti

| Modelis | Alpha | Gamma | Decay | Pazīmes | Kartes | Validācijas vidējais |
|---|---:|---:|---:|---|---:|---:|
| Baseline | 0.1 | 0.9 | 0.997 | basic | 1 | 15.23 |
| Tuned parameters | 0.15 | 0.97 | 0.999 | basic | 1 | 11.53 |
| Extended features | 0.15 | 0.97 | 0.999 | extended | 1 | 7.07 |
| Multi-map training | 0.15 | 0.97 | 0.999 | extended | 5 | 8.13 |

## Testa rezultāti

| Karte | Random | Baseline | Labākais |
|---|---:|---:|---:|
| karte_1 | 0.00 | 23.65 | 23.65 |
| karte_2 | 0.00 | 10.60 | 10.60 |
| karte_3 | 0.05 | 6.95 | 6.95 |
| karte_4 | 0.15 | 2.35 | 2.35 |
| karte_5 | 0.00 | 1.00 | 1.00 |
| Sava karte | 0.00 | 7.75 | 7.75 |

## Labākais modelis

- Modelis: Baseline
- Turnīra karšu vidējais: 13.73
- Visu karšu vidējais: 8.72
- Individuālā karte: 7.75
- Testa sēklas: 42–61
- Validācijas sēklas: 62–71
- Treniņa sēklas: no 10001

## Secinājumi

Bāzes aģenta rezultāts kartē Nr. 1 ir 23.65, bet kartēs Nr. 2 un Nr. 3 vidēji 8.78 āboli. Ar pamata pazīmēm nepietiek, lai pilnībā raksturotu sienas un koridorus.

Iepriekš neredzētajā individuālajā kartē labākais aģents apēda vidēji 7.75 ābolus, savukārt nejaušais aģents — 0.00.

## Grafiskā atskaite

[Atvērt pilno atskaiti](report/report.html)

## Palaišana

```bash
python3 -m pip install -r snake/zanete_zunda/requirements.txt
python3 snake/zanete_zunda/live.py
python3 snake/zanete_zunda/train.py
```
