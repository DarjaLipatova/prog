# Čūska, kas mācās (Q-learning)

Vidējais ābolu skaits 20 spēlēs (seed 42–61, bez izpētes). Treniņā izmantoti citi seed, un `mana karte` treniņā nav izmantota.

| Versija | karte_1 | karte_2 | karte_3 | vidēji 1–3 | karte_4 | karte_5 | mana karte |
|---|---|---|---|---|---|---|---|
| 0. Nejaušais aģents | 0.1 | 0.1 | 0.1 | **0.1** | 0.1 | 0.0 | 0.1 |
| 1. Bāze: basic_features, karte_1, ε=0,1 | 23.5 | 3.4 | 2.8 | **9.9** | 3.2 | 2.2 | 5.7 |
| 2. + ε samazinās no 0,5 līdz 0,01 | 25.1 | 11.3 | 4.9 | **13.8** | 6.0 | 2.5 | 4.5 |
| 3. + treniņš kartēs 1–5 | 14.8 | 13.9 | 8.4 | **12.4** | 2.6 | 0.5 | 5.5 |
| 4. + savas pazīmes (strupceļš) | 35.8 | 12.8 | 9.9 | **19.5** | 5.6 | 2.6 | 9.2 |
| 5. + α=0,05, γ=0,95, 50 000 spēļu | 35.1 | 38.4 | 19.4 | **31.0** | 13.3 | 0.2 | 11.3 |

## Secinājumi

- Nejaušais aģents apēd gandrīz neko (0.1 ābolu turnīra kartēs).
- Bāzes aģents ar `basic_features` karte_1 sasniedz 23.5 ābolus, bet kartēs ar sienām tikai 3.4 un 2.8. Tā 11 pazīmes redz tikai tiešos kaimiņus un ābola virzienu, tāpēc strupceļi un stūri aiz sienām ir neredzami, un čūska ieiet sev slazdā.
- Treniņš kartēs 1–5 bez jaunām pazīmēm ievērojami nepalīdz: stāvoklis neatšķir kartes, un dažādu karšu pieredze sajaucas.
- Strupceļa pazīme (`dead_end`) un lielāks spēļu skaits ar mazāku α un lielāku γ dod visvairāk: gala aģents turnīra kartēs vidēji ēd 31.0 ābolus.
- Pārnese: savā kartē, kurā tas nav trenēts, gala aģents ēd 11.3 ābolus (nejaušais 0.1). Karte_4 un karte_5 ir grūtas, jo čūskai nav pazīmes par to, kur ir durvis.

## Faili

- `python live.py` — animēta mācīšanās
- `python train.py` — pilnais treniņš, izveido `q_table.json` un `results.json`
- `python report.py` — izveido atskaiti
- `agent.py` — turnīra aģents

Atskaite: [report/report.html](report/report.html)
