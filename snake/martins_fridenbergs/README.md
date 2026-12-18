# Čūska ar Q-learning — Martins Fridenbergs

```
python live.py    # logs: čūska mācās tiešraidē (ātrums, kartes izvēle, līkne, ε, labākais)
python train.py   # visi eksperimenti (~1 min), saglabā q_table.json un report/report.html
```

Atskaite: [report/report.html](report/report.html). Kopīgā `snake_env.py` nav mainīta. Mana karte: `karte.txt`.

## Faili

| Fails | Ko dara |
|---|---|
| `agent.py` | `AGENT_NAME`, `act(view)`: `state_of` (stāvoklis) → Q tabula → labākā darbība. Tabulu nolasa pirmajā gājienā |
| `train.py` | `play` (viena spēle + Q formula), `train`, `evaluate`, eksperimenti, grafiki un atskaite |
| `live.py` | Tkinter logs: `learn_step` (viens solis + Q formula), `draw`, `tick` |
| `q_table.json` | Iemācītā tabula: `"0,1,0,..."` (stāvoklis kā teksts) → `[Q taisni, Q pa labi, Q pa kreisi]` |
| `karte.txt` | Sava karte (18×18, iekšējās sienas un „kabatas”) pārneses pārbaudei |

## Kā čūska mācās

1. **Stāvoklis** ir 14 jā/nē skaitļi: 11 no `basic_features` (briesmas blakus, virziens, ābola puse) +
   3 mani: vai briesmas ir **2 šūnas tālāk** taisni / pa labi / pa kreisi.
2. **Izvēle (ε-greedy):** ar varbūtību ε nejauša darbība (izpēte), citādi tā ar lielāko Q.
3. **Atjaunošana:** `Q(s,a) ← Q(s,a) + α·(r + γ·max Q(s',a') − Q(s,a))`, α = 0,1, γ = 0,9.
   `r` ir atalgojums (+10 ābols, −10 nāve, −0,01 solis), `γ·max Q(s',a')` ir labākais, ko var sagaidīt no
   nākamā stāvokļa; spēles beigās tas ir 0.

## Eksperimenti (vidēji āboli, sēklas 42-61, ε = 0)

| Aģents | karte_1 | karte_2 | karte_3 | karte (mana) |
|---|---:|---:|---:|---:|
| Nejaušais | 0,05 | 0,10 | 0,10 | 0,00 |
| A. Bāzes (11 pazīmes, ε=0,1, karte_1, 3000 spēles) | 20,25 | 11,10 | 3,45 | 6,15 |
| B. + ε samazināšana 1 → 0,01 | 18,80 | 8,60 | 7,50 | 2,90 |
| C. + 3 papildpazīmes | 21,00 | 10,85 | 3,20 | 1,65 |
| **D. + treniņš 5 kartēs (20 000 spēles)** | 19,75 | **17,65** | **8,85** | 2,60 |

Turnīrā (`snake/tournament.py`): 20,9 / 12,8 / 9,1, vidēji 14,2.

## Secinājumi

- Jebkurš iemācīts aģents ir simtiem reižu labāks par nejaušo (0,05 → ~20 ābolu kartē karte_1).
- **Sienas:** bāzes aģents, trenēts tikai tukšā kartē, karte_3 apēd tikai 3,45. Viņš nekad nav redzējis
  iekšējās sienas, tāpēc stāvokļi ar „briesmas pa labi, ābols pa labi” viņam nozīmē tikai kartes malu.
- **Treniņš visās kartēs (D)** dod lielāko uzlabojumu kartēs ar sienām (karte_2: 11 → 17,7; karte_3: 3,5 → 8,9).
- **ε samazināšana** sākumā ļauj daudz izpētīt, beigās spēlēt gandrīz bez nejaušības.
- **Papildpazīmes** vienas pašas tukšā kartē daudz nedod, bet kopā ar sienu kartēm palīdz laicīgi pagriezties.
- **Pārnese uz manu karti ir vāja** (2,6): tajā ir šauras kabatas un U formas sienas. Pazīmes redz tikai 2 šūnas
  uz priekšu, tāpēc čūska iebrauc kabatā un nevar izbraukt. Lai to labotu, vajadzētu pazīmi „cik brīvas vietas
  ir aiz šī gājiena”.
- Q tabula nederētu, ja stāvoklis būtu viss laukums: 2^(256) stāvokļu, katru redzētu tikai vienreiz, un nekas netiktu
  vispārināts. 14 jā/nē pazīmes dod tikai ~2000 stāvokļu, ko var iemācīties.
