# Game of Life — Martins Fridenbergs

```
python game_of_life.py
```

Tikai Tkinter (Python standarta bibliotēka), nekas papildus nav jāinstalē.

## Ko var darīt

- **Start / Pauze**, **Nejauši** (25 % šūnu dzīvas), **Glider** (ieliek figūru), **Notīrīt**.
- **Zīmēšana ar peli**: kreisā poga zīmē, labā dzēš (var arī vilkt).
- **Ātruma slīdnis** un dzīvo šūnu skaitītājs.
- Malas savienotas: kas iziet pa labi, ienāk no kreisās.
- **Noteikumu izvēlne**: citi dzimšanas un izdzīvošanas noteikumi (B = ar cik kaimiņiem piedzimst, S = ar cik izdzīvo):

| Variants | B / S | Kas notiek |
|---|---|---|
| Conway | B3 / S23 | klasiskā dzīves spēle |
| HighLife | B36 / S23 | gandrīz kā Conway, bet ir figūra, kas pati sevi kopē |
| Seeds | B2 / S | neviena šūna neizdzīvo, raksts ātri „eksplodē” |
| Day & Night | B3678 / S34678 | dzīvās un tukšās šūnas uzvedas līdzīgi, veidojas lieli laukumi |

## Kā darbojas

- `grid` ir saraksts ar sarakstiem: 1 = dzīva šūna, 0 = tukša.
- `count_neighbors` saskaita 8 kaimiņus. `% ROWS` un `% COLS` savieno malas.
- `next_generation` veido **jaunu** režģi, lai visas šūnas mainītos vienlaikus. Tā paņem izvēlētā varianta
  sarakstus no `RULES` un pārbauda, vai kaimiņu skaits ir sarakstā (`n in survive`, `n in born`).
- `tick` izsauc sevi atkal ar `window.after`, tā simulācija iet, bet logs nesastingst.
