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

## Kā darbojas

- `grid` ir saraksts ar sarakstiem: 1 = dzīva šūna, 0 = tukša.
- `count_neighbors` saskaita 8 kaimiņus. `% ROWS` un `% COLS` savieno malas.
- `next_generation` veido **jaunu** režģi, lai visas šūnas mainītos vienlaikus.
- `tick` izsauc sevi atkal ar `window.after`, tā simulācija iet, bet logs nesastingst.
