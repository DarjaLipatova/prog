# Game of Life

Konveja šūnu automāts ar grafisko saskarni (tkinter).

```
python life.py
```

Vajadzīga tikai Python standarta bibliotēka, tāpēc `requirements.txt` nav.

## Vadība

| Darbība | Kā |
|---|---|
| Sākt / apturēt | `Space` vai poga |
| Viens solis | `N` |
| Nejaušs laukums | `R` |
| Notīrīt | `C` |
| Zīmēt / dzēst | kreisā poga (klikšķis uz dzīvas šūnas to dzēš), labā poga dzēš |
| Figūra | izvēlies sarakstā, klikšķini laukumā; `E` pagriež, `Esc` vai labā poga atceļ |

## Papildinājumi

- **Krāsas pēc vecuma.** Jaunās šūnas ir dzeltenas, vecās zilas un violetas. Tā uzreiz var atšķirt stabilās
  figūras no tām, kas mainās. Izdzisušās šūnas dažas paaudzes atstāj blāvas pēdas.
- **Gatavas figūras.** Glaiders, kosmosa kuģis, pulsārs, pentadekatlons, Gospera lielgabals, R-pentomino,
  zīle un citas, ar priekšskatījumu un pagriešanu.
- **Citi noteikumi.** Var izvēlēties gatavu (HighLife, Seeds, Day & Night, Labirints, ...) vai ierakstīt
  savu formā `B3/S23`: B nosaka, cik kaimiņu vajag dzimšanai, S — cik vajag izdzīvošanai.
- **Tors.** Ja ieslēgts, laukuma pretējās malas ir savienotas. Ja izslēgts, aiz malas šūnu nav.
- **Saglabāšana un ielāde** `.cells` formātā. Var ielādēt arī figūras no LifeWiki.
- **Populācijas grafiks** pēdējām 220 paaudzēm.
- **Divi spēlētāji.** Šūnas ir sarkanas vai zilas. Jaunā šūna pieder tam, kuram ap to ir vairāk šūnu.
- **Duelis.** Katrs spēlētājs savā laukuma pusē novieto līdz 40 šūnām. Pēc 300 paaudzēm uzvar tas, kuram
  ir vairāk šūnu.
