# Tic-Tac-Toe bots — Martins Fridenbergs

```
python bot.py   # pārbaude
python gui.py   # spēle pret botu
```

## Kā bots domā

Katrai brīvai rūtiņai blakus akmeņiem četros virzienos saskaita, cik akmeņu pēc kārtas sanāktu un cik gali
paliek brīvi (`line_length`). Par to dod punktus (`line_points`): pieci pēc kārtas 1 000 000, atvērts četrinieks
100 000, atvērts trijnieks 5000 utt.

Rūtiņas vērtība = `mani punkti × 1,1 + pretinieka punkti`. Tātad bots uzvar, ja var, citādi bloķē pretinieku.
Bots skatās tikai vienu gājienu uz priekšu, tāpēc ir ļoti ātrs (dažas ms, limits 1 s).

**Swap2:** noliek X centrā, O pa diagonāli, otru X atstatus; kā 2. spēlētājs ņem O; pēc `PLACE_TWO` izvēlas O,
jo O iet nākamais.

**GUI:** bots noliek 3 sākuma figūras, tu izvēlies X vai O, tad spēlē pārmaiņus.

## Rezultāti pret testa botiem (2 partijas katram)

| Pretinieks | Rezultāts |
|---|---|
| IQ 1 | 2 uzvaras |
| GreedyAI 2 | 2 uzvaras |
| Iterative Negamax | 2 zaudējumi |
| Peteris v1 | 2 zaudējumi |

Tehnisku zaudējumu nav. Stiprākie boti redz vairākus gājienus uz priekšu (dubultdraudus), mans tikai vienu.
