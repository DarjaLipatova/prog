# Labirints — Martins Fridenbergs

```
python maze.py
```

Tikai Tkinter (standarta bibliotēka).

## Ko dara

- Pati atrod visas `.txt` kartes mapē `maze/` (arī kursa biedru), izlaiž failus, kur nav tieši viena `A` un `B`.
- Kreisajā pusē izvēlies karti, spied **BFS** vai **DFS**: pelēkas ir izpētītās šūnas, pēc tam PacMan iet pa ceļu.
- **Salīdzināt** izdrukā konsolē soļus un laiku visām kartēm un abiem algoritmiem.
- Sava karte: `martins_fridenbergs_31x51.txt` (ar cilpām, lai ir vairāki ceļi).

## Kā darbojas

Viena funkcija `search` dara abus algoritmus. Atšķirība ir tikai vienā rindā:
- **BFS** ņem šūnu no rindas **sākuma** (`todo.pop(0)`) — vispirms apskata tuvās šūnas, tāpēc atrod īsāko ceļu.
- **DFS** ņem šūnu no rindas **beigām** (`todo.pop()`) — iet dziļumā, ceļš var būt garāks.

`came_from` atceras, no kuras šūnas atnācām; ceļu saliek, ejot atpakaļ no B līdz A.

## Salīdzinājums

| Karte | Alg. | Soļi | ms |
|---|---|---:|---:|
| maze_201x301 | BFS | 5848 | 66 |
| maze_201x301 | DFS | 5848 | 32 |
| martins_fridenbergs_31x51 | BFS | 152 | 1,5 |
| martins_fridenbergs_31x51 | DFS | 180 | 0,7 |

**Secinājumi:**
- BFS vienmēr atrod īsāko ceļu. Manā kartē ar cilpām DFS atrod garāku (180 pret 152).
- Kopīgajā 201x301 kartē ir tikai viens ceļš, tāpēc abi atrod 5848 soļus.
- DFS bieži ir ātrāks, jo „metas” vienā virzienā un apskata mazāk šūnu.
