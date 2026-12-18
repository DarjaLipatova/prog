# Čūska, kas mācās — Sabīne Turlaja

Vērtēšana veikta uz projekta kopīgajām kartēm.

## Palaišana
No repozitorija saknes: `python snake/sabine_turlaja/train.py` un `python snake/sabine_turlaja/live.py`.
Nepieciešams Python ar tkinter, numpy un matplotlib. Kopīgo snake_env.py un maps/ nemaina.
Windows PowerShell, ja jau ir .venv: `uv pip install --python .venv\Scripts\python.exe numpy matplotlib`,
tad `.\.venv\Scripts\python.exe .\snake\sabine_turlaja\train.py`.
Animācija: palaid live.py bez slēdžiem, lai atvērtu logu. Train.py saglabā iemācīto tabulu un pārraksta atskaiti.
Pirms Pull Request pārliecinies, ka atskaite vairs nav atzīmēta kā izmēģinājuma atskaite.

## Eksperimenti
1600 spēles katrai konfigurācijai; RNG seed 42, treniņa spēles seed 1001–2600; modeļa izvēle – 10000–10011; testa spēles – 42–61.
| Eksperiments | Parametri (α, γ; ε kritums) | Treniņa kartes | Validācijas vidējais |
|---|---|---|---:|
| Bāze | 0.15, 0.9; 0.8; papildu atl. 0 | karte_1 | 11.17 |
| Parametri | 0.25, 0.95; 0.55; papildu atl. 0 | karte_1 | 10.39 |
| Relatīvas pazīmes | 0.25, 0.95; 0.55; papildu atl. 0 | karte_1 | 12.64 |
| Vairākas kartes | 0.25, 0.95; 0.55; papildu atl. 0 | karte_1, karte_2, karte_3 | 9.72 |
| Atalgojuma papildinājums | 0.25, 0.95; 0.55; papildu atl. 0.35 | karte_1, karte_2, karte_3 | 9.78 |
| Brīvās izejas | 0.2, 0.95; 0.6; papildu atl. 0.12 | karte_1, karte_2, karte_3 | 4.36 |

## Testa rezultāti (vidēji āboli, 20 spēles)
|Aģents|karte_1|karte_2|karte_3|karte_4|karte_5|Sava karte|
|---|---|---|---|---|---|---|
|Nejaušais|0.00|0.00|0.05|0.15|0.00|0.00|
|Bāze|22.35|6.05|6.35|3.20|0.55|8.10|
|Labākais: Relatīvas pazīmes|22.60|6.75|3.20|4.95|0.70|5.50|

Labākais pēc validācijas: **Relatīvas pazīmes**. Sava karte netika izmantota ne treniņā, ne modeļa izvēlē.
- 1. Mācīšanās līkne: Labākā validācijas konfigurācija: Relatīvas pazīmes. Tās pirmo 50 spēļu vidējais ir 0.10, pēdējo 50 – 13.08 āboli.
- 2. Pirms un pēc: Kontrolspēlē pēc 10, 100 un 1000 treniņiem iegūti attiecīgi 0, 4 un 25 āboli. Viena spēle neparāda visu aģenta stabilitāti.
- 3. Aģentu salīdzinājums: Trijās turnīra kartēs nejaušais: 0.02, bāzes: 11.58, labākais: 10.85 āboli. Savā netrenētajā kartē: 5.50 āboli.
- 4. Nāves iemesli: Biežākais spēles beigu iemesls: riņķošana (76 spēles).
- 5. Nāves vietu siltumkarte: Sarkanā krāsa rāda, kur beidzās spēles. Ārējā josla ļauj attēlot arī triecienus ārpus kartes.

## Secinājums
Bāzes aģents: karte_1 22.35, karte_2 6.05, karte_3 6.35 āboli. Labākais: karte_2 6.75, karte_3 3.20. Sienas var paslēpt vajadzīgo informāciju par ceļu aiz šķēršļa; lokālā pazīme neapraksta visu karti.
Q vērtības mācās no atalgojuma. Bāzes pazīmes redz tikai blakus esošus šķēršļus; relatīvās pazīmes ļauj atšķirt tuvākos šķēršļus, bet neplāno ceļu. Brīvo izeju pazīmes saskaita tuvākās pieejamās šūnas. Lielāks karšu dažādums treniņā var palīdzēt pārnesei. Rezultāti ir mērījumi ar šīm kartēm, nevis garantija citās.

## Aizstāvēšana
- Q(s,a) ir gaidāmā atalgojuma novērtējums; α nosaka atjauninājuma lielumu, γ – nākotnes atalgojuma nozīmi.
- ε=0 nozīmē neizpētīt jaunas darbības, ε=1 – vienmēr izpētīt nejauši.
- Pilna laukuma kodējums radītu pārāk daudz atšķirīgu stāvokļu.
- BFS izmanto zināmu karti ceļa atrašanai, bet mans aģents izmanto tikai iemācītās Q vērtības.

[Grafiskā atskaite](report/report.html)
