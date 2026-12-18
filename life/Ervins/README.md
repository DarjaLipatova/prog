# LIFE / LAB

Konveja dzīves spēle ar 64 × 40 šūnu laukumu. Windows vidē atver **Palaist.bat**
vai mapē `life/Ervins` palaid `python main.py`. Vajadzīgs Python 3 ar Tkinter.
Papildu pakotnes un interneta savienojums simulācijai nav vajadzīgi.

## Pirmais mēģinājums

Sākumā redzams raksts **101** pēc 279 soļiem ar 72 dzīvām šūnām.
Spied **1**, lai sāktu no nulles, tad piecas reizes spied **N**.
Raksts atgriezīsies sākuma stāvoklī, un blakus populācijas grafikam parādīsies **P5**.

## Vadība

| Darbība | Vadība |
|---|---|
| Sākt vai apturēt | Atstarpe |
| Nākamā paaudze | N vai bulta pa labi |
| Zīmēt vai dzēst | Kreisā vai labā peles poga, var vilkt |
| Raksti 101, Pulsar un Gosper glider gun | 1, 2, 3 |
| Nejaušs laukums vai notīrīt | R vai C |
| Rakstu bibliotēka | L vai Life Lexicon poga |
| Pārlūkot | Peles ritenis, ↑, ↓, Page Up, Page Down, Home, End |
| Meklēt pēc nosaukuma sākuma | Raksti bibliotēkā, Backspace dzēš burtu |
| Ielādēt izvēlēto rakstu | Enter, dubultklikšķis vai ielādes poga |
| Aizvērt bibliotēku | Esc vai klikšķis ārpus loga |
| Saglabāt vai atvērt savu laukumu | Ctrl+S vai Ctrl+O |

Labajā pusē var mainīt tempu no 1 līdz 60 paaudzēm sekundē, ieslēgt rediģēšanu
darbības laikā, režģi, savienotas malas un šūnu pēdas. Faktiskais temps atkarīgs no datora.
Savienojot malas, šūnas pretējā malā kļūst par kaimiņiem. Citādi vietas ārpus laukuma ir tukšas.

## Kā tas darbojas

Katrai dzīvajai šūnai pieskaita vienu kaimiņu astoņām apkārtējām pozīcijām.
Nākamo paaudzi veido atsevišķi. Dzīva šūna izdzīvo ar diviem vai trim kaimiņiem,
bet tukša kļūst dzīva ar tieši trim (B3/S23). Jaunās šūnas ir piparmētru zaļas,
no trešās paaudzes tās ir zilas. Pēdas izdziest četru soļu laikā un netiek skaitītas
kā dzīvas šūnas. Grafiks rāda pēdējos 180 populācijas mērījumus. Atkārtošanos
meklē pēdējās 64 paaudzēs, salīdzinot dzīvo šūnu pozīcijas neatkarīgi no krāsas.

## Rakstu avots

Stephen A. Silver, [Life Lexicon](https://conwaylife.com/ref/lexicon/lex_home.htm).
Shēmas iegūtas no [Golly kopijas](https://github.com/AlephAlpha/golly/tree/master/Help/Lexicon).
Failā `lexicon.json` tās pārveidotas JSON formātā, atlasot 680 laukumā ietilpstošus
rakstus un variantus. Šī rakstu kolekcija tiek izplatīta ar
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) licenci.
Lai atjaunotu kolekciju no interneta, palaid `python import_lexicon.py`.

## Pārbaudes

`python -m unittest -v` pārbauda visus 512 centrālās šūnas un astoņu kaimiņu
stāvokļus, figūru periodus, planiera pārvietošanos, malu savienošanu,
rakstu izmērus un saglabātā laukuma atjaunošanu.
