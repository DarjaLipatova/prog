# Enia — Q-learning čūska

Uzdevuma prasības: [snake/RULES.md](../RULES.md).

## Eksperimenti

| Variants | Kartes | Epizodes | Validācijas vidējie āboli | Q stāvokļi |
|---|---|---:|---:|---:|
| Bāze: 11 pazīmes, karte_1 | karte_1 | 1600 | 8.58 | 237 |
| Attāluma pazīmes, karte_1 | karte_1 | 2200 | 4.54 | 1273 |
| Apmācība kartēs 1–3 | karte_1, karte_2, karte_3 | 4000 | 7.21 | 1547 |
| Potenciāla atalgojums + kartes 1–3 | karte_1, karte_2, karte_3 | 4000 | 7.54 | 1631 |

Labākais variants pēc validācijas: **Bāze: 11 pazīmes, karte_1**.
Izvēlētā aģenta vidējais rezultāts sešās pārbaudes kartēs: **5.41 āboli spēlē**.

## Secinājumi

Uz sienu kartēm labākais aģents vidēji ieguva 5.70 ābolus kartē 2 un 1.55 kartē 3, kamēr nejaušais ieguva 0.00 un 0.05. Sienas samazina rezultātu, jo bāzes Q tabula redz tikai tūlītējās briesmas, kustības virzienu un ābola pusi; tā neattēlo visu karti vai maršrutu.

Uz netrenētās Enia kartes aģents ieguva 3.95 ābolus spēlē, salīdzinot ar nejaušā aģenta 0.05; tas rāda pārnesi uz savu karti.

## Novērtējums

Salīdzinājums lieto nejaušo politiku, bāzes Q tabulu un labāko tabulu uz vienādām sēklām. `karte.txt` apmācībā netika izmantota, tāpēc tās rezultāts rāda pārnesi uz neredzētu karti.

## Atskaites grafiki

[Atvērt automātiski izveidoto HTML atskaiti](report/report.html).

## Palaišana

```powershell
python snake/Enia/live.py
python snake/Enia/train.py
python snake/Enia/report.py
python snake/tournament.py
```
