# Raivo Nerets – Čūska, kas mācās

## Projekta mērķis

Izveidot aģentu, kas ar Q-learning palīdzību
iemācās savākt ābolus un izvairīties no šķēršļiem.

[Atvērt vizuālo atskaiti](report/report.html)

## Palaišana

Komandas jāizpilda mapē snake/raivo_nerets.

- `py -3.12 -m pip install -r requirements.txt`
- `py -3.12 live.py`
- `py -3.12 train.py`
- `py -3.12 ../tournament.py`

## Mācīšanās parametri

- Algoritms: Q-learning
- Spēles katram eksperimentam: 1400
- Seed: 42
- Alpha: no 0.22 līdz 0.04
- Gamma: 0.92
- Epsilon: no 0.55 līdz 0.012
- Treniņa spēļu seed: 1043–2442
- Validācijas seed: 8042–8053
- Turnīra seed: 42–61

Alpha nosaka jauno zināšanu ietekmi.
Gamma nosaka nākotnes atalgojuma nozīmi.
Epsilon kontrolē nejaušu darbību izvēli.

## Eksperimenti

Katrs nākamais variants saglabā iepriekšējās izmaiņas.

1. Skolotāja basic_features pirmajā kartē.
2. Treniņš trīs kartēs.
3. Ābola atrašanās vieta attiecībā pret čūsku.
4. Šķēršļu uztveršana divu soļu attālumā.
5. Papildu atalgojums par tuvošanos ābolam.

| Eksperiments | Validācijas vidējie āboli |
|---|---:|
| Bāze | 15.36 |
| Vairākas kartes | 11.67 |
| Relatīvā pozīcija | 12.61 |
| Divi soļi | 17.36 |
| Attāluma balva | 11.36 |


## Labākais variants

Izvēlēts **Divi soļi** pēc validācijas rezultāta.

## Gala rezultāti

Katrā kartē izspēlētas 20 spēles.

| Karte | Nejaušais | Bāze | Labākais |
|---|---:|---:|---:|
| Karte 1 | 0.00 | 16.00 | 20.15 |
| Karte 2 | 0.10 | 18.70 | 16.55 |
| Karte 3 | 0.00 | 11.10 | 11.90 |
| Karte 4 | 0.05 | 2.10 | 5.55 |
| Karte 5 | 0.00 | 1.20 | 1.80 |
| Mana | 0.00 | 5.60 | 4.85 |


## Secinājumi

Turnīra kartēs izvēlētais aģents vidēji ieguva
16.20 ābolus spēlē.

Bāzes aģents ieguva 15.27,
savukārt nejaušais aģents 0.03.

Bāzes aģents pirmajā kartē ieguva 16.00,
otrajā 18.70, bet trešajā 11.10.

Sarežģītās kartēs tuvākās briesmas nesniedz
pietiekamu informāciju par to, kur beidzas siena
un kā sasniegt ābolu.

Vienāds novērojums dažādās vietās var prasīt
atšķirīgus pagriezienus. Tādēļ čūska dažreiz
riņķo un zaudē spēli.

## Pārnese uz nepazīstamu karti

Ceturtā, piektā un mana izveidotā karte
netika izmantota pilnajā treniņā.

Manā kartē izvēlētais aģents ieguva
4.85 ābolus, bet bāzes aģents
5.60 ābolus spēlē.

Atšķirīgie rezultāti parāda, ka vienās kartēs
iemācīta uzvedība var būt mazāk efektīva
citādā šķēršļu izvietojumā.

## Izmantotās bibliotēkas

- Python
- NumPy
- Matplotlib
