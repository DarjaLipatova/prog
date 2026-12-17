# Ceļa zīmju atpazīšana (GTSRB) — Martins Fridenbergs

```
pip install -r requirements.txt
python live.py       # logs: modelis mācās tiešraidē (~1-2 min)
python train.py      # pilnais treniņš, 4 eksperimenti (~10 min)
python evaluate.py   # gala vērtējums testa kopā + report/report.html
```

Atskaite: [report/report.html](report/report.html). Dati (`signs/data/`) un svari (`best.pt`) Git netiek likti.

## Faili

| Fails | Ko dara |
|---|---|
| `common.py` | `load_images` (izgriež zīmi pēc Roi, 32×32), `make_model` (CNN), `augment`, `train_epoch`, `predict` |
| `train.py` | 4 eksperimenti, labāko izvēlas pēc **validācijas** precizitātes, saglabā `best.pt` un `results.json` |
| `evaluate.py` | Vienīgā vieta, kur lieto testa kopu: accuracy, macro F1, 6 attēli un `report.html` |
| `live.py` | Ātrs treniņš ar katru 8. attēlu, logā līknes un 9 zīmes ar minējumu |

## Modelis

3 konvolūcijas bloki (`Conv2d` 3×3 → `ReLU` → `MaxPool`, 32/64/128 filtri), tad `Linear` 256 un `Linear` 43.
Konvolūcija ar mazu filtru „slīd” pa attēlu un meklē rakstus (malas, krāsas), `MaxPool` attēlu samazina 2 reizes.

## Eksperimenti (validācijas accuracy, 10 epohas)

| Eksperiments | Val acc |
|---|---:|
| A. Bāzes CNN | 0,9328 |
| B. + BatchNorm | 0,9783 |
| C. + Dropout 0,5 | 0,9812 |
| **D. + augmentācija** (nobīde ±3 px, spilgtums 0,6–1,4) | **0,9838** |

- **BatchNorm** dod lielāko lēcienu: normalizē slāņu izejas, treniņš stabilāks un ātrāks.
- **Dropout** samazina pārmācīšanos: bāzes modelis treniņā sasniedz 99,9 %, bet validācijā tikai 93 %.
- **Augmentācija** iemāca nepievērst uzmanību nobīdei un gaismai. Spoguļošanu nelietojam — „pa labi” kļūtu par „pa kreisi”.

## Gala rezultāts testa kopā (12 630 attēli)

**Accuracy 98,00 %, macro F1 0,977** (mērķis ≥ 95 %).

Biežāk sajauktās „dvīņu zīmes”: 120 → 80 km/h (25×), 100 → 120 km/h (24×), bīstami pagriezieni → citas briesmas (17×),
iebraukt aizliegts → STOP (15×). Ātruma zīmes atšķiras tikai ar cipariem, 32×32 attēlā tie ir dažu pikseļu lieli.

## 3 pārliecinātākās kļūdas (7. att.)

1. **50 km/h → 30 km/h (100 %)** — attēls ļoti tumšs, cipars „5” gandrīz nav redzams, un tā forma līdzīga „3”.
2. **Pa labi → Taisni vai pa labi (100 %)** — bulta vispirms iet uz augšu un tad pagriežas, tāpēc izskatās kā abas zīmes kopā.
3. **Nelīdzens ceļš → Ceļa darbi (99 %)** — pārgaismots, izplūdis attēls: redzams sarkanais trīsstūris, bet simbols iekšā nav saprotams.
