# Enia — GTSRB ceļa zīmju atpazīšana

Uzdevuma prasības: [signs/RULES.md](../RULES.md).

## Rezultāti testa kopā

- Accuracy: **99.02%**
- Macro F1: **0.9857**

## Eksperimenti (validācijas kopa)

| Variants | Labākā epoha | Validation accuracy | Validation macro F1 |
|---|---:|---:|---:|
| spatial_roi_aug | 22 | 99.09% | 0.9850 |
| roi_augmentation | 8 | 68.14% | 0.5617 |
| roi_balanced | 7 | 62.38% | 0.5730 |
| roi_crop | 8 | 50.03% | 0.3528 |
| baseline | 8 | 41.05% | 0.2834 |

Varianti salīdzina bāzes modeli, `Roi` izgriešanu, augmentāciju, BatchNorm/Dropout, klašu līdzsvarošanu un telpisku klasifikācijas galvu.

## Pārliecinātākās kļūdas

- Patiesība **100 km/h**, prognoze **120 km/h** (100.0%); `Test/07330.png`. Abas ir apaļas ātruma ierobežojuma zīmes; attēls ir tumšs vai izplūdis, tāpēc mazais centrālais cipars ir grūti salasāms.
- Patiesība **50 km/h**, prognoze **30 km/h** (100.0%); `Test/02494.png`. Abas ir apaļas ātruma ierobežojuma zīmes; attēls ir tumšs vai izplūdis, tāpēc mazais centrālais cipars ir grūti salasāms.
- Patiesība **Citas briesmas**, prognoze **Luksofors** (100.0%); `Test/02054.png`. Abas ir brīdinājuma trijstūra zīmes ar centrālu simbolu; šajā attēlā simbola kontūras un gaismas punkti ir viegli sajaucami.

## Atskaites grafiki

[Atvērt pilno HTML atskaiti](report/report.html).

## Palaišana

```powershell
python signs/Enia/live.py
python signs/Enia/train.py
python signs/Enia/evaluate.py
```
