# Raivo Nerets — GTSRB

## Ceļa zīmju atpazīšana

Izveidots CNN neironu tīkls 43 ceļa zīmju
klašu atpazīšanai.

[Atvērt grafisko atskaiti](report/report.html)

## Eksperimentu rezultāti

| Modelis | Epoha | Validācija |
|---|---:|---:|
| Bāze | 9 | 96.48% |
| + BatchNorm | 19 | 97.87% |
| + Dropout | 20 | 98.53% |
| + Augmentācija | 18 | 98.71% |

## Gala rezultāts

+ Augmentācija, 18. epoha. Testa Accuracy 99.31%, macro F1 0.9910.

## Biežāk jauktās ceļa zīmes

Biežāk jauktas 100 km/h un 120 km/h (13 reizes).

## Trīs lielāko kļūdu analīze

Test/02054.png — Citas briesmas → Luksofors (100.000%). Iespējamais iemesls — mazs sākotnējais attēls.

Test/05268.png — Citas briesmas → Luksofors (99.998%). Iespējamais iemesls — pēc samazināšanas līdz 32×32 var zust atšķirīgas detaļas.

Test/02494.png — 50 km/h → 30 km/h (99.989%). Iespējamais iemesls — zems gaišums (47/255), vāji izteiktas malas, līdzīgi ātruma zīmju cipari.

## Datu sagatavošana

- ROI izgriešana
- Attēlu izmērs 32x32
- Normalizācija
- Seed 42
- Dalīšana pa attēlu sērijām

## Eksperimenti

Uzlabojumi tiek pievienoti secīgi.

1. Bāzes CNN
2. Batch Normalization
3. Dropout
4. Datu augmentācija

Labākais modelis izvēlēts pēc validācijas
precizitātes.

## Palaišana

python live.py

python train.py

python evaluate.py
