# Ceļa zīmju atpazīšana (GTSRB)

**Testa kopa (12 630 attēli): accuracy 97.93%, macro F1 97.16%.** Mērķis: vismaz 95%.

Gala modelis: 5. + klašu svari. Attēli izgriezti pēc `Roi` un pārveidoti uz 32×32; treniņš un validācija dalīti pa sērijām (`split_train_val`, seed 42); testa kopa izmantota tikai šim gala vērtējumam.

## Eksperimenti (validācijas kopa)

| Versija | Val. accuracy | Val. loss |
|---|---:|---:|
| 1. Bāze: 3 Conv slāņi | 93.81% | 0.320 |
| 2. + augmentācija | 95.70% | 0.221 |
| 3. + BatchNorm | 96.69% | 0.155 |
| 4. + Dropout 0,3 | 97.45% | 0.129 |
| 5. + klašu svari | 97.87% | 0.083 |

Katrs nākamais eksperiments pievieno vienu uzlabojumu iepriekšējam. Spoguļošana augmentācijā netiek lietota, jo tā maina zīmju nozīmi (piemēram, "pa labi" kļūtu par "pa kreisi").

## Kļūdu analīze

1. Patiesība 'Citas briesmas', modelis 'Luksofors' ar 100%: attēls ir ļoti mazs un izplūdis, zīmes 'Citas briesmas' un 'Luksofors' izskatās līdzīgas.
2. Patiesība 'Bērni', modelis 'Velosipēdisti' ar 100%: zīmes 'Bērni' un 'Velosipēdisti' izskatās līdzīgas.
3. Patiesība 'Citas briesmas', modelis 'Luksofors' ar 100%: zīmes 'Citas briesmas' un 'Luksofors' izskatās līdzīgas.

## Palaišana

- `python live.py` — grafiskā vide, ātrs treniņš tiešraidē
- `python train.py` — pilnais treniņš ar eksperimentiem (saglabā `model.pt`, `results.json`)
- `python evaluate.py` — gala vērtējums testa kopā un `report/report.html`

Atskaite: [report/report.html](report/report.html)
