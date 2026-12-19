# 5. praktiskais darbs: Ceļa zīmju atpazīšana (GTSRB)

- **Autore:** Darja Ļipatova
- **Bibliotēka:** PyTorch
- **Reproducējamība:** `seed=42`
- **Attēla izmērs (labākajam modelim):** `40×40`, klašu skaits: `43`
- **Pilnā treniņa ilgums:** `69 440.1 s` (~19 h 17 min)
- **Vizuālā atskaite:** [report/report.html](report/report.html)

## Palaišana

No repozitorija saknes (`prog/`):

```bash
# Grafiskā vide (ātrs treniņš tiešraidē, 1/8 datu, bez testa kopas)
python uzdevumi/signs/darja_lipatova/live.py

# Pilnais treniņš un gala vērtējums
python uzdevumi/signs/darja_lipatova/train.py
python uzdevumi/signs/darja_lipatova/evaluate.py
```

Ja komandas tiek palaistas tieši no mapes `uzdevumi/signs/darja_lipatova/`, izmantot `python live.py`, `python train.py` un `python evaluate.py`.

## Eksperimentu tabula (validācijas kopa)

Testa kopa un `live.py` rezultāti tabulā nav iekļauti; modelis un epohu skaits izvēlēti pēc validācijas kopas.

| Nr. | Eksperiments / izmaiņas | Val Accuracy | Piezīme |
|---|---|---|---|
| 1 | 1. Bāzes CNN (32×32) | 98.85 % | Bāzes modelis |
| 2 | 2. + BatchNorm & Dropout (32×32) | 99.92 % | +1.07 procentpunkti pret bāzes modeli |
| 3 | 3. + Augmentācija & 40×40 (Labākais) | 99.94 % | +0.02 procentpunkti pret 2. eksperimentu; 18 epohas |

### Labākā modeļa treniņa dinamika (18 epohas, validācija)

- **Labākais `val_acc`:** `99.94 %` (`0.99936`) — **10. epoha** (`val_loss = 0.00395`, `val_macro_f1 = 99.92 %`).
- **Zemākais `val_loss`:** `0.00339` — **11. epoha** (`train_loss = 0.00328`, `val_acc = 99.91 %`, `val_macro_f1 = 99.92 %`).
- **Augstākais `val_macro_f1`:** `99.92 %` (`0.99919`) — **12. epoha** (`val_acc = 99.91 %`, `val_loss = 0.00366`).
- **Pārmācīšanās pazīmes:** pēc 11. epohas `train_loss` turpināja kristies no `0.00328` līdz `0.00126` (18. epohā), bet `val_loss` svārstījās nedaudz augstāk (`0.00345–0.00413`) un `val_acc` vairs nepārsniedza 10. epohas rezultātu (`99.90–99.91 %`). Pārmācīšanos mazina *BatchNorm*, *Dropout* un kosinusoidālais mācīšanās ātruma samazinājums.

## Gala rezultāts testa kopā

- **Izvēlētais modelis:** `3. + Augmentācija & 40×40 (Labākais)` (`model_weights.pt`, netiek augšupielādēts repozitorijā)
- **Test Accuracy:** `99.08 %` (mērķis: ≥ 95 %)
- **Test Macro F1:** `98.69 %`
- **Biežākās savstarpējās kļūdas (“dvīņu zīmes”):**
  - `60 km/h` → `80 km/h` (`9` gadījumi)
  - `Apledojums / sniegs` → `Bīstams pagrieziens pa labi` (`8` gadījumi)
  - `Ceļa darbi` → `Galvenais ceļš krustojumā` (`8` gadījumi)
  - `Vairāki pagriezieni` → `Galvenais ceļš krustojumā` (`7` gadījumi)
  - `Citas briesmas` → `Gājēji` (`4` gadījumi)

Grafikus (`training_curves.png`, `prediction_grid.png`, `confusion_matrix.png`, `feature_maps.png`) skatīt [report/report.html](report/report.html). Pirmā `Conv2D` slāņa filtri izceļ robežas, kontrastus un kontūru virzienus zīmes iekšienē un pie tās ārējās malas.

## Kļūdu analīze (3 vispārliecinošākās kļūdas)

1. **`GTSRB/Final_Test/Images/02494.ppm`** — patiesā klase: `50 km/h`, prognozēts: `30 km/h` (`100.0 %`).
   *Iemesls:* līdzīga forma, krāsa vai zems attēla kontrasts.
2. **`GTSRB/Final_Test/Images/06177.ppm`** — patiesā klase: `60 km/h`, prognozēts: `80 km/h` (`99.7 %`).
   *Iemesls:* līdzīga forma, krāsa vai zems attēla kontrasts.
3. **`GTSRB/Final_Test/Images/06090.ppm`** — patiesā klase: `Apledojums / sniegs`, prognozēts: `Bīstams pagrieziens pa labi` (`99.6 %`).
   *Iemesls:* līdzīga forma, krāsa vai zems attēla kontrasts.