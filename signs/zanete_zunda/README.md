# QUEEN Z — GTSRB

**Autore:** Žanete Zunda

## Projekta mērķis

Ceļa zīmju atpazīšana ar konvolūcijas neironu tīklu (CNN), izmantojot 43 klases.

## Eksperimentu rezultāti

| Modelis | Validation accuracy | Epoha |
|---|---:|---:|
| Baseline CNN | 87.15% | 13 |
| + BatchNorm | 95.47% | 5 |
| + Augmentation | 96.60% | 13 |
| + Dropout and deeper CNN | 98.75% | 12 |

## Gala testa rezultāti

- Labākais modelis: + Dropout and deeper CNN
- Test Accuracy: 98.34%
- Macro F1-score: 96.44%
- Testa attēli: 12 630
- Klašu skaits: 43
- Seed: 42

## Kļūdu analīze

1. Patiesā klase: Sniegs / apledojums; prognoze: Slidens ceļš; pārliecība: 100.00%. Attēls ir ļoti gaišs un pikseļains. Abām zīmēm ir līdzīga trīsstūrveida forma un sarkana apmale. Iekšējais simbols nav pietiekami skaidri saskatāms.
2. Patiesā klase: 50 km/h; prognoze: 30 km/h; pārliecība: 99.99%. Attēls ir ļoti tumšs un ar zemu kontrastu. Cipari 5 un 3 ir grūti atšķirami, kas, iespējams, izraisīja kļūdaino prognozi.
3. Patiesā klase: 100 km/h; prognoze: 120 km/h; pārliecība: 99.99%. Zīmes iekšpuse ir tumša un izplūdusi. Abām zīmēm ir vienāda forma, bet ciparu atšķirības attēlā ir grūti saskatāmas.

## Grafiskā atskaite

[Atvērt pilno HTML atskaiti](report/report.html)

## Palaišana

No projekta galvenās mapes `prog`:

```bash
python3 -m pip install -r signs/zanete_zunda/requirements.txt
python3 signs/zanete_zunda/live.py
python3 signs/zanete_zunda/train.py
python3 signs/zanete_zunda/evaluate.py
```

Modeļa svari un datu kopa netiek iesniegti Git repozitorijā.
