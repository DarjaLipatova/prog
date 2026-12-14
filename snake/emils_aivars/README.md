# Čūska, kas mācās – Emīls Aivars

Q-learning ar vārdnīcu, seed=42. Treniņa spēļu sēklas sākas ar 1042. Modeļa izvēlei lietotas sēklas 100–109; gala pārbaudei 42–61. Papildu pazīmes norāda šķērsli divu soļu attālumā. Atalgojuma papildinājums treniņā ir neliela izmaiņa pēc attāluma līdz ābolam; gala spēles vide nav mainīta.

## Eksperimenti
| Modelis | Pārbaudes vidējais (1–3) | Pēdējo 100 treniņu vidējais |
|---|---:|---:|
| Bāzes Q | 7.17 | 5.29 |
| Samazina epsilon | 10.57 | 13.15 |
| Vairākas kartes | 13.53 | 3.50 |
| Papildu pazīmes un atalgojums | 7.47 | 3.91 |

## Gala pārbaude (20 spēles katrā kartē)
| Karte | Nejaušais | Bāzes | Labākais |
|---|---:|---:|---:|
| karte_1 | 0.00 | 19.65 | 17.95 |
| karte_2 | 0.00 | 5.55 | 11.30 |
| karte_3 | 0.05 | 5.05 | 6.65 |
| karte_4 | 0.15 | 1.55 | 0.75 |
| karte_5 | 0.00 | 0.55 | 0.50 |
| sava | 0.00 | 3.25 | 5.60 |

## Secinājumi
Izvēlēts Vairākas kartes, jo pārbaudes vidējais kartēs 1–3 ir 13.53 āboli. Turnīra sēklas 42–61 izmantotas tikai gala vērtēšanai. Savā kartē treniņš nenotika.
Pirmajās trīs kartēs nejaušais aģents vidēji ieguva 0.02, bāzes aģents 10.08, labākais aģents 11.97 ābolus.
Bāzes aģents bez iekšējām sienām ieguva 19.65, kartē 2 5.55, kartē 3 5.05 ābolus. Tuvākās briesmas ne vienmēr parāda, kā apiet šķērsli tālāk uz priekšu.
Biežākais nāves iemesls: Riņķošana.

[HTML atskaite](report/report.html)

## Palaišana
```bash
python snake/emils_aivars/live.py
python snake/emils_aivars/train.py
```
