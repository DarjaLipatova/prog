# Ceļa zīmju atpazīšana · Ervins

[Grafiskā atskaite](report/report.html)

Testa precizitāte 99.287%, macro F1 99.043%. Pareizi 12540 no 12630. Pēc validācijas izvēlēts variants «6 konvolūcijas un ilgāks treniņš», 19. epoha.

## Palaišana

No mapes `signs/Ervins` ar Python 3.12 un Tkinter. Vispirms izveido vidi ar
`python -m venv .venv` un aktivizē to ar `.venv\Scripts\Activate.ps1`.
Ja vide jau sagatavota, izmanto pogu `Palaist.bat` vai aktivizē vidi.

```powershell
python -m pip install -r requirements.txt
python live.py
python train.py
python evaluate.py
```

Pirmā lejupielāde un sagatavošana var aizņemt vairākas minūtes.
Tiešraide izmanto katru astoto treniņa attēlu un astoņas epohas. Tās rezultāti tabulā neietilpst.
Pilnajam treniņam ieteicama NVIDIA videokarte. Šeit izmantots PyTorch 2.6.0 ar CUDA 11.8.

## Eksperimenti validācijas kopā

| Variants | Epohas | Labākā epoha | Validācijas precizitāte | Val. loss |
| --- | --- | --- | --- | --- |
| Bāze | 8 | 7 | 96.679% | 0.1838 |
| + BatchNorm | 8 | 6 | 97.241% | 0.0980 |
| + Dropout | 8 | 7 | 98.212% | 0.0661 |
| + Augmentācija | 8 | 8 | 98.340% | 0.0523 |
| 6 konvolūcijas un ilgāks treniņš | 26 | 19 | 99.106% | 0.0392 |

Salīdzinājumā ar bāzes modeli labākais variants ieguva 2.427 procentpunktus validācijā. Pirmajos četros eksperimentos izmaiņas pret iepriekšējo variantu bija BatchNorm +0.562, Dropout +0.971, augmentācija +0.128 procentpunkti (skat. 3.–6. att.).

Izmantoju kopīgo dalījumu pa zīmju sērijām ar seed=42. Vienas zīmes gandrīz identiski kadri
nedrīkst nonākt abās kopās. Izgriezu zīmes pēc ROI, mainīju izmēru uz 32×32 un standartizēju
katru RGB attēlu. Modelis izmanto trīs konvolūciju blokus ar 32, 64 un 96 kanāliem,
ReLU un MaxPool, pēc tam 192 neironus un 43 klašu izvadi. Svari inicializēti no nulles.
Optimizators ir AdamW, zudums ir šķērsentropija. Pirmās četras rindas secīgi pievieno
BatchNorm, Dropout (40 %) un nelielus pagriezienus, nobīdes un mēroga maiņu bez spoguļošanas.
Pēdējais variants apvieno dziļāku tīklu un ilgāku treniņu, tāpēc šo izmaiņu ietekmes nevar nošķirt.

Klasēs ir no 210 līdz 2250 attēliem. Macro F1 katrai klasei dod vienādu svaru, tāpēc retās zīmes rezultātu ietekmē vairāk nekā kopējā precizitātē.

### Pārmācīšanās

**Bāzes modelis** (3. att.) — No 6. epohas divreiz pēc kārtas pieauga validācijas zudums, bet treniņa zudums kritās, kas var liecināt par pārmācīšanos. Augstākā validācijas precizitāte bija 7. epohā.

**Gala modelis** (7. att.) — No 16. epohas divreiz pēc kārtas pieauga validācijas zudums, bet treniņa zudums kritās, kas var liecināt par pārmācīšanos. Augstākā validācijas precizitāte bija 19. epohā.

Īslaicīgs validācijas zuduma kāpums vēl nepierāda ilgstošu pārmācīšanos.
Risku mazināju ar Dropout, datu augmentāciju un labākās validācijas
epohas saglabāšanu. Treniņa laikā darbojas nejaušās transformācijas un Dropout, tāpēc
validācijas precizitāte dažās epohās var būt augstāka par treniņa precizitāti.

## Kļūdu analīze

Biežāk jauktie pāri abos virzienos ir «Slidens ceļš» un «Sniegs / apledojums» (20), «80 km/h» un «120 km/h» (14), «60 km/h» un «80 km/h» (10). Abām brīdinājuma zīmēm ir sarkans trīsstūris, un mazā attēlā saplūst slīdes pēdas vai sniegpārslas zari, savukārt ātruma zīmēm atšķiras tikai cipari.

- #2494 · 50 km/h → 30 km/h (virs 99,999 %). Tumšajā attēlā cipara 5 augšējā kreisā mala saplūst ar fonu. Atlikušais izliekums līdzinās ciparam 3.
- #6177 · 60 km/h → 80 km/h (virs 99,999 %). Zīmes vidus ir izplūdis un zilgans. Nav skaidrs, vai cipara 6 augšējais loks ir vaļā, tāpēc tas var izskatīties pēc 8.
- #7330 · 100 km/h → 120 km/h (99.998%). Spožais fons kontrastē ar gandrīz melnu zīmes centru. Vidējā cipara 0 kontūra ir vāji redzama, tāpēc to ir grūti atšķirt no 2.

Katrs filtrs ar 3×3 kodolu meklē lokālu rakstu, gaišākie punkti rāda tā spēcīgāko reakciju. 1. filtrā gaiši izceļas STOP burti uz tumša laukuma, 4. filtrā spilgtāk reaģē sarkanais laukums, bet 3. filtrā redzamas pretējas intensitātes slīpās malas.
