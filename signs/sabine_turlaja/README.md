# 5. praktiskais darbs — GTSRB ceļa zīmju atpazīšana
**Sabīne Turlaja**

## Palaišana
Ievieto mapi `sabine_turlaja` zem projekta `signs/` līdzās pasniedzēja `load_data.py`.
Kopīgo datu ielādes failu un sadalījumu pa sērijām nemaina. Modelis ir CNN no nulles, seed=42. Dati un svari netiek pievienoti Git.

No repozitorija saknes Windows PowerShell, izmantojot esošo .venv:
```powershell
uv pip install --python .venv\Scripts\python.exe -r signs\sabine_turlaja\requirements.txt
.\.venv\Scripts\python.exe .\signs\sabine_turlaja\live.py
.\.venv\Scripts\python.exe .\signs\sabine_turlaja\train.py
.\.venv\Scripts\python.exe .\signs\sabine_turlaja\evaluate.py
```

Pirmā palaišana var lejupielādēt ~365 MB attēlu. Pilnā apmācība var aizņemt ievērojami vairāk laika nekā grafiskās vides demonstrācija, īpaši bez GPU. Neizslēdz termināli apmācības laikā. `live.py` izmanto tikai katru astoto treniņa attēlu un trīs epohas; tās rezultāti neiekļūst eksperimentu tabulā. `train.py` glabā svarus un vēsturi mapē `data/`; `evaluate.py` izveido visus grafikus un atskaiti un papildina README ar reālajiem rādītājiem.

## Metode
- 32 × 32 RGB attēli, vērtību normalizācija uz [0,1].
- Bāze: trīs konvolūciju slāņi, ReLU, MaxPool un klasifikācijas slānis.
- Uzlabojumi: BatchNorm un Dropout, ģeometriska un spilgtuma augmentācija bez spoguļošanas, ROI izgriešana un dziļāks CNN.
- Modeļa un epohas izvēle uz validācijas kopas. Testa kopa tikai pēc modeļa izvēles.
- Mērķis: vismaz 95% testa accuracy. Macro F1 piešķir katrai klasei vienādu nozīmi.

## Aizstāvēšana
Konvolūciju slānis pārvieto apmācāmu filtru pāri attēlam, veidojot pazīmju kartes, kas var reaģēt uz malām, krāsām un rakstiem. Pārmācīšanos nosaka, salīdzinot treniņa un validācijas loss. Dalījums pa sērijām nepieļauj, ka vienas zīmes gandrīz identiski kadri vienlaikus atrodas treniņā un validācijā. Biežākie sajaukumi un to iespējamie iemesli tiek uzskaitīti faktiskajā atskaitē.

<!-- RESULTS -->
## Rezultāti
Vēl nav aprēķināti: šajā vidē nebija GTSRB attēlu un PyTorch. Palaid pilno train.py un evaluate.py. Neiesniedz darbu, kamēr atskaite nav uzģenerēta.
[Grafiskā atskaite — pēc evaluate.py palaišanas](report/report.html)
