# IMDB sentimenta klasifikators — Martins Fridenbergs

```
pip install -r requirements.txt
python sentiment.py
```

Programma (~2 min): uztrenē 6 modeļus, saglabā 3 grafikus mapē `report/`, 3 lielākās kļūdas failā
`report/errors.txt`, beigās var ierakstīt savu atsauksmi un redzēt prognozi ar pārliecību (tukša rinda — beigt).

Datu kopu lejupielādē `../load_data.py` mapē `imdb/data/` (Git to ignorē).

## Kā teksts kļūst par skaitļiem

1. `clean()` izmet HTML tagus (`<br />`), liekās atstarpes un pārvērš mazajos burtos.
2. `TfidfVectorizer` katru atsauksmi pārvērš skaitļu vektorā: katram vārdam (vai vārdu pārim) skaitlis,
   kas ir lielāks, ja vārds šajā atsauksmē bieži sastopams, bet citās reti.
3. `LogisticRegression` katram vārdam iemācās svaru (+ pozitīvs, − negatīvs). Svaru summa dod varbūtību,
   ka atsauksme ir pozitīva (`predict_proba`).

## Eksperimenti (testa kopa, 25 000 atsauksmes)

| Eksperiments | Accuracy | F1 |
|---|---:|---:|
| 1. Baseline (vārdi, LogReg) | 0,8830 | 0,8829 |
| 2. + bigrammas, min_df=2 | 0,8912 | 0,8917 |
| 3. tikai 5000 vārdu | 0,8882 | 0,8889 |
| 4. stop-vārdi 'english' | 0,8799 | 0,8802 |
| 5. Naive Bayes | 0,8678 | 0,8621 |
| **6. LogReg C=4** | **0,9010** | **0,9012** |

**Secinājumi:**
- **Bigrammas** palīdz: modelis redz frāzes („not good”, „the worst”), ne tikai atsevišķus vārdus.
  `min_df=2` izmet vārdus, kas ir tikai vienā atsauksmē (drukas kļūdas) — tas ir troksnis.
- **Mazāka vārdnīca (5000)** ir sliktāka: pazūd retāki, bet nozīmīgi vārdi.
- **Stop-vārdi pasliktina**: `english` saraksts izmet arī „not”, „no”, tāpēc „not good” kļūst par „good”.
- **Naive Bayes** ir vājākais, jo pieņem, ka vārdi ir neatkarīgi viens no otra.
- **C=4** (mazāka regularizācija) ļauj svariem būt lielākiem — ar daudz pazīmēm tas palīdz.

## 3 pārliecinātākās kļūdas (`report/errors.txt`)

Visās trijās marķējums ir „negatīva”, bet modelis ~99 % pārliecināts, ka pozitīva.

1. **„Killshot”** — lielākā daļa teksta slavē Mickey Rourke un Elmore Leonard *citas* filmas („memorable”,
   „powerful”, „notable”). Modelis skaita vārdus, bet nesaprot, ka slavēšana attiecas uz citām filmām.
2. **John Waters filma** — „pure genius... hilarious... I give it 9.5/10”. Te kļūdījies nevis modelis, bet
   **datu kopas marķējums**: tekstā skaidri ir 9,5/10.
3. **Kung fu filma ar Chuck Norris** — „one of the best Kung fu movies”, „masterpiece”. Arī šeit teksts ir
   pozitīvs; iespējams, ironija (filma ir slikta, un autors smejas) vai kļūda marķējumā.

## Grafiki

1. `report/1_top_words.png` — 15 + 15 svarīgākie vārdi (zaļi pozitīvi, sarkani negatīvi).
2. `report/2_confusion_matrix.png` — kļūdu matrica.
3. `report/3_experiments.png` — eksperimentu salīdzinājums.
