# IMDB filmu atsauksmju sentimenta klasifikators

Programma nosaka angļu valodā rakstītas IMDB atsauksmes sentimentu: `1` ir pozitīva, `0` ir negatīva.

## Palaišana

Atver termināli šajā mapē un izpildi:

```bash
python -m pip install -r requirements.txt
python main.py
```

Pirmajā palaišanas reizē `load_data.py` lejupielādē IMDB datu kopu un saglabā to `imdb/data/imdb.parquet`. Nākamajās reizēs dati tiek lasīti no šī lokālā faila. Programma izveido `atskaite/` mapi ar Markdown atskaiti, trim prasītajiem grafikiem un pārliecības histogrammu papildu analīzei. Pēc atskaites izveides programma piedāvā interaktīvi ievadīt atsauksmes.

## Darba gaita

- Apskata nejaušus treniņa piemērus un attīra atsauksmes no HTML tagiem.
- Salīdzina TF-IDF bāzes modeli ar bigrammām, dažādiem vārdnīcas izmēriem, `min_df`, `sublinear_tf` un Naive Bayes klasifikatoru.
- Modeļa variantu izvēlas pēc treniņa datu validācijas daļas. Testa kopā atsevišķi uzrāda bāzes modeli un izvēlēto modeli; testa rezultātus neizmanto modeļa izvēlei.
- Izveido prasītos grafikus, papildu pārliecības histogrammu un skaidro trīs pārliecinošākās kļūdainās prognozes, norādot katrā atsauksmē atrastos pozitīvos un negatīvos vārdus.
- Piedāvā interaktīvu prognozēšanu ar pārliecības procentu.

Ģenerēto atskaiti atver failā `atskaite/atskaite.md`.
