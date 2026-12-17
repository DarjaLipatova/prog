# IMDB sentimenta klasifikators - Pauls

## Bibliotēkas

```bash
pip install datasets scikit-learn matplotlib seaborn pandas pyarrow
```

## Palaišana

No repozitorija saknes:

```bash
C:/Users/pauls/AppData/Local/Programs/Python/Python312/python.exe imdb/Pauls/main.py
```

Automātiskais paraugs bez interaktīvās ievades:

```bash
C:/Users/pauls/AppData/Local/Programs/Python/Python312/python.exe imdb/Pauls/main.py --no-interactive
```

Programma lejupielādē IMDB datu kopu tikai pirmajā palaišanas reizē un saglabā to
`imdb/data/imdb.parquet`. Pēc tam tā attīra tekstu, salīdzina dažādus TF-IDF un
klasifikatora variantus, saglabā grafikus mapē `output/` un atrod trīs
pārliecinātākās kļūdainās prognozes.
