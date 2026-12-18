# IMDB sentimenta analīze — Sabīne Turlaja
Treniņa atsauksmes: 25000; testa atsauksmes: 25000.
Izvēlētais C: 30.

| Modelis | Accuracy | F1 | Pazīmes |
|---|---:|---:|---:|
| Bāze: Count + NB | 81.28% | 79.97% | 74827 |
| TF-IDF + LogReg | 88.39% | 88.38% | 74827 |
| Bez stop-vārdiem | 87.91% | 87.93% | 74516 |
| Bigrammas 5000 | 88.88% | 88.95% | 5000 |
| Bigrammas 20000 | 89.50% | 89.53% | 20000 |
| Bigrammas 50000 | 89.50% | 89.54% | 50000 |
| Bigrammas bez ierobežojuma | 88.67% | 88.76% | 1513327 |
| Bigrammas, min_df=2, max_df=.9 | 89.18% | 89.23% | 434709 |
| Bigrammas, sublinear_tf | 89.62% | 89.68% | 434709 |
| Bigrammas + NB | 87.19% | 86.66% | 434709 |
| Bigrammas + SVC | 90.64% | 90.62% | 434709 |
| Vārdnīca 5000 | 87.22% | 87.28% | 5000 |
| Vārdnīca 20000 | 89.11% | 89.10% | 20000 |
| Vārdnīca 50000 | 89.90% | 89.88% | 50000 |
| Vārdnīca 200000 | 90.58% | 90.56% | 200000 |
| min_df=1 | 90.68% | 90.71% | 1513321 |
| min_df=5 | 90.50% | 90.48% | 154788 |
| min_df=10 | 90.22% | 90.19% | 79711 |
| Gala modelis, C=30 | 90.66% | 90.66% | 434709 |

90% mērķis: sasniegts.
Mērķis pārbaudīts uz testa kopas. C izvēlēts validācijas kopā.
Kļūdu piemēri un grafiki atrodas šajā pašā mapē.