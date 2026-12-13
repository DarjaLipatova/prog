# IMDB filmu atsauksmju sentimenta klasifikatora atskaite

**Izvēlētais modelis:** Bigrammas, sublinear TF
**Testa accuracy:** 0.9036
**Testa F1:** 0.9037

Modeļi tika salīdzināti validācijas kopā. Testa kopa izmantota bāzes un izvēlētā modeļa gala mērījumiem, nevis modeļa izvēlei.

## Eksperimenti

| Eksperiments | Validācijas accuracy | Validācijas F1 |
|---|---:|---:|
| Bāzes modelis: TF-IDF unigrammas | 0.8966 | 0.8973 |
| TF-IDF bigrammas | 0.9020 | 0.9026 |
| Bigrammas, 50000 pazīmes | 0.9048 | 0.9053 |
| Bigrammas, min_df=3 | 0.9046 | 0.9052 |
| Bigrammas, sublinear TF | 0.9068 | 0.9074 |
| Multinomial Naive Bayes | 0.8760 | 0.8752 |

## Bāzes modeļa testa rezultāti

- Accuracy: 0.8847
- F1: 0.8840

## Klasifikācijas pārskats

```text
              precision    recall  f1-score   support

    Negatīva       0.90      0.90      0.90     12500
    Pozitīva       0.90      0.90      0.90     12500

    accuracy                           0.90     25000
   macro avg       0.90      0.90      0.90     25000
weighted avg       0.90      0.90      0.90     25000

```

## Trīs pārliecinātākās kļūdainās prognozes

## Papildu vizualizācija: pārliecības histogramma

Histogramma salīdzina pozitīvās klases varbūtības pareizajām un kļūdainajām prognozēm.

![Pārliecības histogramma](parliecibas_histogramma.png)

![Eksperimentu salīdzinājums](eksperimenti.png)

![Kļūdu matrica](kludu_matrica.png)

![Vārdu svari](vardu_svari.png)

### Kļūda 1
- Patiesā klase: negatīva
- Prognozētā klase: pozitīva
- Pārliecība: 99.53%
- Atsauksme: mickey rourke hunts diane lane in elmore leonard's killshot it is not like mickey rourke ever really disappeared. he has had a steady string of appearances before he burst back on the scene. he was memorable in: domino, sin city, man on fire, once upon a time in mexico, and get carter. but in his powerful dramatic performance in the wrestler (2008), we see a full blown presentation of the character only hinted at in get carter. whenever we get to know him, rourke remains a cool, but sleazy, muscle bound slim ball. this is an elmore leonard story, and production. leonard wrote such notable movies as taunt western thriller 3:10 to yuma, be cool, jackie brown, get shorty, 52 pick-up, and joe kidd. this means that we get tough guys, some good, some not so good. it also means we get tight, realistic plots with characters doing what is best for them in each situation, weaving complications into violent conclusions. killshot is no different. tough, slim ball killer rourke stalks unhappily mar
- Iespējamais iemesls: Prognozi uz pozitīvu pusi varēja virzīt uzslavas (`best`, `enjoyable`, `good`, `love`, `memorable`). Atsauksmē ir arī negatīvi signāli (`not like`, `not so good`, `sleazy`, `unhappily`), bet TF-IDF modelis nesaprot, vai uzslava attiecas uz šo filmu, citu filmu vai atsevišķu aktiera sniegumu, un neizvērtē atsauksmes kopējo toni.

### Kļūda 2
- Patiesā klase: pozitīva
- Prognozētā klase: negatīva
- Pārliecība: 99.16%
- Atsauksme: this was laurel and hardy's last silent film for roach studios. however, since the public had a real thirst for "talkies", this same short was re-made by the team just a few years later with only a few small plot changes. laughing gravy was essentially the same plot except that stan and ollie were trying to hide a cute puppy from their grouchy landlord--not a goat like in angora love. this whole goat angle is the worst part of the film. while you could understand the boys wanting to keep a cute little dog (after all, it is snowy outside), why exactly they bring a goat home is just contrived and pointless. according to the plot, the goat followed them home and so they got tired of shooing it away and kept it. huh?! this just doesn't make any sense--if it had been a giraffe or a cow, would they have done the same thing?! apart from being an unconvincing plot, the movie itself is pure laurel and hardy, with a familiar plot and familiar roles for the comedians. this film features quite a f
- Iespējamais iemesls: Prognozi uz negatīvu pusi varēja virzīt kritiskie vārdi (`contrived`, `pointless`, `unconvincing`, `worst`). Tekstā ir arī pozitīvi signāli (`cute`, `love`, `pure`); tie var raksturot atsevišķu sižeta elementu, kamēr kopējais atsauksmes vērtējums ir pozitīvs. Vārdu biežumu modelis vāji uztver noliegumu, kontrastu un kontekstu.

### Kļūda 3
- Patiesā klase: negatīva
- Prognozētā klase: pozitīva
- Pārliecība: 98.94%
- Atsauksme: this is definitely one of the best kung fu movies in the history of cinema. the screenplay is really well done (which is not often the case for this type of movies) and you can see that chuck (in one of his first role)is a great actor. the final fight with the sherif deputy in the bullring is a masterpiece!
- Iespējamais iemesls: Atsauksmē ir izteikti pozitīvi vārdi (`best`, `great`, `masterpiece`, `well done`) un šajā tekstā nav skaidru negatīvu signālu. Teksta vērtējums tāpēc šķiet pretrunā datu kopas negatīvajai birkai; iespējama birkas kļūda vai trūkstošs konteksts. Modelis mācās no piešķirtajām birkām, nevis var pārbaudīt vai tās atbilst atsauksmei.
