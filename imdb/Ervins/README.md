# IMDB atsauksmju bots

Windows vidē atver `Palaist.bat`. Ieraksti vai ielīmē angļu valodas atsauksmi un nospied **Analizēt** vai **Ctrl + Enter**.
Ar pogu **Piemērs** var izmēģināt gatavu tekstu. **Notīrīt** izdzēš ievadi un rezultātu.
Zem pārliecības joslas redzamas līdz trim pazīmēm katrā virzienā. Tās sakārtotas pēc ieguldījuma konkrētajā prognozē.

Ja nav saglabāta modeļa, programma to apmāca. Pirmajai palaišanai vajadzīgs Python un internets.
Vēlāk bots izmanto vietējo `modelis.joblib`. Ielādē tikai paša apmācītu modeli.

## Palaišana no PowerShell mapē imdb/Ervins

Ja vide vēl nav izveidota, izpildi pirmās divas komandas.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe bots.py
.\.venv\Scripts\python.exe bots.py --gui
.\.venv\Scripts\python.exe bots.py --text "I loved this film!"
.\.venv\Scripts\python.exe bots.py --train
```

Bez argumentiem darbojas konsoles režīms. Tukša rinda beidz sarunu.
Ar `--train` var atkārtot testa salīdzinājumu un atjaunot grafikus.
Ar `.\.venv\Scripts\python.exe test_logs.py` var pārbaudīt loga pogas.

## Kā modelis pieņem lēmumu

1. Kopīgais `load_data.py` atdala 25 000 treniņa un 25 000 testa atsauksmju. Četri nejauši treniņa piemēri pirms un pēc tīrīšanas ir failā `paraugi.txt`.
2. Bots atkodē HTML simbolus, izņem tagus, apvieno atstarpes un pārvērš tekstu mazajos burtos.
3. TF-IDF katrai atsauksmei piešķir skaitļu vektoru. Katrs elements atbilst vārdam vai divu līdz trīs vārdu frāzei. Atkārtojumu ietekme aug logaritmiski. Gala modeļa vārdnīcā iekļauj pazīmes, kas sastopamas vismaz divās treniņa atsauksmēs.
   Katrai pazīmei saskaita pozitīvās un negatīvās treniņa atsauksmes, kurās tā parādās. TF-IDF vērtību reizina ar `ln((1 + pozitīvo skaits) / (1 + negatīvo skaits))`. Vienādi bieži abās klasēs sastopamu pazīmju svars ir nulle. Pēc apmācības šo reizinātāju iekļauj regresijas koeficientā.
4. Loģistiskā regresija reizina pazīmju vērtības ar apgūtajiem koeficientiem, saskaita rezultātus un pieskaita brīvo locekli. Sigmoīda funkcija pārvērš summu pozitīvās klases varbūtībā. Bots parāda ticamākās klases varbūtību. Arī ļoti pārliecinoša prognoze var būt kļūdaina.

## Ko parāda četri treniņa piemēri

| Indekss | Klase | Novērojums |
|---|---|---|
| 20952 | 1 | Autors atkārto “good”, slavējot suņus, aktierus un jokus. |
| 3648 | 0 | “Good thing” pauž atvieglojumu par to, ka autore filmu neredzēja grūtniecības laikā. Atsevišķs “good” var maldināt. |
| 819 | 0 | Frāze “worst movie” tieši izsaka vērtējumu. |
| 24299 | 1 | Autors piemin citu cilvēku kritiku par “Scarface”. Pēc HTML tagu izņemšanas teikumi joprojām ir atdalīti ar atstarpi. |

## Modeļa izvēle

Palaid `.\.venv\Scripts\python.exe eksperimenti.py`, lai salīdzinātu 15 variantus. No treniņa kopas 20 000 ierakstu izmantoti apmācībai un 5000 validācijai, saglabājot klašu proporcijas (`random_state=42`). Tabulā ir validācijas precizitāte procentos. α regulē loģistiskās regresijas koeficientu ierobežojumu. NB apzīmē iepriekš aprakstīto logaritmisko svaru, binārajā variantā ņem vērā tikai pazīmes klātbūtni.

| Garākā frāze / min_df | TF-IDF α=0,25 | TF-IDF α=0,05 | NB × TF-IDF α=0,05 | Binārs NB α=10 | Binārs NB α=1 |
|---|---:|---:|---:|---:|---:|
| 2 / 3 | 90,82 | 90,90 | 91,34 | 90,62 | 90,76 |
| 2 / 2 | 90,64 | 90,82 | 91,26 | 90,56 | 90,80 |
| 3 / 2 | 90,50 | 90,88 | **91,52** | 90,98 | 90,94 |

Izvēlēts variants ar augstāko validācijas precizitāti. Tā F1 bija 91,61 %. Pēc izvēles modeli apmācīja ar visām 25 000 treniņa atsauksmēm.

## Rezultāti atsevišķajā testa kopā

| Modelis | Pazīmju skaits | Accuracy | F1 pozitīvajai klasei |
|---|---:|---:|---:|
| Multinomiālais Naive Bayes | 20 000 | 83,092 % | 82,337 % |
| Loģistiskā regresija | 20 000 | 88,812 % | 88,777 % |
| Pievienoti vārdu pāri | 20 000 | 90,200 % | 90,238 % |
| Atcelts vārdnīcas izmēra limits | 265 903 | 90,568 % | 90,584 % |
| NB × TF-IDF ar trīs vārdu frāzēm | 890 354 | **91,228 %** | **91,250 %** |

Lielāko pieaugumu deva pāreja uz loģistisko regresiju (+5,720 procentpunkti).
Tā kopīgi pielāgo pazīmju svarus, savukārt Naive Bayes pieņem, ka vienas klases ietvaros pazīmes ir neatkarīgas.
Vārdu pāri ļauj atšķirt “not good” no “good” un deva vēl 1,388 procentpunktus.
Plašāka vārdnīca saglabāja arī retākas frāzes. Tā deva vēl 0,368 procentpunktus, toties pazīmju skaits pieauga vairāk nekā 13 reizes.

Gala modelis pareizi klasificēja 22 807 no 25 000 atsauksmēm. Tas ir par 165 vairāk nekā iepriekš (+0,660 procentpunkti). Modelis kļūdaini atzina 1128 negatīvas atsauksmes par pozitīvām un 1065 pozitīvas par negatīvām.

## Trīs pārliecinošākās kļūdas

Indeksi sākas no nulles. Procenti rāda modeļa pārliecību par kļūdaino prognozi.

* **#18147 (99,94 %, prognoze 0, klase 1).** Autors sāk ar citu skatītāju kritiku un pēc tam skaidro, ka filmas trūkumi padara to smieklīgu. Frāzes “is awful” un “no plot” aizēno noslēguma ieteikumu.
* **#12061 (99,82 %, prognoze 1, klase 0).** Autors slavē aktierus, iesaka filmu un piešķir 9,5/10. Teksts šķiet pretrunā datu kopas klasei. Iespējama marķējuma kļūda.
* **#23038 (99,73 %, prognoze 0, klase 1).** Autors kritizē aktierspēli un filmas uzbūvi, bet beigās piešķir 7/10. Frāzes “bad acting” un “terrible acting” virza prognozi uz negatīvo klasi. Vektorizētājs pēc noklusējuma izlaiž viencipara skaitli 7.

## Grafiki

![Eksperimentu salīdzinājums](eksperimenti.png)

![Kļūdu matrica](matrica.png)

![Svarīgākie vārdi un frāzes](svari.png)

Dati, modelis un pilnie atsauksmju teksti paliek lokāli. Failā `kludas.txt` ir trīs pārliecinošākās kļūdas. Skaitļi pie pazīmēm ir konkrētās atsauksmes TF-IDF vērtības un koeficienta reizinājumi.

