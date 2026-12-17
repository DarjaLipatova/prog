# IMDB atsauksmju sentimenta klasifikators: vai atsauksme ir pozitīva (1) vai negatīva (0)?
#
# Palaišana: python sentiment.py
#   1) uztrenē 6 modeļus un salīdzina, cik bieži tie uzmin pareizi;
#   2) saglabā 3 grafikus mapē report/ un 3 lielākās kļūdas failā report/errors.txt;
#   3) beigās vari ierakstīt savu atsauksmi angliski un redzēt prognozi.
#
# Galvenā ideja:
#   Dators nesaprot tekstu, tikai skaitļus. TfidfVectorizer katru atsauksmi
#   pārvērš skaitļu sarakstā: katram vārdam viens skaitlis (cik tas svarīgs šajā tekstā).
#   LogisticRegression iemācās katram vārdam "svaru": + nozīmē pozitīvs, - negatīvs.

import os
import random
import re
import sys

import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB

# Mapes: šī faila mape un report/ mape grafikiem.
HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, "report")
os.makedirs(REPORT, exist_ok=True)

# load_data.py ir mapē imdb/ (vienu līmeni augstāk), tāpēc pievienojam to meklēšanas ceļam.
sys.path.insert(0, os.path.join(HERE, ".."))
from load_data import get_imdb_data


# ---------------------------------------------------------------
# 1. Teksta attīrīšana
# ---------------------------------------------------------------
def clean(text):
    text = re.sub(r"<.*?>", " ", text)   # izmet HTML tagus, piemēram <br />
    text = re.sub(r"\s+", " ", text)     # vairākas atstarpes pēc kārtas -> viena
    text = text.strip()                  # atstarpes sākumā un beigās prom
    return text.lower()                  # visi burti mazi: "Good" un "good" ir viens vārds


# ---------------------------------------------------------------
# 2. Datu ielāde (25 000 treniņa un 25 000 testa atsauksmes)
# ---------------------------------------------------------------
print("Ielādēju datus...")
train_raw, train_y, test_raw, test_y = get_imdb_data()

train_x = []
for text in train_raw:
    train_x.append(clean(text))
test_x = []
for text in test_raw:
    test_x.append(clean(text))

# Apskatām 3 nejaušas treniņa atsauksmes: kā izskatās pirms un pēc attīrīšanas.
random.seed(42)
for i in random.sample(range(len(train_raw)), 3):
    print("\nAtzīme:", train_y[i], "(1 = pozitīva, 0 = negatīva)")
    print("  Pirms:", train_raw[i][:200])
    print("  Pēc:  ", train_x[i][:200])
print()


# ---------------------------------------------------------------
# 3. Eksperimenti
# Katrs eksperiments ir trīs lietas: (nosaukums, vektorizators, modelis).
#   ngram_range=(1, 2) - skatās ne tikai vārdus, bet arī vārdu pārus ("not good").
#   min_df=2           - izmet vārdus, kas ir tikai vienā atsauksmē (drukas kļūdas).
#   max_features=5000  - patur tikai 5000 biežākos vārdus.
#   stop_words         - izmet biežus vārdus ("the", "and", bet diemžēl arī "not").
#   C=4                - modelis drīkst vairāk "ticēt" katram vārdam.
# ---------------------------------------------------------------
experiments = [
    ("1. Baseline", TfidfVectorizer(), LogisticRegression(max_iter=1000)),
    ("2. + bigrammas", TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(max_iter=1000)),
    ("3. tikai 5000 vārdu", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000),
     LogisticRegression(max_iter=1000)),
    ("4. stop-vārdi", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english"),
     LogisticRegression(max_iter=1000)),
    ("5. Naive Bayes", TfidfVectorizer(ngram_range=(1, 2), min_df=2), MultinomialNB()),
    ("6. LogReg C=4", TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(C=4, max_iter=1000)),
]

names = []
accuracies = []
f1_scores = []
for experiment in experiments:
    name = experiment[0]
    vectorizer = experiment[1]
    model = experiment[2]

    train_vectors = vectorizer.fit_transform(train_x)   # iemācās vārdnīcu un pārvērš tekstus skaitļos
    test_vectors = vectorizer.transform(test_x)         # testa tekstus pārvērš ar TO PAŠU vārdnīcu
    model.fit(train_vectors, train_y)                   # modelis mācās
    predictions = model.predict(test_vectors)           # modelis min testa atsauksmes

    accuracy = accuracy_score(test_y, predictions)      # cik daļa uzminēta pareizi
    f1 = f1_score(test_y, predictions)                  # līdzīgs rādītājs, ņem vērā abus kļūdu veidus
    print(name.ljust(22), "accuracy =", round(accuracy, 4), " F1 =", round(f1, 4))

    names.append(name)
    accuracies.append(accuracy)
    f1_scores.append(f1)

# Pēdējais eksperiments (6. LogReg C=4) ir labākais - tālāk izmantojam to.
# Mainīgie vectorizer, model, predictions pēc cikla satur tieši pēdējo eksperimentu.
best_vectorizer = vectorizer
best_model = model
best_predictions = predictions


# ---------------------------------------------------------------
# 4. Grafiks: eksperimentu salīdzinājums (stabiņi)
# ---------------------------------------------------------------
plt.figure(figsize=(9, 5))
positions = range(len(names))
left_bars = []
right_bars = []
for i in positions:
    left_bars.append(i - 0.2)     # accuracy stabiņš pa kreisi
    right_bars.append(i + 0.2)    # F1 stabiņš pa labi
plt.bar(left_bars, accuracies, width=0.4, label="Accuracy")
plt.bar(right_bars, f1_scores, width=0.4, label="F1")
plt.xticks(positions, names, rotation=30, ha="right")
plt.ylim(0.80, 0.93)              # sākam no 0.80, lai atšķirības būtu redzamas
plt.title("Eksperimentu salīdzinājums")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(REPORT, "3_experiments.png"))
plt.close()


# ---------------------------------------------------------------
# 5. Grafiks: 15 pozitīvākie un 15 negatīvākie vārdi
# ---------------------------------------------------------------
words = best_vectorizer.get_feature_names_out()   # visi vārdi vārdnīcā
weights = best_model.coef_[0]                     # katra vārda svars
order = weights.argsort()                         # vārdu numuri no mazākā svara līdz lielākajam

top_words = []
top_weights = []
colors = []
for i in order[:15]:              # 15 ar vismazāko svaru = negatīvākie
    top_words.append(words[i])
    top_weights.append(weights[i])
    colors.append("red")
for i in order[-15:]:             # 15 ar vislielāko svaru = pozitīvākie
    top_words.append(words[i])
    top_weights.append(weights[i])
    colors.append("green")

plt.figure(figsize=(8, 9))
plt.barh(top_words, top_weights, color=colors)
plt.title("Svarīgākie vārdi: zaļi = pozitīva, sarkani = negatīva")
plt.tight_layout()
plt.savefig(os.path.join(REPORT, "1_top_words.png"))
plt.close()


# ---------------------------------------------------------------
# 6. Grafiks: kļūdu matrica (cik pareizi un cik sajaukts)
# ---------------------------------------------------------------
ConfusionMatrixDisplay.from_predictions(test_y, best_predictions, display_labels=["Negatīva", "Pozitīva"])
plt.title("Kļūdu matrica")
plt.savefig(os.path.join(REPORT, "2_confusion_matrix.png"))
plt.close()


# ---------------------------------------------------------------
# 7. Trīs kļūdas, kurās modelis bija visdrošākais
# predict_proba dod varbūtību katrai klasei; [:, 1] = varbūtība, ka pozitīva.
# ---------------------------------------------------------------
probabilities = best_model.predict_proba(best_vectorizer.transform(test_x))[:, 1]

errors = []
for i in range(len(test_y)):
    if probabilities[i] >= 0.5:
        guess = 1
    else:
        guess = 0
    if guess != test_y[i]:                        # modelis kļūdījās
        confidence = max(probabilities[i], 1 - probabilities[i])
        errors.append((confidence, i))
errors.sort(reverse=True)                         # drošākās kļūdas pašā sākumā

file = open(os.path.join(REPORT, "errors.txt"), "w", encoding="utf-8")
for error in errors[:3]:
    confidence = error[0]
    i = error[1]
    file.write("Patiesībā: " + str(test_y[i]) + ", pārliecība par kļūdu: "
               + str(round(confidence * 100, 1)) + "%\n")
    file.write(test_raw[i] + "\n\n")
file.close()
print("Grafiki un kļūdas saglabātas mapē report/")


# ---------------------------------------------------------------
# 8. Interaktīvā pārbaude: ieraksti savu atsauksmi
# ---------------------------------------------------------------
print()
print("Ieraksti atsauksmi angliski (tukša rinda - beigt).")
while True:
    try:
        text = input("> ")
    except EOFError:              # ievade beigusies (piemēram, palaists bez tastatūras)
        break
    if text.strip() == "":
        break
    vector = best_vectorizer.transform([clean(text)])
    p = best_model.predict_proba(vector)[0, 1]    # varbūtība, ka pozitīva
    if p >= 0.5:
        print("  POZITĪVA (" + str(round(p * 100, 1)) + "%)")
    else:
        print("  NEGATĪVA (" + str(round((1 - p) * 100, 1)) + "%)")
