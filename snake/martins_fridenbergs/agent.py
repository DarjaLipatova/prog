# Čūskas aģents turnīram.
# Izvēlas darbību pēc iemācītās Q tabulas (fails q_table.json).
# Importējot nekas netiek trenēts - treniņš ir failā train.py.
#
# Darbības: 0 = taisni, 1 = pa labi, 2 = pa kreisi.

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent         # šī faila mape

# snake_env.py ir mapē snake/ (vienu līmeni augstāk), pievienojam to meklēšanas ceļam.
sys.path.insert(0, os.path.join(HERE, ".."))
from snake_env import basic_features, is_deadly, next_cell

AGENT_NAME = "Martins Fridenbergs"
Q_FILE = os.path.join(HERE, "q_table.json")


# ---------------------------------------------------------------
# 1. Stāvoklis: ko čūska "redz"
# basic_features dod 11 skaitļus (0 vai 1):
#   3 - vai blakus šūnā (taisni, pa labi, pa kreisi) ir briesmas;
#   4 - uz kuru pusi čūska pašlaik iet;
#   4 - kurā pusē ir ābols.
# Es pieliku vēl 3: vai briesmas ir 2 šūnas tālāk (taisni, pa labi, pa kreisi).
# Visus skaitļus saliekam tekstā, piemēram "0,1,0,0,1,...".
# Teksts ir Q tabulas (vārdnīcas) atslēga.
# ---------------------------------------------------------------
def state_of(view, extra=True):
    numbers = list(basic_features(view))

    if extra:
        head_r = view.snake[0][0]
        head_c = view.snake[0][1]
        for action in [0, 1, 2]:
            one = next_cell(view, action)          # 1 šūna uz priekšu šajā virzienā
            # vēl viens solis tajā pašā virzienā = 2 šūnas uz priekšu
            two_r = 2 * one[0] - head_r
            two_c = 2 * one[1] - head_c
            if is_deadly(view, (two_r, two_c)):
                numbers.append(1)
            else:
                numbers.append(0)

    text = ""
    for n in numbers:
        text = text + str(n) + ","
    return text


# ---------------------------------------------------------------
# 2. Labākā darbība pēc Q tabulas
# q_table = {stāvoklis: [Q taisni, Q pa labi, Q pa kreisi]}
# Q vērtība = cik labu nākotni čūska sagaida pēc šīs darbības.
# ---------------------------------------------------------------
def best_action(q_table, state):
    if state not in q_table:
        return 0                     # nekad neredzēts stāvoklis - ejam taisni
    values = q_table[state]
    best = 0
    for action in [1, 2]:
        if values[action] > values[best]:
            best = action
    return best


# ---------------------------------------------------------------
# 3. Turnīra funkcija: saņem view, atgriež darbību
# ---------------------------------------------------------------
q_table = None                       # tabulu nolasīsim pirmajā gājienā


def act(view):
    global q_table
    if q_table is None:
        file = open(Q_FILE, encoding="utf-8")
        q_table = json.load(file)
        file.close()
    return best_action(q_table, state_of(view))
