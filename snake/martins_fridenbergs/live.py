# Animēta mācīšanās: logā redzams, kā čūska mācās ar Q-learning.
#
# Palaišana: python live.py
# Slīdnis "Ātrums" = cik soļus izpilda starp diviem kadriem (1 = lēni, 400 = ātri).
# Kreisajā pusē laukums, labajā mācīšanās līkne:
#   pelēka = āboli katrā spēlē, zila = vidēji pēdējās 50 spēlēs.

import random
import tkinter as tk

from agent import HERE, best_action, state_of   # agent.py arī pieliek snake/ mapi ceļam
import snake_env
from snake_env import SnakeEnv

GAMES = 5000      # cik spēles trenēt
CELL = 22         # šūnas izmērs pikseļos
W = 420           # līknes laukuma platums
H = 260           # līknes laukuma augstums


# ---------------------------------------------------------------
# 1. Vide (tāpat kā train.py)
# ---------------------------------------------------------------
def make_env(map_name):
    if map_name == "karte":                  # mana karte ir šajā mapē
        old_dir = snake_env.MAPS_DIR
        snake_env.MAPS_DIR = HERE
        env = SnakeEnv(map_name, 1000)
        snake_env.MAPS_DIR = old_dir
        return env
    return SnakeEnv(map_name, 1000)


# ---------------------------------------------------------------
# 2. Sākt treniņu no jauna (arī tad, kad izvēlas citu karti)
# ---------------------------------------------------------------
def restart(*args):
    global env, q, scores, best, view, state
    random.seed(42)
    env = make_env(map_choice.get())
    q = {}               # tukša Q tabula - čūska vēl neko nezina
    scores = []          # āboli katrā nospēlētajā spēlē
    best = 0             # labākais rezultāts
    view = env.reset()
    state = state_of(view)
    board.config(width=env.width * CELL, height=env.height * CELL)


def get_epsilon():
    # Sākumā 1 (viss nejauši), pamazām samazinās līdz 0.01.
    return max(0.01, 1 - len(scores) / (0.7 * GAMES))


# ---------------------------------------------------------------
# 3. Viens čūskas solis + Q tabulas atjaunošana (tā pati formula kā train.py)
# ---------------------------------------------------------------
def learn_step():
    global view, state, best

    # izvēlamies darbību: nejauši vai labāko pēc tabulas
    if random.random() < get_epsilon():
        action = random.choice([0, 1, 2])
    else:
        action = best_action(q, state)

    view, reward, done = env.step(action)
    new_state = state_of(view)

    if state not in q:
        q[state] = [0.0, 0.0, 0.0]
    if new_state not in q:
        q[new_state] = [0.0, 0.0, 0.0]
    if done:
        future = 0
    else:
        future = 0.9 * max(q[new_state])
    q[state][action] = q[state][action] + 0.1 * (reward + future - q[state][action])
    state = new_state

    if done:                     # spēle beigusies: pierakstām rezultātu un sākam jaunu
        scores.append(env.score)
        best = max(best, env.score)
        view = env.reset()
        state = state_of(view)


# ---------------------------------------------------------------
# 4. Zīmēšana: laukums, teksts un līkne
# ---------------------------------------------------------------
def draw():
    board.delete("all")
    for cell in view.walls:
        r = cell[0]
        c = cell[1]
        board.create_rectangle(c * CELL, r * CELL, (c + 1) * CELL, (r + 1) * CELL, fill="gray")
    if view.food is not None:
        r = view.food[0]
        c = view.food[1]
        board.create_oval(c * CELL, r * CELL, (c + 1) * CELL, (r + 1) * CELL, fill="red")
    for cell in view.snake:
        r = cell[0]
        c = cell[1]
        board.create_rectangle(c * CELL, r * CELL, (c + 1) * CELL, (r + 1) * CELL, fill="lime")

    info.config(text="Spēle " + str(len(scores)) + "/" + str(GAMES)
                + "   epsilon = " + str(round(get_epsilon(), 2))
                + "   labākais: " + str(best))

    # Līkne
    curve.delete("all")
    if len(scores) < 2:
        return
    top = max(max(scores), 1)                 # lielākais rezultāts = līknes augšā
    step = max(1, len(scores) // 400)         # zīmējam ne vairāk kā ~400 punktus
    gray_points = []
    blue_points = []
    for i in range(0, len(scores), step):
        x = 10 + i * (W - 20) / len(scores)   # spēles numurs -> x pikseļos
        last50 = scores[max(0, i - 49):i + 1]
        average = sum(last50) / len(last50)
        # y: jo vairāk ābolu, jo augstāk (ekrānā y aug uz leju, tāpēc atņemam)
        gray_points.append(x)
        gray_points.append(H - 10 - scores[i] * (H - 20) / top)
        blue_points.append(x)
        blue_points.append(H - 10 - average * (H - 20) / top)
    if len(gray_points) >= 4:                 # līnijai vajag vismaz 2 punktus
        curve.create_line(gray_points, fill="lightgray")
        curve.create_line(blue_points, fill="blue", width=2)


# ---------------------------------------------------------------
# 5. Taimeris: izpilda dažus soļus, pārzīmē un pēc 30 ms atkārto
# ---------------------------------------------------------------
def tick():
    for i in range(speed.get()):
        if len(scores) < GAMES:
            learn_step()
    draw()
    window.after(30, tick)


# ---------------------------------------------------------------
# 6. Logs
# ---------------------------------------------------------------
window = tk.Tk()
window.title("Čūska mācās")

bar = tk.Frame(window)
bar.pack()
map_choice = tk.StringVar(value="karte_1")
tk.OptionMenu(bar, map_choice, "karte_1", "karte_2", "karte_3", "karte_4", "karte_5", "karte",
              command=restart).pack(side="left")
speed = tk.Scale(bar, from_=1, to=400, orient="horizontal", label="Ātrums", length=200)
speed.pack(side="left")
tk.Button(bar, text="Sākt no jauna", command=restart).pack(side="left")

info = tk.Label(window, font=("Consolas", 11))
info.pack()
board = tk.Canvas(window, bg="black")
board.pack(side="left")
curve = tk.Canvas(window, width=W, height=H, bg="white")
curve.pack(side="left")

restart()
tick()
window.mainloop()
