"""Q-learning: stāvokļa pazīmes, Q tabula un apmācība."""
from pathlib import Path
import sys
import json
import random

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from snake_env import ACTIONS, basic_features, DIRECTIONS, next_cell, is_deadly, SnakeEnv

SEED = 42
TRAIN_START = 1000
VALID_START = 10000
EVAL_START = 42
MAX_STEPS = 5000
OWN_MAP = str((HERE / "karte.txt").with_suffix(""))
TABLE_FILE = HERE / "q_table.json"


def state(view, kind):
    basic = tuple(basic_features(view))
    if kind == "basic":
        return basic
    # Lokālas pazīmes: attālums līdz šķērslim 1, 2 vai vismaz 3 soļi.
    # Ābola virzienu izsaka relatīvi pret čūsku; nav ceļa meklēšanas.
    hr, hc = view.snake[0]
    fr, fc = view.food or (hr, hc)
    dr, dc = DIRECTIONS[view.direction]
    right_r, right_c = DIRECTIONS[(view.direction + 1) % 4]
    sign = lambda x: (x > 0) - (x < 0)
    food_forward = sign((fr-hr)*dr + (fc-hc)*dc)
    food_right = sign((fr-hr)*right_r + (fc-hc)*right_c)
    distances = []
    for turn in (0, 1, -1):
        vr, vc = DIRECTIONS[(view.direction + turn) % 4]
        distance = 3
        for n in (1, 2):
            if is_deadly(view, (hr + n*vr, hc + n*vc)):
                distance = n
                break
        distances.append(distance)
    relative = basic[:3] + (food_forward, food_right) + tuple(distances)
    if kind == "exits":
        # Saskaita drošās blakus šūnas pēc katras iespējamās darbības.
        # Tās ir tikai stāvokļa pazīmes, darbību joprojām izvēlas Q tabula.
        exits = []
        for action, turn in zip(ACTIONS, (0, 1, -1)):
            cell = next_cell(view, action)
            if is_deadly(view, cell):
                exits.append(0)
                continue
            heading = (view.direction + turn) % 4
            count = 0
            for shift in (-1, 0, 1):
                vr, vc = DIRECTIONS[(heading+shift)%4]
                count += not is_deadly(view, (cell[0]+vr,cell[1]+vc))
            exits.append(min(count, 2))
        relative += tuple(exits)
    return relative


def epsilon(ep, total, decay):
    return max(.035, 1.0 - ep / max(1, total * decay))


class Learner:
    def __init__(self, kind="basic", alpha=.15, gamma=.90, decay=.8,
                 shaping=0., seed=SEED, table=None):
        self.kind, self.alpha, self.gamma = kind, alpha, gamma
        self.decay, self.shaping = decay, shaping
        self.q = {} if table is None else table
        self.rng = random.Random(seed)

    def act(self, view, eps=0., training=False):
        if eps and self.rng.random() < eps:
            return self.rng.choice(ACTIONS)
        values = self.q.get(state(view, self.kind), (0., 0., 0.))
        highest = max(values)
        choices = [i for i in ACTIONS if values[i] == highest]
        return self.rng.choice(choices) if training else choices[0]

    def learn(self, before, action, reward, after, done):
        s = state(before, self.kind)
        values = self.q.setdefault(s, [0., 0., 0.])
        # Papildu atalgojums tikai treniņā par tuvošanos ābolam.
        if self.shaping and not done and reward < 1 and before.food:
            fr, fc = before.food
            old = abs(before.snake[0][0]-fr) + abs(before.snake[0][1]-fc)
            new = abs(after.snake[0][0]-fr) + abs(after.snake[0][1]-fc)
            reward += self.shaping * (old-new)
        future = 0. if done else max(self.q.get(state(after, self.kind), (0., 0., 0.)))
        values[action] += self.alpha * (reward + self.gamma * future - values[action])


def save_table(learner, path=TABLE_FILE):
    obj = {"features": learner.kind, "seed": SEED,
           "q": {",".join(map(str, k)): v for k,v in learner.q.items()}}
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def load_table(path=TABLE_FILE):
    obj = json.loads(path.read_text(encoding="utf-8"))
    return Learner(kind=obj["features"],
                   table={tuple(map(int,k.split(","))): v for k,v in obj["q"].items()})


def game(map_key, seed, act, learner=None, eps=0., capture=False):
    env = SnakeEnv(map_key, seed=seed)
    view = env.view()
    best_view = view
    death = "limits"
    pos = None
    for _ in range(MAX_STEPS):
        action = act(view)
        target = next_cell(view, action)
        after, reward, done = env.step(action)
        if learner is not None:
            learner.learn(view, action, reward, after, done)
        if len(after.snake) > len(best_view.snake):
            best_view = after
        if done:
            if reward > 0:
                death = "uzvara"
            elif is_deadly(view, target):
                death = "siena" if (target in view.walls or not
                    (0 <= target[0] < view.height and 0 <= target[1] < view.width)) else "ķermenis"
                pos = target
            else:
                death = "riņķošana"
                pos = after.snake[0]
            break
        view = after
    else:
        pos = env.view().snake[0]
    return env.score, death, pos, best_view if capture else None


AGENT_NAME: str = "Sabine"
# Ja tabula vēl nav izveidota, train.py joprojām var importēt šo moduli.
_MODEL = load_table() if TABLE_FILE.exists() else None


def act(view) -> int:
    global _MODEL
    if _MODEL is None:
        _MODEL = load_table()
    return _MODEL.act(view)
