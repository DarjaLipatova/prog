"""Q-learning treniņš.   Palaišana:  python train.py   (izveido q_table.json un results.json)"""
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_env import ACTIONS, REWARD_DEATH, REWARD_FOOD, SnakeEnv, basic_features, is_deadly, next_cell  # noqa: E402
from agent import features, key  # noqa: E402

HERE = Path(__file__).resolve().parent
OWN_MAP = str(HERE / "karte")            # SnakeEnv pievieno ".txt"
MAPS = ["karte_1", "karte_2", "karte_3", "karte_4", "karte_5", OWN_MAP]
SCORED = MAPS[:3]                        # turnīra kartes
EVAL_SEEDS = range(42, 62)               # turnīra spēles: treniņā neizmanto
VAL_SEEDS = range(100, 120)              # modeļa izvēlei
FEATURES = {"basic": basic_features, "own": features}


def label(m):
    return "mana karte" if m == OWN_MAP else m


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


class Learner:
    """Q-learning pa vienam solim. To izmanto train.py un live.py."""

    def __init__(self, maps, feat="own", alpha=0.1, gamma=0.9, eps=(0.1, 0.1), episodes=3000, seed=1):
        self.feat = FEATURES[feat]
        self.alpha, self.gamma = alpha, gamma
        self.eps0, self.eps1 = eps
        self.episodes = episodes
        self.rng = random.Random(seed)
        self.envs = [SnakeEnv(m, seed=seed + i) for i, m in enumerate(maps)]
        self.Q = {}
        self.curve = []                  # āboli katrā beigtajā spēlē
        self.best = 0
        self._begin()

    @property
    def epsilon(self):
        t = min(1.0, len(self.curve) / max(1, self.episodes - 1))
        return self.eps0 + (self.eps1 - self.eps0) * t

    def _begin(self):
        self.env = self.envs[len(self.curve) % len(self.envs)]
        self.view = self.env.reset()
        self.state = key(self.feat(self.view))

    def step(self):
        q = self.Q.setdefault(self.state, [0.0, 0.0, 0.0])
        if self.rng.random() < self.epsilon:                  # izpēte
            a = self.rng.choice(ACTIONS)
        else:                                                  # labākā pēc Q tabulas
            a = q.index(max(q))
        self.view, reward, done = self.env.step(a)
        nxt = key(self.feat(self.view))
        # Q(s,a) <- Q(s,a) + alpha * (r + gamma * max Q(s',a') - Q(s,a)); ja spēle beigusies, max daļas nav
        target = reward if done else reward + self.gamma * max(self.Q.setdefault(nxt, [0.0, 0.0, 0.0]))
        q[a] += self.alpha * (target - q[a])
        self.state = nxt
        if done:
            self.curve.append(self.env.score)
            self.best = max(self.best, self.env.score)
            self._begin()
        return done


def train(maps, episodes, feat="own", snapshots=(), **kw):
    learner = Learner(maps, feat, episodes=episodes, **kw)
    snaps = {}
    while len(learner.curve) < episodes:
        learner.step()
        n = len(learner.curve)
        if n in snapshots and n not in snaps:
            snaps[n] = {k: v[:] for k, v in learner.Q.items()}
    return learner, snaps


def greedy(Q, feat):
    f = FEATURES[feat]

    def policy(view):
        q = Q.get(key(f(view)))
        return q.index(max(q)) if q else 0
    return policy


def random_policy(seed=0):
    rng = random.Random(seed)
    return lambda view: rng.choice(ACTIONS)


def play(policy, map_name, seed, frames=None):
    """Viena spēle. Atgriež punktus, beigu iemeslu un vietu, kur čūska gāja bojā."""
    env = SnakeEnv(map_name, seed=seed)
    view = env.reset()
    while True:
        action = policy(view)
        head = next_cell(view, action)
        if frames is not None:
            frames.append((view.snake, view.food))
        nxt, reward, done = env.step(action)
        if done:
            if reward == REWARD_FOOD:
                reason = "uzvara"
            else:
                r, c = head
                if not (0 <= r < view.height and 0 <= c < view.width) or head in view.walls:
                    reason = "siena"
                elif is_deadly(view, head):
                    reason = "ķermenis"
                else:
                    reason = "riņķošana"
            if frames is not None:
                frames.append((nxt.snake, nxt.food))
            return {"score": env.score, "reason": reason, "cell": view.snake[0]}
        view = nxt


def evaluate(policy, maps, seeds):
    return {label(m): mean(play(policy, m, s)["score"] for s in seeds) for m in maps}


EXPERIMENTS = [
    ("1. Bāze: basic_features, karte_1, ε=0,1", dict(maps=["karte_1"], feat="basic", eps=(0.1, 0.1), episodes=3000)),
    ("2. + ε samazinās no 0,5 līdz 0,01", dict(maps=["karte_1"], feat="basic", eps=(0.5, 0.01), episodes=3000)),
    ("3. + treniņš kartēs 1–5", dict(maps=MAPS[:5], feat="basic", eps=(0.5, 0.01), episodes=20000)),
    ("4. + savas pazīmes (strupceļš)", dict(maps=MAPS[:5], feat="own", eps=(0.5, 0.01), episodes=20000)),
    ("5. + α=0,05, γ=0,95, 50 000 spēļu", dict(maps=MAPS[:5], feat="own", eps=(0.5, 0.01), episodes=50000,
                                              alpha=0.05, gamma=0.95)),
]


def main():
    t0 = time.time()
    rp = random_policy(0)
    rows = [{"name": "0. Nejaušais aģents", "feat": None, "cfg": {}, "curve": [],
             "scores": evaluate(rp, MAPS, EVAL_SEEDS),
             "val": mean(evaluate(rp, SCORED, VAL_SEEDS).values())}]
    best = None
    for name, cfg in EXPERIMENTS:
        learner, snaps = train(snapshots=(10, 100, 1000), **cfg)
        pol = greedy(learner.Q, cfg["feat"])
        val = mean(evaluate(pol, SCORED, VAL_SEEDS).values())
        rows.append({"name": name, "feat": cfg["feat"], "cfg": {k: v for k, v in cfg.items() if k != "maps"},
                     "curve": learner.curve, "scores": evaluate(pol, MAPS, EVAL_SEEDS), "val": val})
        print(f"{name:45s} val {val:6.2f}  {time.time() - t0:5.0f}s", flush=True)
        if cfg["feat"] == "own" and (best is None or val > best[0]):
            best = (val, len(rows) - 1, learner.Q, snaps)

    _, idx, Q, snaps = best
    round_q = lambda table: {k: [round(x, 3) for x in v] for k, v in table.items()}  # noqa: E731
    (HERE / "q_table.json").write_text(json.dumps(round_q(Q)), encoding="utf-8")
    (HERE / "results.json").write_text(json.dumps(
        {"rows": rows, "best": idx, "snapshots": {str(k): round_q(v) for k, v in snaps.items()}}), encoding="utf-8")
    print(f"Labākais: {rows[idx]['name']} (val {rows[idx]['val']:.2f}). Saglabāts q_table.json, results.json")


if __name__ == "__main__":
    main()
