"""Train Q-learning policies, select on separate seeds and report holdout results."""

import argparse
import json
import statistics
from collections import Counter
from dataclasses import dataclass
from random import Random

from agent import HERE, features, greedy
from snake_env import ACTIONS, SEED, SnakeEnv, is_deadly, next_cell

MAPS = ("karte_1", "karte_2", "karte_3", "karte_4", "karte_5")
CUSTOM = "../matiss_pilans/karte"


@dataclass(frozen=True)
class Experiment:
    name: str
    mode: str
    maps: tuple
    shaping: float = 0.0
    tuned: bool = False
    length: int = 1

    def learner(self, episodes):
        if self.tuned:
            return Learner(self.mode, .14, .95, .025, self.shaping, episodes, tuned=True)
        return Learner(self.mode, .18, .92, .08, self.shaping, episodes)


CONFIGS = (
    Experiment("Bāze", "basic", MAPS[:1]),
    Experiment("Relatīvas pazīmes", "relative", MAPS[:1]),
    Experiment("Vairākas kartes", "relative", MAPS[:3]),
    Experiment("Divu soļu skats", "room", MAPS[:3]),
    Experiment("Blīvāks atalgojums", "room", MAPS[:3], shaping=.20),
    Experiment("Brīvās izejas", "branches", MAPS[:3], tuned=True, length=4),
    Experiment("Brīvās izejas + tuvums", "branches", MAPS[:3], shaping=.08, tuned=True, length=4),
)
ZERO = (0.0, 0.0, 0.0)


class Learner:
    def __init__(self, mode, alpha, gamma, epsilon_min, shaping, episodes, *, tuned=False):
        self.mode, self.alpha, self.gamma = mode, alpha, gamma
        self.epsilon_min, self.shaping, self.episodes = epsilon_min, shaping, episodes
        self.tuned = tuned
        self.table = {}
        self.rng = Random(SEED)
        self.count = 0

    @property
    def epsilon(self):
        step = self.count
        if self.tuned:
            step = max(step, int(self.episodes * .35) + step // 2)
        return max(self.epsilon_min, 1 - step / max(1, self.episodes * .8))

    def action(self, view, training=False):
        values = self.table.get(features(view, self.mode), ZERO)
        if training:
            if self.rng.random() < self.epsilon:
                return self.rng.choice(ACTIONS)
            highest = max(values)
            return self.rng.choice([a for a in ACTIONS if values[a] == highest])
        return greedy(values)

    def update(self, view, action, next_view, reward, done):
        state = features(view, self.mode)
        if self.shaping and reward == -.01:
            old = sum(abs(a - b) for a, b in zip(view.snake[0], view.food))
            new = sum(abs(a - b) for a, b in zip(next_view.snake[0], view.food))
            reward += self.shaping * (old - new)
        values = self.table.setdefault(state, list(ZERO))
        future = 0 if done else max(self.table.get(features(next_view, self.mode), ZERO))
        alpha = self.alpha
        if self.tuned:
            alpha = .018 + (alpha - .018) * (1 - self.count / self.episodes) ** 1.25
        values[action] += alpha * (reward + self.gamma * future - values[action])


def episode(env, action, learn=None, capture=False):
    view = env.view()
    frames = [view] if capture else []
    for _ in range(5000):
        move = action(view)
        target = next_cell(view, move)
        next_view, reward, done = env.step(move)
        if capture:
            frames.append(next_view)
        if learn is not None:
            learn(view, move, next_view, reward, done)
        if done:
            r, c = target
            if reward >= 0:
                return env.score, "Uzvara", None, frames
            if not (0 <= r < view.height and 0 <= c < view.width) or target in view.walls:
                return env.score, "Siena", target, frames
            if is_deadly(view, target):
                return env.score, "Ķermenis", target, frames
            return env.score, "Riņķošana", next_view.snake[0], frames
        view = next_view
    return env.score, "Soļu limits", None, frames


def evaluate(policy, names, first_seed, count=20, random_agent=False):
    rows = {}
    for name in names:
        scores, reasons, hits = [], Counter(), Counter()
        for seed in range(first_seed, first_seed + count):
            rng = Random(seed)
            action = (lambda _view: rng.choice(ACTIONS)) if random_agent else policy
            score, cause, cell, _ = episode(SnakeEnv(name, seed=seed), action)
            scores.append(score)
            reasons[cause] += 1
            if cell is not None:
                r, c = cell
                hits[f"{r},{c}"] += 1
        rows[name] = {"mean": statistics.mean(scores), "best": max(scores),
                      "deaths": dict(reasons), "positions": dict(hits)}
    return rows


def train(episodes):
    candidates = []
    for config in CONFIGS:
        total = episodes * config.length
        model = config.learner(total)
        scores, snapshots = [], {}
        for index in range(total):
            model.count = index
            env = SnakeEnv(config.maps[index % len(config.maps)], seed=SEED * 1000 + index)
            score, _, _, _ = episode(env, lambda view: model.action(view, True), model.update)
            scores.append(score)
            if index + 1 in (10, 100, 1000, total):
                snapshots[index + 1] = {
                    "features": config.mode, "q": {key: values[:] for key, values in model.table.items()}
                }
        validation = evaluate(model.action, MAPS[:3], 420, 12)
        average = statistics.mean(row["mean"] for row in validation.values())
        print(f"{config.name} ({total} spēles): validācija {average:.3f}", flush=True)
        candidates.append((config.name, model, scores, snapshots, validation, average))
    best = max(candidates, key=lambda row: row[-1])
    (HERE / "q_table.json").write_text(json.dumps(best[3][len(best[2])], separators=(",", ":")) + "\n", encoding="utf-8")
    names = (*MAPS, CUSTOM)
    comparisons = {
        "Nejaušs": evaluate(None, names, SEED, random_agent=True),
        "Bāze": evaluate(candidates[0][1].action, names, SEED),
        "Labākais": evaluate(best[1].action, names, SEED),
    }
    from report import write_report
    write_report(candidates, best, comparisons, names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=6000)
    args = parser.parse_args()
    if args.episodes < 1000:
        parser.error("--episodes must be at least 1000 for the report checkpoints")
    train(args.episodes)


if __name__ == "__main__":
    main()
