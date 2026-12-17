import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snake_env import ACTIONS, SEED, SnakeEnv, basic_features, next_cell, is_deadly


FOLDER = Path(__file__).resolve().parent
MAPS = ("karte_1", "karte_2", "karte_3")
EPISODES = 12000
MAX_STEPS = 5000
ALPHA = 0.15
GAMMA = 0.97


def state_features(view):
    features = list(basic_features(view))
    for action in ACTIONS:
        cell = next_cell(view, action)
        distance = 0
        while distance < 6:
            if is_deadly(view, cell):
                break
            distance += 1
            dr = cell[0] - view.snake[0][0]
            dc = cell[1] - view.snake[0][1]
            if abs(dr) + abs(dc) >= 6:
                break
            row_delta = 1 if dr > 0 else (-1 if dr < 0 else 0)
            col_delta = 1 if dc > 0 else (-1 if dc < 0 else 0)
            cell = (cell[0] + row_delta, cell[1] + col_delta)
        features.append(min(distance, 6))
    return tuple(features)


def choose_action(q_table, state, epsilon, rng):
    if rng.random() < epsilon:
        return rng.choice(ACTIONS)
    values = q_table.setdefault(state, [0.0, 0.0, 0.0])
    best = max(values)
    return rng.choice([action for action, value in enumerate(values) if value == best])


def train():
    rng = random.Random(SEED)
    q_table = {}
    scores = {map_name: [] for map_name in MAPS}

    for episode in range(EPISODES):
        map_name = MAPS[episode % len(MAPS)]
        env = SnakeEnv(map_name, SEED + episode)
        view = env.reset()
        epsilon = max(0.03, 1.0 - episode / (EPISODES * 0.75))

        for _ in range(MAX_STEPS):
            state = state_features(view)
            action = choose_action(q_table, state, epsilon, rng)
            next_view, reward, done = env.step(action)
            next_state = state_features(next_view)

            values = q_table.setdefault(state, [0.0, 0.0, 0.0])
            next_values = q_table.setdefault(next_state, [0.0, 0.0, 0.0])
            target = reward if done else reward + GAMMA * max(next_values)
            values[action] += ALPHA * (target - values[action])

            view = next_view
            if done:
                break

        scores[map_name].append(env.score)
        if (episode + 1) % 1000 == 0:
            print(f"Trenetas {episode + 1}/{EPISODES} speles")

    serializable = {
        "table": {json.dumps(list(state)): values for state, values in q_table.items()}
    }
    serializable["meta"] = {
        "episodes": EPISODES,
        "alpha": ALPHA,
        "gamma": GAMMA,
        "epsilon_start": 1.0,
        "epsilon_end": 0.03,
        "maps": list(MAPS),
        "seed": SEED,
    }
    with (FOLDER / "q_table.json").open("w", encoding="utf-8") as file:
        json.dump(serializable, file, ensure_ascii=False)

    with (FOLDER / "learning.json").open("w", encoding="utf-8") as file:
        json.dump(scores, file, ensure_ascii=False)

    print("Saglabats: q_table.json")
    print("Stavokli:", len(q_table))


if __name__ == "__main__":
    train()
