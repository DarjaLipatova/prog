"""Tabulāra Q-learning apmācība un reproducējams novērtējums."""
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from snake_env import (ACTIONS, DIRECTIONS, SEED, SnakeEnv, basic_features,
                       is_deadly, next_cell, map_names)  # noqa: E402

MASTER_SEED = 42
MAX_STEPS = 5000
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
CONFIGS = [
    {"name": "Bāze: 11 pazīmes, karte_1", "key": "basic", "maps": ["karte_1"],
     "episodes": 1600, "alpha": 0.12, "gamma": 0.90, "shaping": False},
    {"name": "Attāluma pazīmes, karte_1", "key": "distance", "maps": ["karte_1"],
     "episodes": 2200, "alpha": 0.12, "gamma": 0.92, "shaping": False},
    {"name": "Apmācība kartēs 1–3", "key": "distance", "maps": ["karte_1", "karte_2", "karte_3"],
     "episodes": 4000, "alpha": 0.12, "gamma": 0.92, "shaping": False},
    {"name": "Potenciāla atalgojums + kartes 1–3", "key": "distance", "maps": ["karte_1", "karte_2", "karte_3"],
     "episodes": 4000, "alpha": 0.10, "gamma": 0.95, "shaping": True},
]


def state_key(view, feature_set):
    base = basic_features(view)
    if feature_set == "basic":
        return ",".join(map(str, base))
    head_r, head_c = view.snake[0]
    body = set(view.snake[:-1])
    distance_bins = []
    for turn in (0, 1, -1):
        dr, dc = DIRECTIONS[(view.direction + turn) % 4]
        r, c, distance = head_r + dr, head_c + dc, 0
        while (0 <= r < view.height and 0 <= c < view.width
               and (r, c) not in view.walls and (r, c) not in body):
            distance += 1
            r += dr
            c += dc
        distance_bins.append(0 if distance <= 1 else 1 if distance <= 4 else 2)
    return ",".join(map(str, base + tuple(distance_bins)))


def q_values(table, key):
    return table.setdefault(key, [0.0, 0.0, 0.0])


def choose_action(table, key, epsilon, rng):
    if rng.random() < epsilon:
        return rng.choice(ACTIONS)
    values = q_values(table, key)
    best = max(values)
    return rng.choice([action for action, value in enumerate(values) if value == best])


def potential(view):
    if view.food is None:
        return 0.0
    hr, hc = view.snake[0]
    fr, fc = view.food
    return - (abs(hr - fr) + abs(hc - fc)) / (view.height + view.width)


def death_reason(view, target, env):
    r, c = target
    if not (0 <= r < view.height and 0 <= c < view.width) or target in view.walls:
        return "siena"
    if target in view.snake[:-1]:
        return "ķermenis"
    if env.food is None:
        return "uzvara"
    return "riņķošana"


def train_episode(config, table, episode_index, rng, seed_offset=0):
    maps = config["maps"]
    map_name = maps[(episode_index - 1) % len(maps)]
    # Treniņa vides sēklas sākas ārpus turnīra diapazona 42–61.
    environment_seed = 10_000 + seed_offset + episode_index
    env = SnakeEnv(map_name, seed=environment_seed)
    epsilon = 0.90 - 0.82 * (episode_index - 1) / max(1, config["episodes"] - 1)
    apples, total_reward = 0, 0.0
    view = env.view()
    for _ in range(MAX_STEPS):
        key = state_key(view, config["key"])
        action = choose_action(table, key, epsilon, rng)
        old_potential = potential(view)
        target = next_cell(view, action)
        next_view, reward, done = env.step(action)
        if config["shaping"]:
            reward += config["gamma"] * potential(next_view) - old_potential
        values = q_values(table, key)
        future = 0.0 if done else max(q_values(table, state_key(next_view, config["key"])))
        values[action] += config["alpha"] * (reward + config["gamma"] * future - values[action])
        total_reward += reward
        view = next_view
        if done:
            break
    return env.score, total_reward, epsilon


def greedy_game(table, feature_set, map_name, seed, keep_path=False):
    env = SnakeEnv(map_name, seed=seed)
    path = [env.view()]
    reason = "soļu_limits"
    death_cell = None
    for _ in range(MAX_STEPS):
        view = env.view()
        values = table.get(state_key(view, feature_set), (0.0, 0.0, 0.0))
        action = max(ACTIONS, key=lambda item: values[item])
        target = next_cell(view, action)
        next_view, _, done = env.step(action)
        if keep_path:
            path.append(next_view)
        if done:
            reason = death_reason(view, target, env)
            if reason in ("siena", "ķermenis"):
                # Sadursmē vide galvu nepārvieto, tāpēc jāsaglabā sadursmes mērķis.
                death_cell = target
            elif reason == "riņķošana":
                # Bada nāvē gājiens ir derīgs; nāves vieta ir jaunā galvas šūna.
                death_cell = next_view.snake[0]
            break
    return {"score": env.score, "reason": reason, "death_cell": death_cell,
            "path": path if keep_path else None}


def evaluate_q(table, feature_set, maps, seeds):
    by_map = {}
    for map_name in maps:
        games = [greedy_game(table, feature_set, map_name, seed) for seed in seeds]
        by_map[map_name] = {
            "scores": [game["score"] for game in games],
            "mean": sum(game["score"] for game in games) / len(games),
            "deaths": {reason: sum(game["reason"] == reason for game in games)
                       for reason in ("siena", "ķermenis", "riņķošana", "uzvara")},
        }
    return by_map


def random_game(map_name, seed):
    env = SnakeEnv(map_name, seed=seed)
    rng = random.Random(seed)
    reason = "soļu_limits"
    for _ in range(MAX_STEPS):
        view = env.view()
        action = rng.choice(ACTIONS)
        target = next_cell(view, action)
        next_view, _, done = env.step(action)
        if done:
            reason = death_reason(view, target, env)
            break
    return {"score": env.score, "reason": reason}


def main():
    rng = random.Random(MASTER_SEED)
    validation_seeds = range(500, 508)  # nav turnīra sēklas
    comparisons = []
    tables = {}
    learning = {}
    for index, config in enumerate(CONFIGS):
        table, scores, returns = {}, [], []
        policy_snapshots = {}
        rng = random.Random(MASTER_SEED + index)
        print(f"Eksperiments {index + 1}/{len(CONFIGS)}: {config['name']}", flush=True)
        for episode in range(1, config["episodes"] + 1):
            score, reward, epsilon = train_episode(config, table, episode, rng,
                                                   seed_offset=index * 100_000)
            scores.append(score)
            returns.append(reward)
            if episode in (10, 100, 1000):
                policy_snapshots[str(episode)] = {key: values[:] for key, values in table.items()}
            if episode % 500 == 0 or episode == config["episodes"]:
                recent = sum(scores[-100:]) / len(scores[-100:])
                print(f"  {episode}/{config['episodes']}: pēdējo spēļu vidējais {recent:.2f} āboli, "
                      f"epsilon={epsilon:.3f}, Q stāvokļi={len(table)}", flush=True)
        validation = evaluate_q(table, config["key"], ["karte_1", "karte_2", "karte_3"],
                                validation_seeds)
        mean_score = sum(data["mean"] for data in validation.values()) / len(validation)
        row = {"name": config["name"], "key": config["key"], "maps": config["maps"],
               "episodes": config["episodes"], "validation_mean": mean_score,
               "validation": validation, "states": len(table),
               "learning": scores, "returns": returns}
        comparisons.append(row)
        tables[config["name"]] = table
        learning[config["name"]] = scores
        learning[config["name"] + "__snapshots"] = policy_snapshots

    winner = max(comparisons, key=lambda item: item["validation_mean"])
    final_table = tables[winner["name"]]
    snapshots = {}
    for episode_count in (10, 100, 1000):
        # Saglabātā tabula ir tieši tā, kāda bija pēc attiecīgā treniņa epizožu skaita.
        partial_table = learning[winner["name"] + "__snapshots"].get(str(episode_count), final_table)
        replay = greedy_game(partial_table, winner["key"], "karte_1", 9000 + episode_count, True)
        snapshots[str(episode_count)] = {"score": replay["score"], "reason": replay["reason"],
                                         "snake": [list(cell) for cell in replay["path"][-1].snake],
                                         "food": list(replay["path"][-1].food) if replay["path"][-1].food else None}

    evaluation_maps = map_names() + ["Enia"]
    map_lookup = {name: name for name in map_names()}
    map_lookup["Enia"] = str((HERE / "karte").resolve())
    tournament_seeds = range(42, 62)
    report_results = {"random": {}, "baseline": {}, "best": {}, "death_heat": {}}
    baseline_row = comparisons[0]
    baseline_table = tables[baseline_row["name"]]
    for map_label in evaluation_maps:
        map_name = map_lookup[map_label]
        rand_games = [random_game(map_name, seed) for seed in tournament_seeds]
        baseline_games = [greedy_game(baseline_table, "basic", map_name, seed) for seed in tournament_seeds]
        best_games = [greedy_game(final_table, winner["key"], map_name, seed) for seed in tournament_seeds]
        for label, games in (("random", rand_games), ("baseline", baseline_games), ("best", best_games)):
            report_results[label][map_label] = {
                "scores": [game["score"] for game in games],
                "mean": sum(game["score"] for game in games) / len(games),
                "deaths": {reason: sum(game["reason"] == reason for game in games)
                           for reason in ("siena", "ķermenis", "riņķošana", "uzvara")},
            }
        heat = {}
        for game_index, _game in enumerate(best_games):
            # Nāves vietu siltumkarte: galvas šūna pēdējā spēles solī.
            replay = greedy_game(final_table, winner["key"], map_name, 42 + game_index, True)
            if replay["path"] and replay["reason"] in ("siena", "ķermenis", "riņķošana"):
                cell = replay["death_cell"]
                coord = f"{cell[0]},{cell[1]}"
                heat[coord] = heat.get(coord, 0) + 1
        report_results["death_heat"][map_label] = heat

    payload = {
        "seed": MASTER_SEED, "winner": winner["name"], "winner_features": winner["key"],
        "winner_validation_mean": winner["validation_mean"],
        "experiments": [{k: v for k, v in row.items() if k not in ("learning", "returns", "validation")}
                        for row in comparisons],
        "curves": {name: values for name, values in learning.items()
                   if not name.endswith("__snapshots")},
        "checkpoints": snapshots, "evaluation": report_results,
    }
    (HERE / "q_table.json").write_text(json.dumps({"features": winner["key"], "q": final_table},
                                                    ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (HERE / "training_results.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Labākais: {winner['name']}; validācijas vidējais {winner['validation_mean']:.2f}", flush=True)
    from report import generate_report
    generate_report(payload)


if __name__ == "__main__":
    main()
