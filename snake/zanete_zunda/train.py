
# QUEEN Z SNAKE | Full Q-learning training
# Autore: Zanete Zunda

import sys
import json
import random
import copy
import html
import time

from pathlib import Path
from collections import Counter

import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, Circle

BASE = Path(__file__).resolve().parent
REPORT = BASE / "report"

sys.path.insert(0, str(BASE.parent))

from snake_env import (
    SnakeEnv,
    ACTIONS,
    next_cell,
    map_names
)

from agent import (
    QLearner,
    greedy_action
)

SEED = 42
EPISODES = 6000

TRAIN_MAPS = [
    "karte_1",
    "karte_2",
    "karte_3",
    "karte_4",
    "karte_5"
]

VALIDATION_SEEDS = range(62, 72)
TEST_SEEDS = range(42, 62)

BG = "#FFF0F5"
PINK = "#D85A94"
DARK = "#B83E77"
LIGHT = "#FCE4EE"
GREEN = "#248A50"
RED = "#D83C4B"
WALL = "#87345D"

COLORS = [
    "#E5A5BF",
    "#D85A94",
    "#B83E77",
    "#248A50"
]


# Eksperimentu iestatījumi
EXPERIMENTS = [

    {
        "name": "Baseline",
        "mode": "basic",
        "alpha": 0.1,
        "gamma": 0.9,
        "decay": 0.997,
        "maps": ["karte_1"]
    },

    {
        "name": "Tuned parameters",
        "mode": "basic",
        "alpha": 0.15,
        "gamma": 0.97,
        "decay": 0.999,
        "maps": ["karte_1"]
    },

    {
        "name": "Extended features",
        "mode": "extended",
        "alpha": 0.15,
        "gamma": 0.97,
        "decay": 0.999,
        "maps": ["karte_1"]
    },

    {
        "name": "Multi-map training",
        "mode": "extended",
        "alpha": 0.15,
        "gamma": 0.97,
        "decay": 0.999,
        "maps": TRAIN_MAPS
    }
]


# Individuālās kartes ceļš
def map_path(name):

    if name == "Sava karte":

        return str(BASE / "karte")

    return name


# Diagrammu saglabāšana
def save_plot(fig, filename):

    fig.tight_layout()

    fig.savefig(
        REPORT / filename,
        dpi=170,
        bbox_inches="tight",
        facecolor=BG
    )

    plt.close(fig)


# Vienas spēles apmācība
def train_episode(agent, name, seed):

    env = SnakeEnv(
        map_path(name),
        seed=seed
    )

    view = env.view()
    done = False

    while not done:

        action = agent.choose(view)

        new_view, reward, done = (
            env.step(action)
        )

        agent.learn(
            view,
            action,
            reward,
            new_view,
            done
        )

        view = new_view

    agent.end_episode()

    return env.score


# Vienas spēles vērtēšana bez apmācības
def evaluate_game(
    policy,
    name,
    seed
):

    env = SnakeEnv(
        map_path(name),
        seed=seed
    )

    rng = random.Random(seed)

    view = env.view()

    done = False
    reason = "Uzvara"

    death_cell = None

    while not done:

        if policy is None:

            action = rng.choice(ACTIONS)

        else:

            action = greedy_action(
                view,
                policy
            )

        target = next_cell(
            view,
            action
        )

        new_view, reward, done = (
            env.step(action)
        )

        if done and reward < 0:

            r, c = target

            if (
                r < 0
                or r >= view.height
                or c < 0
                or c >= view.width
                or target in view.walls
            ):

                reason = "Siena"

                death_cell = view.snake[0]

            elif target in view.snake[:-1]:

                reason = "Ķermenis"

                death_cell = view.snake[0]

            else:

                reason = "Riņķošana"

                death_cell = new_view.snake[0]

        view = new_view

    return {
        "score": env.score,
        "reason": reason,
        "death_cell": death_cell,
        "view": view
    }


# Aģenta pārbaude noteiktās kartēs
def evaluate_policy(
    policy,
    maps,
    seeds
):

    results = {}

    for name in maps:

        games = [

            evaluate_game(
                policy,
                name,
                seed
            )

            for seed in seeds
        ]

        scores = [
            game["score"]
            for game in games
        ]

        results[name] = {
            "mean": float(np.mean(scores)),
            "maximum": max(scores),
            "games": games
        }

    return results


# Vidējais rezultāts vairākās kartēs
def overall_mean(results):

    return float(

        np.mean([
            result["mean"]
            for result in results.values()
        ])
    )


# Pilns viena eksperimenta treniņš
def train_experiment(config):

    agent = QLearner(
        mode=config["mode"],
        alpha=config["alpha"],
        gamma=config["gamma"],
        epsilon=1.0,
        decay=config["decay"]
    )

    rng = random.Random(SEED)

    scores = []
    checkpoints = {}

    start = time.perf_counter()

    for episode in range(1, EPISODES + 1):

        name = rng.choice(
            config["maps"]
        )

        # Atšķirīgas sēklas no testa spēlēm
        seed = 10000 + episode

        score = train_episode(
            agent,
            name,
            seed
        )

        scores.append(score)

        if episode in (10, 100, 1000):

            checkpoints[episode] = (
                copy.deepcopy(agent.export())
            )

        if episode % 500 == 0:

            average = np.mean(
                scores[-100:]
            )

            print(
                f"Spēle {episode}/{EPISODES} | "
                f"Vidējais: {average:.2f} | "
                f"Labākais: {max(scores)} | "
                f"Epsilon: {agent.epsilon:.3f}",
                flush=True
            )

    policy = copy.deepcopy(
        agent.export()
    )

    validation = evaluate_policy(
        policy,
        TRAIN_MAPS[:3],
        VALIDATION_SEEDS
    )

    return {
        "config": config,
        "scores": scores,
        "policy": policy,
        "checkpoints": checkpoints,
        "validation": validation,
        "validation_mean": overall_mean(
            validation
        ),
        "duration": (
            time.perf_counter() - start
        )
    }


# 1. Mācīšanās līknes
def learning_plot(experiments):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 9),
        facecolor=BG
    )

    for i, (ax, experiment) in enumerate(
        zip(axes.flatten(), experiments)
    ):

        scores = np.array(
            experiment["scores"]
        )

        episodes = np.arange(
            1, len(scores) + 1
        )

        kernel = np.ones(100) / 100

        average = np.convolve(
            scores,
            kernel,
            mode="valid"
        )

        ax.plot(
            episodes,
            scores,
            color="#E5A5BF",
            alpha=0.45,
            linewidth=0.6,
            label="Āboli spēlē"
        )

        ax.plot(
            episodes[99:],
            average,
            color=COLORS[i],
            linewidth=2,
            label="Vidējais 100 spēlēs"
        )

        ax.set_title(
            experiment["config"]["name"]
        )

        ax.set_xlabel("Spēle")
        ax.set_ylabel("Ābolu skaits")

        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)

    fig.suptitle(
        "QUEEN Z | Mācīšanās līknes",
        color=DARK,
        fontsize=20
    )

    save_plot(
        fig,
        "learning_curves.png"
    )


# Spēles vizualizācija
def draw_board(ax, view):

    ax.set_facecolor(LIGHT)

    for r, c in view.walls:

        ax.add_patch(
            Rectangle(
                (c, r),
                1, 1,
                color=WALL
            )
        )

    for i, (r, c) in enumerate(
        view.snake
    ):

        ax.add_patch(
            Rectangle(
                (c + 0.05, r + 0.05),
                0.9, 0.9,
                color=DARK if i == 0 else PINK
            )
        )

    if view.food is not None:

        r, c = view.food

        ax.add_patch(
            Circle(
                (c + 0.5, r + 0.5),
                0.35,
                color=RED
            )
        )

    ax.set_xlim(
        0, view.width
    )

    ax.set_ylim(
        view.height, 0
    )

    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


# 2. Pirms un pēc apmācības
def before_after_plot(best):

    fig, axes = plt.subplots(
        1, 3,
        figsize=(14, 5),
        facecolor=BG
    )

    scores = []

    for ax, episode in zip(
        axes,
        [10, 100, 1000]
    ):

        policy = best["checkpoints"][episode]

        game = evaluate_game(
            policy,
            "karte_1",
            seed=72
        )

        scores.append(game["score"])

        draw_board(
            ax,
            game["view"]
        )

        ax.set_title(
            f"Pēc {episode} spēlēm\n"
            f"Āboli: {game['score']}"
        )

    fig.suptitle(
        "Aģenta attīstība",
        fontsize=20,
        color=DARK
    )

    save_plot(
        fig,
        "before_after.png"
    )

    return scores


# 3. Aģentu salīdzinājums
def comparison_plot(
    random_results,
    baseline_results,
    best_results,
    maps
):

    fig, ax = plt.subplots(
        figsize=(13, 6),
        facecolor=BG
    )

    positions = np.arange(
        len(maps)
    )

    for offset, result, color, name in [

        (
            -0.25,
            random_results,
            "#E5A5BF",
            "Random agent"
        ),

        (
            0,
            baseline_results,
            PINK,
            "Baseline"
        ),

        (
            0.25,
            best_results,
            GREEN,
            "Labākais aģents"
        )
    ]:

        values = [
            result[name]["mean"]
            for name in maps
        ]

        bars = ax.bar(
            positions + offset,
            values,
            width=0.24,
            color=color,
            label=name
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            fontsize=9
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(maps)

    ax.set_ylabel(
        "Vidējais ābolu skaits"
    )

    ax.set_title(
        "Aģentu salīdzinājums visās kartēs",
        color=DARK,
        fontsize=18
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.margins(y=0.15)

    save_plot(
        fig,
        "comparison.png"
    )


# 4. Nāves iemesli
def deaths_plot(best_results, maps):

    fig, ax = plt.subplots(
        figsize=(12, 6),
        facecolor=BG
    )

    positions = np.arange(len(maps))

    bottom = np.zeros(len(maps))

    for reason, color in [

        ("Siena", DARK),
        ("Ķermenis", PINK),
        ("Riņķošana", "#E5A5BF"),
        ("Uzvara", GREEN)
    ]:

        values = []

        for name in maps:

            counts = Counter(
                game["reason"]

                for game in
                best_results[name]["games"]
            )

            values.append(
                counts[reason]
            )

        ax.bar(
            positions,
            values,
            bottom=bottom,
            color=color,
            label=reason
        )

        bottom += np.array(values)

    ax.set_xticks(positions)
    ax.set_xticklabels(maps)

    ax.set_ylabel("Spēļu skaits")

    ax.set_title(
        "Labākā aģenta spēļu beigu iemesli",
        color=DARK,
        fontsize=18
    )

    ax.legend()

    save_plot(
        fig,
        "death_reasons.png"
    )


# 5. Nāves vietu siltumkarte
def heatmap_plot(best_results, maps):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(14, 9),
        facecolor=BG
    )

    matrices = []

    for name in maps:

        env = SnakeEnv(
            map_path(name),
            seed=42
        )

        grid = np.zeros(
            (env.height, env.width)
        )

        for game in best_results[name]["games"]:

            cell = game["death_cell"]

            if cell is not None:

                grid[cell] += 1

        matrices.append(
            (env, grid)
        )

    maximum = max(
        1,
        max(
            grid.max()
            for _, grid in matrices
        )
    )

    for ax, name, (env, grid) in zip(
        axes.flatten(),
        maps,
        matrices
    ):

        background = np.zeros(
            (env.height, env.width)
        )

        for r, c in env.walls:

            background[r, c] = 1

        ax.imshow(
            background,
            cmap=ListedColormap(
                [LIGHT, WALL]
            ),
            vmin=0,
            vmax=1
        )

        masked = np.ma.masked_where(
            grid == 0,
            grid
        )

        image = ax.imshow(
            masked,
            cmap="YlOrRd",
            vmin=0,
            vmax=maximum,
            alpha=0.95
        )

        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Nāves vietu siltumkarte",
        fontsize=20,
        color=DARK
    )

    fig.tight_layout(
        rect=[0, 0, 0.9, 0.94]
    )

    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Nāves gadījumu skaits",
        fraction=0.025
    )

    fig.savefig(
        REPORT / "heatmap.png",
        dpi=170,
        bbox_inches="tight",
        facecolor=BG
    )

    plt.close(fig)


# HTML atskaites un README ģenerēšana
def create_report(
    experiments,
    best,
    random_results,
    baseline_results,
    best_results,
    maps,
    snapshot_scores
):

    best_name = best["config"]["name"]

    random_mean = overall_mean(
        random_results
    )

    baseline_mean = overall_mean(
        baseline_results
    )

    best_mean = overall_mean(
        best_results
    )

    transfer = best_results[
        "Sava karte"
    ]["mean"]

    random_transfer = random_results[
        "Sava karte"
    ]["mean"]

    tournament_maps = TRAIN_MAPS[:3]

    tournament_mean = np.mean([
        best_results[name]["mean"]
        for name in tournament_maps
    ])

    wall_mean = np.mean([
        baseline_results[name]["mean"]
        for name in ["karte_2", "karte_3"]
    ])

    baseline_first = baseline_results[
        "karte_1"
    ]["mean"]

    start_average = np.mean(
        best["scores"][:100]
    )

    end_average = np.mean(
        best["scores"][-100:]
    )

    deaths = Counter(
        game["reason"]

        for name in maps

        for game in best_results[name]["games"]
    )

    death_only = {
        key: value

        for key, value in deaths.items()

        if key != "Uzvara"
    }

    most_common = (
        max(death_only, key=death_only.get)
        if death_only
        else "Nav nāves gadījumu"
    )

    figures = [

        (
            "learning_curves.png",
            "Mācīšanās līknes",
            f"Labākā aģenta vidējais rezultāts "
            f"pirmajās 100 spēlēs bija "
            f"{start_average:.2f}, bet pēdējās "
            f"100 spēlēs — {end_average:.2f} āboli."
        ),

        (
            "before_after.png",
            "Pirms un pēc apmācības",
            f"Pēc 10, 100 un 1000 treniņa spēlēm "
            f"vienā demonstrācijas spēlē iegūti "
            f"attiecīgi {snapshot_scores[0]}, "
            f"{snapshot_scores[1]} un "
            f"{snapshot_scores[2]} āboli. "
            f"Visām trim pārbaudēm ir viena sēkla."
        ),

        (
            "comparison.png",
            "Aģentu salīdzinājums",
            f"Nejaušā aģenta vidējais rezultāts "
            f"visās kartēs ir {random_mean:.2f}, "
            f"bāzes aģentam {baseline_mean:.2f}, "
            f"labākajam aģentam "
            f"{best_mean:.2f} āboli."
        ),

        (
            "death_reasons.png",
            "Nāves iemesli",
            f"Labākā aģenta biežākais "
            f"nāves iemesls: {most_common}. "
            f"Riņķošana nozīmē, ka pārsniegts "
            f"atļautais soļu skaits bez ābola."
        ),

        (
            "heatmap.png",
            "Nāves vietu siltumkarte",
            "Krāsainie lauciņi parāda čūskas "
            "galvas pēdējās derīgās pozīcijas "
            "pirms nāves. Tumši rozā lauciņi "
            "ir kartes sienas."
        )
    ]

    experiment_rows = ""
    markdown_rows = ""

    for experiment in experiments:

        config = experiment["config"]

        val = experiment["validation_mean"]

        experiment_rows += (
            f"<tr>"
            f"<td>{html.escape(config['name'])}</td>"
            f"<td>{config['alpha']}</td>"
            f"<td>{config['gamma']}</td>"
            f"<td>{config['decay']}</td>"
            f"<td>{config['mode']}</td>"
            f"<td>{len(config['maps'])}</td>"
            f"<td>{val:.2f}</td>"
            f"</tr>"
        )

        markdown_rows += (
            f"| {config['name']} | "
            f"{config['alpha']} | "
            f"{config['gamma']} | "
            f"{config['decay']} | "
            f"{config['mode']} | "
            f"{len(config['maps'])} | "
            f"{val:.2f} |\n"
        )

    comparison_rows = ""
    markdown_comparison = ""

    for name in maps:

        r = random_results[name]["mean"]
        b = baseline_results[name]["mean"]
        a = best_results[name]["mean"]

        comparison_rows += (
            f"<tr>"
            f"<td>{html.escape(name)}</td>"
            f"<td>{r:.2f}</td>"
            f"<td>{b:.2f}</td>"
            f"<td>{a:.2f}</td>"
            f"</tr>"
        )

        markdown_comparison += (
            f"| {name} | {r:.2f} | "
            f"{b:.2f} | {a:.2f} |\n"
        )

    sections = ""
    navigation = ""

    for number, (filename, title, caption) in enumerate(
        figures,
        1
    ):

        navigation += (
            f'<li><a href="#fig{number}">'
            f'{html.escape(title)}</a></li>'
        )

        sections += f"""
        <section id="fig{number}">
            <h2>{number}. {html.escape(title)}</h2>
            <img src="{filename}" alt="{html.escape(title)}">
            <p>
                {number}. att.
                {html.escape(caption)}
            </p>
        </section>
        """

    wall_conclusion = (
        f"Bāzes aģenta rezultāts kartē Nr. 1 "
        f"ir {baseline_first:.2f}, bet kartēs "
        f"Nr. 2 un Nr. 3 vidēji "
        f"{wall_mean:.2f} āboli. "
        f"Ar pamata pazīmēm nepietiek, lai "
        f"pilnībā raksturotu sienas un koridorus."
    )

    transfer_conclusion = (
        f"Iepriekš neredzētajā individuālajā "
        f"kartē labākais aģents apēda vidēji "
        f"{transfer:.2f} ābolus, savukārt "
        f"nejaušais aģents — {random_transfer:.2f}."
    )

    page = f"""
    <!DOCTYPE html>
    <html lang="lv">
    <head>
        <meta charset="utf-8">
        <title>QUEEN Z Snake Report</title>
        <style>
            body {{
                background: #FFF0F5;
                font-family: Arial, sans-serif;
                max-width: 1150px;
                margin: 30px auto;
                padding: 20px;
                color: #333;
            }}

            h1, h2 {{
                color: #B83E77;
            }}

            header {{
                text-align: center;
                padding: 30px;
            }}

            section, nav {{
                background: white;
                padding: 25px;
                border-radius: 16px;
                margin-bottom: 20px;
            }}

            p {{
                line-height: 1.6;
            }}

            img {{
                width: 100%;
                height: auto;
            }}

            table {{
                border-collapse: collapse;
                width: 100%;
            }}

            th, td {{
                padding: 12px;
                border-bottom: 1px solid #E5A5BF;
                text-align: left;
            }}

            th {{
                background: #FCE4EE;
            }}

            a {{
                color: #B83E77;
            }}

            .metrics {{
                display: flex;
                gap: 15px;
                flex-wrap: wrap;
                margin-bottom: 20px;
            }}

            .metric {{
                flex: 1;
                background: white;
                padding: 20px;
                border-radius: 15px;
                text-align: center;
            }}

            .metric strong {{
                display: block;
                color: #B83E77;
                font-size: 30px;
                margin-top: 10px;
            }}

            footer {{
                color: #B83E77;
                text-align: center;
                padding: 20px;
            }}
        </style>
    </head>

    <body>

        <header>
            <h1>♛ QUEEN Z SNAKE</h1>
            <h2>REINFORCEMENT LEARNING | Q-LEARNING</h2>
            <p>Žanete Zunda | Latvijas Universitāte</p>
        </header>

        <div class="metrics">

            <div class="metric">
                TRENIŅA SPĒLES
                <strong>{EPISODES * len(experiments)}</strong>
            </div>

            <div class="metric">
                TURNĪRA KARŠU VIDĒJAIS
                <strong>{tournament_mean:.2f}</strong>
            </div>

            <div class="metric">
                SAVA KARTE
                <strong>{transfer:.2f}</strong>
            </div>

        </div>

        <section>
            <h2>Labākais aģents</h2>

            <p>{html.escape(best_name)}</p>

            <p>
                Modelis izvēlēts pēc validācijas
                spēlēm ar sēklām 62–71.
                Gala testa spēlēm izmantotas
                sēklas 42–61.
            </p>

            <p>
                Individuālā karte nav izmantota
                ne apmācībā, ne modeļa izvēlē.
            </p>
        </section>

        <nav>
            <h2>Satura rādītājs</h2>

            <ol>
                {navigation}
            </ol>
        </nav>

        <section>
            <h2>Eksperimentu tabula</h2>

            <table>
                <tr>
                    <th>Modelis</th>
                    <th>Alpha</th>
                    <th>Gamma</th>
                    <th>Epsilon decay</th>
                    <th>Pazīmes</th>
                    <th>Karšu skaits</th>
                    <th>Validācijas vidējais</th>
                </tr>

                {experiment_rows}

            </table>

            <p>
                Katram modelim izmantotas
                {EPISODES} apmācības spēles.
                Mācīšanās līknes skatīt 1. att.
                Attīstības piemērus skatīt 2. att.
            </p>
        </section>

        <section>
            <h2>Gala testa rezultāti</h2>

            <table>
                <tr>
                    <th>Karte</th>
                    <th>Random</th>
                    <th>Baseline</th>
                    <th>Labākais</th>
                </tr>

                {comparison_rows}

            </table>

            <p>
                Vidējais ābolu skaits
                20 testa spēlēs katrā kartē.
                Salīdzinājumu skatīt 3. att.
            </p>
        </section>

        {sections}

        <section>
            <h2>Secinājumi</h2>

            <p>{html.escape(wall_conclusion)}</p>

            <p>{html.escape(transfer_conclusion)}</p>

            <p>
                Nāves iemesli un problemātiskās
                vietas redzamas 4. un 5. att.
            </p>

            <p>
                Aģents nav izmantojis BFS vai
                citu gatavu ceļa meklēšanas
                algoritmu. Gājieni izvēlēti
                pēc apmācītās Q tabulas.
            </p>

        </section>

        <footer>
            Designed by Žanete Zunda ♡
        </footer>

    </body>
    </html>
    """

    (REPORT / "report.html").write_text(
        page,
        encoding="utf-8"
    )

    readme = (
        "# QUEEN Z Snake — Q-learning\n\n"
        "**Autore:** Žanete Zunda\n\n"
        "## Eksperimenti\n\n"
        "| Modelis | Alpha | Gamma | Decay | "
        "Pazīmes | Kartes | Validācijas vidējais |\n"
        "|---|---:|---:|---:|---|---:|---:|\n"
        + markdown_rows
        + "\n## Testa rezultāti\n\n"
        "| Karte | Random | Baseline | Labākais |\n"
        "|---|---:|---:|---:|\n"
        + markdown_comparison
        + "\n## Labākais modelis\n\n"
        f"- Modelis: {best_name}\n"
        f"- Turnīra karšu vidējais: "
        f"{tournament_mean:.2f}\n"
        f"- Visu karšu vidējais: {best_mean:.2f}\n"
        f"- Individuālā karte: {transfer:.2f}\n"
        "- Testa sēklas: 42–61\n"
        "- Validācijas sēklas: 62–71\n"
        "- Treniņa sēklas: no 10001\n\n"
        "## Secinājumi\n\n"
        f"{wall_conclusion}\n\n"
        f"{transfer_conclusion}\n\n"
        "## Grafiskā atskaite\n\n"
        "[Atvērt pilno atskaiti](report/report.html)\n\n"
        "## Palaišana\n\n"
        "```bash\n"
        "python3 -m pip install -r "
        "snake/zanete_zunda/requirements.txt\n"
        "python3 snake/zanete_zunda/live.py\n"
        "python3 snake/zanete_zunda/train.py\n"
        "```\n"
    )

    (BASE / "README.md").write_text(
        readme,
        encoding="utf-8"
    )


# Galvenā programmas funkcija
def main():

    random.seed(SEED)
    np.random.seed(SEED)

    REPORT.mkdir(exist_ok=True)

    print("QUEEN Z | Q-LEARNING TRAINING")

    available = map_names()

    missing = [
        name for name in TRAIN_MAPS
        if name not in available
    ]

    if missing:

        raise ValueError(
            f"Nav atrastas kartes: {missing}"
        )

    if not (BASE / "karte.txt").exists():

        raise FileNotFoundError(
            "Nav atrasta individuālā karte!"
        )

    experiments = []

    # Četri Q-learning eksperimenti
    for i, config in enumerate(
        EXPERIMENTS,
        1
    ):

        print("\n" + "=" * 50)

        print(
            f"EKSPERIMENTS {i}/4: "
            f"{config['name']}"
        )

        result = train_experiment(
            config
        )

        experiments.append(result)

        print(
            "Validācijas vidējais:",
            f"{result['validation_mean']:.2f}"
        )

    # Izvēle tikai pēc validācijas
    best = max(
        experiments,
        key=lambda result:
            result["validation_mean"]
    )

    print("\nLabākais aģents:")

    print(
        best["config"]["name"]
    )

    # Saglabā turnīra Q tabulu
    (BASE / "q_table.json").write_text(

        json.dumps(
            best["policy"],
            indent=2
        ),

        encoding="utf-8"
    )

    # Gala pārbaude
    maps = TRAIN_MAPS + ["Sava karte"]

    print("\nNotiek gala testēšana...")

    random_results = evaluate_policy(
        None,
        maps,
        TEST_SEEDS
    )

    baseline_results = evaluate_policy(
        experiments[0]["policy"],
        maps,
        TEST_SEEDS
    )

    best_results = evaluate_policy(
        best["policy"],
        maps,
        TEST_SEEDS
    )

    # Izveido grafiskās atskaites
    learning_plot(experiments)

    snapshot_scores = before_after_plot(
        best
    )

    comparison_plot(
        random_results,
        baseline_results,
        best_results,
        maps
    )

    deaths_plot(
        best_results,
        maps
    )

    heatmap_plot(
        best_results,
        maps
    )

    create_report(
        experiments,
        best,
        random_results,
        baseline_results,
        best_results,
        maps,
        snapshot_scores
    )

    print("\n" + "=" * 60)

    print(
        f"{'Karte':<15}"
        f"{'Random':>10}"
        f"{'Baseline':>12}"
        f"{'Labākais':>12}"
    )

    for name in maps:

        r = random_results[name]["mean"]
        b = baseline_results[name]["mean"]
        a = best_results[name]["mean"]

        print(
            f"{name:<15}"
            f"{r:>10.2f}"
            f"{b:>12.2f}"
            f"{a:>12.2f}"
        )

    print("\nAPMĀCĪBA PABEIGTA!")

    print(
        "Q tabula:",
        BASE / "q_table.json"
    )

    print(
        "HTML atskaite:",
        REPORT / "report.html"
    )

    print("README.md izveidots!")


if __name__ == "__main__":

    main()
