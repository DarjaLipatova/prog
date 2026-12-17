
# QUEEN Z Snake | Q-learning
# Autore: Zanete Zunda

import sys
import json
import random
from pathlib import Path

BASE = Path(__file__).resolve().parent

sys.path.insert(0, str(BASE.parent))

from snake_env import (
    ACTIONS,
    basic_features,
    next_cell,
    is_deadly
)

AGENT_NAME: str = "QUEEN Z Snake"

SEED = 42

TABLE_FILE = BASE / "q_table.json"


# Stāvokļa pazīmes
def get_state(view, mode="basic"):

    features = list(basic_features(view))

    if mode == "extended":

        for action in ACTIONS:

            head = view.snake[0]
            target = next_cell(view, action)

            dr = target[0] - head[0]
            dc = target[1] - head[1]

            distance = 0

            for step in range(1, 4):

                cell = (
                    head[0] + dr * step,
                    head[1] + dc * step
                )

                if is_deadly(view, cell):
                    break

                distance += 1

            features.append(distance)

    return "".join(str(x) for x in features)


# Q-learning aģents
class QLearner:

    def __init__(
        self,
        mode="basic",
        alpha=0.1,
        gamma=0.9,
        epsilon=1.0,
        decay=0.995
    ):

        self.mode = mode
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.decay = decay

        self.q = {}

        self.rng = random.Random(SEED)

    def state(self, view):

        return get_state(view, self.mode)


    def values(self, state):

        if state not in self.q:

            self.q[state] = [
                0.0, 0.0, 0.0
            ]

        return self.q[state]


    # Epsilon-greedy
    def choose(self, view):

        state = self.state(view)

        values = self.values(state)

        if self.rng.random() < self.epsilon:

            return self.rng.choice(ACTIONS)

        best = max(values)

        choices = [
            a for a in ACTIONS
            if values[a] == best
        ]

        return self.rng.choice(choices)


    # Q-learning formula
    def learn(
        self,
        view,
        action,
        reward,
        next_view,
        done
    ):

        state = self.state(view)

        current = self.values(state)[action]

        if done:

            future = 0.0

        else:

            next_state = self.state(next_view)

            future = max(
                self.values(next_state)
            )

        self.q[state][action] = (
            current
            + self.alpha * (
                reward
                + self.gamma * future
                - current
            )
        )


    # Izpētes samazināšana
    def end_episode(self):

        self.epsilon = max(
            0.05,
            self.epsilon * self.decay
        )


    def export(self):

        return {
            "mode": self.mode,
            "q_table": self.q
        }


    def save(self, path=TABLE_FILE):

        path.write_text(
            json.dumps(
                self.export(),
                indent=2
            ),
            encoding="utf-8"
        )


# Gājiens bez apmācības
def greedy_action(view, policy):

    state = get_state(
        view,
        policy["mode"]
    )

    values = policy["q_table"].get(
        state,
        [0.0, 0.0, 0.0]
    )

    return int(
        max(
            ACTIONS,
            key=lambda a: values[a]
        )
    )


# Ielādē apmācībā iegūto tabulu
def load_policy():

    if TABLE_FILE.exists():

        return json.loads(
            TABLE_FILE.read_text(
                encoding="utf-8"
            )
        )

    return {
        "mode": "basic",
        "q_table": {}
    }


POLICY = load_policy()


# Obligātā turnīra funkcija
def act(view) -> int:

    return greedy_action(
        view,
        POLICY
    )
