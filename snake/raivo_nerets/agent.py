import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent))

from snake_env import (
    ACTIONS,
    DIRECTIONS,
    basic_features,
    is_deadly
)


AGENT_NAME = "Raivo Pulse Q"

FILE = HERE / "q_table.json"

MODEL = (
    json.loads(FILE.read_text(encoding="utf-8"))
    if FILE.exists()
    else None
)


def state(v, kind):

    if kind < 2:
        return "".join(map(str, basic_features(v)))

    r, c = v.snake[0]

    y, x = v.food or (r, c)

    dr, dc = DIRECTIONS[v.direction]

    front = (y - r) * dr + (x - c) * dc

    right = (x - c) * dr - (y - r) * dc

    key = ""

    for turn in (0, 1, -1):

        a, b = DIRECTIONS[
            (v.direction + turn) % 4
        ]

        if is_deadly(v, (r + a, c + b)):

            key += "2"

        elif kind >= 3 and is_deadly(
            v,
            (r + 2 * a, c + 2 * b)
        ):

            key += "1"

        else:

            key += "0"

    return (
        key
        + str(1 + (front > 0) - (front < 0))
        + str(1 + (right > 0) - (right < 0))
    )


def greedy(q, s):

    values = q.get(s, (0.0, 0.0, 0.0))

    return max(
        ACTIONS,
        key=values.__getitem__
    )


def act(view):

    if MODEL is None:
        raise RuntimeError("Vispirms palaid train.py")

    return greedy(
        MODEL["q"],
        state(view, MODEL["kind"])
    )