import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_env import ACTIONS, basic_features, next_cell, is_deadly


AGENT_NAME = "Pauls Q-čūska"

_q_path = Path(__file__).resolve().with_name("q_table.json")
with _q_path.open("r", encoding="utf-8") as file:
    _stored = json.load(file)
_q_table = {tuple(json.loads(key)): tuple(values) for key, values in _stored["table"].items()}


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
            row_delta = 0
            col_delta = 0
            if dr != 0:
                row_delta = 1 if dr > 0 else -1
            elif dc != 0:
                col_delta = 1 if dc > 0 else -1
            cell = (cell[0] + row_delta, cell[1] + col_delta)
        features.append(min(distance, 6))
    return tuple(features)


def act(view):
    state = state_features(view)
    values = _q_table.get(state)
    if values is None:
        features = basic_features(view)
        values = _q_table.get(features)
    if values is None:
        safe = [
            action for action in ACTIONS
            if not is_deadly(view, next_cell(view, action))
        ]
        if safe:
            return safe[0]
        return 0

    best = max(values)
    choices = [action for action, value in enumerate(values) if value == best]
    safe_choices = [
        action for action in choices
        if not is_deadly(view, next_cell(view, action))
    ]
    if safe_choices:
        return safe_choices[0]
    return choices[0]
