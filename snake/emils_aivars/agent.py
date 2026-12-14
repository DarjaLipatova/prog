"""Q-learning aģents. Emīls Aivars."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from snake_env import ACTIONS, DIRECTIONS, basic_features, next_cell, is_deadly

AGENT_NAME = 'Emils Aivars'


def features(view, extended=False):
    state = basic_features(view)
    if extended:
        # Vai divus soļus tajā pašā virzienā priekšā ir šķērslis?
        hr, hc = view.snake[0]
        near = []
        for action in ACTIONS:
            r, c = next_cell(view, action)
            near.append(int(is_deadly(view, (2*r-hr, 2*c-hc))))
        state += tuple(near)
    return ''.join(map(str, state))


def greedy(table, view, extended=False):
    values = table.get(features(view, extended), [0., 0., 0.])
    return int(max(ACTIONS, key=lambda a: values[a]))


path = HERE / 'q_table.json'
if path.exists():
    saved = json.loads(path.read_text(encoding='utf-8'))
    Q = saved['table']
    EXTENDED = saved['extended']
else:
    Q, EXTENDED = {}, False


def act(view):
    return greedy(Q, view, EXTENDED)
